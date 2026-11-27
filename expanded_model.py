import json
import logging
import math
import os
import re

import numpy as np
import torch
from transformers import AutoTokenizer

from model_cache import resolve_model_source
from model_loader import load_sequence_classification_model
from toxicity_taxonomy import (
    HEURISTIC_CATEGORY_ALIASES,
    NON_TOXIC_LABEL,
    TOXIC_CATEGORY_LABELS
)

logging.basicConfig(level=logging.INFO)


class ExpandedToxicClassifier:
    def __init__(self, cache_dir='./model', device='cpu'):
        self.device = torch.device(device)
        self.use_fp16 = self.device.type == 'cuda'
        self.cache_dir = os.path.abspath(cache_dir)
        trained_model_path = os.path.join(self.cache_dir, 'active_toxicity_model')
        expanded_candidate_path = os.path.join(
            self.cache_dir,
            'candidates',
            'rumodernbert_small_expanded_full_resumed_20261109_0742'
        )
        candidate_model_path = os.path.join(
            self.cache_dir,
            'candidates',
            'rumodernbert_small_russian'
        )
        if os.path.isdir(trained_model_path):
            model_name = trained_model_path
        elif os.path.isdir(expanded_candidate_path):
            model_name = expanded_candidate_path
        elif os.path.isdir(candidate_model_path):
            model_name = candidate_model_path
        else:
            model_name = 'cointegrated/rubert-tiny-toxicity'
        model_path = resolve_model_source(
            model_name, self.cache_dir, local_files_only=True
        )
        self.model_path = os.path.abspath(model_path)

        logging.info("Загрузка модели токсичности из %s...", model_path)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True
            )
            self.model = load_sequence_classification_model(
                model_path, local_files_only=True
            )
        except Exception as e:
            raise RuntimeError(
                f"Не удалось загрузить модель токсичности из {model_path}: {e}"
            ) from e

        self.model.to(self.device)
        self.model.eval()
        if self.use_fp16:
            self.model = self.model.half()

        self.output_labels = self._get_output_labels()
        self.non_toxic_index = next(
            (
                i for i, label in enumerate(self.output_labels)
                if label == NON_TOXIC_LABEL
            ),
            None
        )
        self.heuristic_labels = [
            'Дискриминация по признаку',
            'Призыв к насилию',
            'Клевета',
            'Спам/реклама',
            'Сексуальный контент'
        ]
        self.base_labels = [
            label for label in self.output_labels
            if label != NON_TOXIC_LABEL
        ]
        self.extended_labels = [
            label for label in self.heuristic_labels
            if label not in self.output_labels
        ]
        self.labels = list(self.output_labels)
        if self.non_toxic_index is None:
            self.labels.insert(0, NON_TOXIC_LABEL)
            self.non_toxic_index = 0
        self.labels.extend(self.extended_labels)
        (
            self.category_thresholds,
            self.category_threshold_metadata
        ) = self._load_category_thresholds()
        logging.info(
            "Модель токсичности загружена; выходные классы: %s",
            ', '.join(self.output_labels)
        )

        self._init_keyword_detector()

    def _load_category_thresholds(self):
        metrics_path = os.path.join(
            self.model_path, 'evaluation_metrics.json'
        )
        metrics = {}
        if os.path.isfile(metrics_path):
            with open(metrics_path, encoding='utf-8') as metrics_file:
                metrics = json.load(metrics_file)
        thresholds = metrics.get('validation_thresholds_by_label', {})
        if not isinstance(thresholds, dict):
            raise ValueError(
                'Некорректный формат порогов категорий в метриках модели.'
            )
        calibration = metrics.get('category_threshold_calibration', {})
        if not isinstance(calibration, dict):
            raise ValueError(
                'Некорректный формат калибровки категорий.'
            )
        self.category_threshold_calibration = calibration
        calibrated_labels = calibration.get('labels', {})
        if not isinstance(calibrated_labels, dict):
            raise ValueError(
                'Некорректные метаданные калибровки категорий.'
            )

        category_thresholds = {}
        category_metadata = {}
        for label in self.labels:
            if label == NON_TOXIC_LABEL:
                continue
            if label in self.output_labels:
                value = thresholds.get(label, 0.5)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                ):
                    raise ValueError(
                        f'Некорректный порог для категории {label!r}.'
                    )
                category_thresholds[label] = float(value)
                label_metadata = calibrated_labels.get(label)
                if label_metadata is not None and not isinstance(
                    label_metadata, dict
                ):
                    raise ValueError(
                        f'Некорректные данные калибровки для {label!r}.'
                    )
                category_metadata[label] = label_metadata or {
                    'status': (
                        'internal_validation_provisional'
                        if label in thresholds else 'provisional_default'
                    ),
                    'positive_support': None,
                    'negative_support': None
                }
            else:
                category_thresholds[label] = 0.7
                category_metadata[label] = {
                    'status': 'heuristic_rule',
                    'positive_support': None,
                    'negative_support': None
                }
        return category_thresholds, category_metadata

    def _get_output_labels(self):
        label_map = {
            'non-toxic': 'Не токсичность',
            'non_toxic': 'Не токсичность',
            'nontoxic': 'Не токсичность',
            'toxic': 'Токсичность',
            'severe_toxic': 'Крайняя токсичность',
            'obscenity': 'Непристойность',
            'threat': 'Угроза',
            'insult': 'Оскорбление',
            'identity_hate': 'Дискриминация по признаку',
            'dangerous': 'Опасный контент',
            'sexual_content': 'Сексуальный контент',
            'sexual content': 'Сексуальный контент'
        }
        id2label = self.model.config.id2label
        labels = []
        for index in range(self.model.config.num_labels):
            raw_label = id2label.get(index, id2label.get(str(index)))
            if raw_label is None:
                raise ValueError(
                    f"В конфигурации модели отсутствует метка для выхода {index}"
                )
            normalized = raw_label.strip().lower().replace(' ', '_')
            labels.append(label_map.get(normalized, raw_label))

        if len(set(labels)) != len(labels):
            raise ValueError(f"Модель содержит повторяющиеся метки классов: {labels}")
        return labels

    def _init_keyword_detector(self):
        keyword_patterns = {
            'Дискриминация': [
                r'расист', r'сексист', r'гомофоб', r'ксенофоб',
                r'националист', r'фашист', r'скинхед', r'чурк',
                r'жид', r'хач', r'нерусский', r'чёрный.*негр',
                r'баба.*дура', r'женщин.*место', r'лох.*национальн',
                r'дискримин', r'расов', r'национальн'
            ],
            'Призыв к насилию': [
                r'убить', r'зарезать', r'пристрелить', r'взорвать',
                r'сжечь', r'избить', r'покалечить', r'насиловать',
                r'смерть.*враг', r'кровь.*пустить', r'уничтожить.*всех',
                r'расправа', r'линчевать', r'карательная', r'ножами',
                r'скинхед.*бей'
            ],
            'Клевета': [
                r'клевет', r'ложь.*обвин', r'наговор', r'очернение',
                r'дискредит', r'пороч', r'фейк.*про', r'враньё.*про',
                r'напуск', r'выдумк', r'неправда.*обвин'
            ],
            'Спам/реклама': [
                r'реклам', r'спам', r'скидка.*%', r'заработок.*онлайн',
                r'биткоин', r'крипт', r'инвестиц', r'пассивный.*доход',
                r'магазин.*тел', r'закажи.*сайт', r'переходи.*ссылк',
                r'бонус.*депозит', r'бесплатно.*рег'
            ],
            'Сексуальный контент': [
                r'секс\w*', r'эротик', r'порно', r'интим', r'разврат',
                r'пошл', r'непристойн', r'18\+', r'взрослый контент',
                r'обнаж', r'голый', r'сексуаль'
            ]
        }
        self.keywords = {
            HEURISTIC_CATEGORY_ALIASES.get(label, label): patterns
            for label, patterns in keyword_patterns.items()
        }
        self.compiled_keywords = {
            cls: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            for cls, patterns in self.keywords.items()
        }

    def _detect_extended_classes(self, text):
        if not text or not text.strip():
            return []
        return [
            label for label, patterns in self.compiled_keywords.items()
            if any(pattern.search(text) for pattern in patterns)
        ]

    def _base_model_proba(self, texts, batch_size):
        if batch_size <= 0:
            raise ValueError("batch_size должен быть больше нуля")
        if not texts:
            return np.zeros((0, len(self.output_labels)))

        all_probas = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=128,
                return_token_type_ids=False
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            with torch.inference_mode():
                with torch.autocast(
                    device_type=self.device.type, enabled=self.use_fp16
                ):
                    logits = self.model(**inputs).logits
                if self.model.config.problem_type == 'multi_label_classification':
                    probabilities = torch.sigmoid(logits)
                else:
                    probabilities = torch.softmax(logits, dim=-1)
            all_probas.extend(probabilities.float().cpu().numpy())
        return np.asarray(all_probas)

    def text2toxicity_batch(self, texts, batch_size=8):
        if batch_size <= 0:
            raise ValueError("batch_size должен быть больше нуля")
        if not texts:
            return np.zeros((0, len(self.labels)))

        base_probas = self._base_model_proba(texts, batch_size)
        full = np.zeros((len(texts), len(self.labels)))
        for output_index, label in enumerate(self.output_labels):
            full[:, self.labels.index(label)] = base_probas[:, output_index]

        for i, text in enumerate(texts):
            detected_labels = self._detect_extended_classes(text)
            for detected_label in detected_labels:
                category_index = self.labels.index(detected_label)
                full[i, category_index] = max(
                    full[i, category_index], 0.7
                )

            toxic_indices = [
                self.labels.index(label)
                for label in TOXIC_CATEGORY_LABELS
                if label in self.labels
            ]
            max_toxic = max(
                (full[i, index] for index in toxic_indices),
                default=0.0
            )
            if self.output_labels and NON_TOXIC_LABEL not in self.output_labels:
                full[i, self.non_toxic_index] = 1.0 - max_toxic
            if any(label in TOXIC_CATEGORY_LABELS for label in detected_labels):
                full[i, self.non_toxic_index] = min(
                    full[i, self.non_toxic_index], 0.3
                )
        return full

    def classify_probabilities(self, probabilities):
        scores = np.asarray(probabilities)
        if scores.shape != (len(self.labels),):
            raise ValueError(
                'Число оценок не совпадает с количеством категорий.'
            )
        if not np.isfinite(scores).all():
            raise ValueError('Оценки категорий должны быть конечными числами.')

        category_matches = []
        for index, label in enumerate(self.labels):
            if label == NON_TOXIC_LABEL:
                continue
            threshold = self.category_thresholds[label]
            if scores[index] < threshold:
                continue
            metadata = self.category_threshold_metadata[label]
            source = (
                'mixed'
                if label in self.output_labels
                and label in self.heuristic_labels
                else 'model'
                if label in self.output_labels
                else 'heuristic'
            )
            category_matches.append({
                'label': label,
                'probability': float(scores[index]),
                'threshold': threshold,
                'source': source,
                'threshold_status': metadata.get(
                    'status', 'provisional_default'
                ),
                'positive_support': metadata.get('positive_support'),
                'negative_support': metadata.get('negative_support')
            })

        toxic_matches = [
            match for match in category_matches
            if match['label'] in TOXIC_CATEGORY_LABELS
        ]
        if toxic_matches:
            primary = max(
                toxic_matches, key=lambda match: match['probability']
            )
            prediction = primary['label']
            confidence = primary['probability']
        else:
            prediction = NON_TOXIC_LABEL
            confidence = float(scores[self.non_toxic_index])
        return {
            'prediction': prediction,
            'confidence': confidence,
            'is_toxic': bool(toxic_matches),
            'category_matches': category_matches
        }

    def text2toxicity_class_batch(self, texts, batch_size=8):
        probabilities = self.text2toxicity_batch(texts, batch_size)
        return [
            self.classify_probabilities(row)['prediction']
            for row in probabilities
        ]

    def text2toxicity(self, text):
        return self.text2toxicity_batch([text])[0]

    def text2toxicity_class(self, text):
        return self.text2toxicity_class_batch([text])[0]
