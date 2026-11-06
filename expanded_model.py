import logging
import os
import re

import numpy as np
import torch
from transformers import AutoTokenizer

from model_cache import resolve_model_source
from model_loader import load_sequence_classification_model

logging.basicConfig(level=logging.INFO)


class ExpandedToxicClassifier:
    def __init__(self, cache_dir='./model', device='cpu'):
        self.device = torch.device(device)
        self.use_fp16 = self.device.type == 'cuda'
        self.cache_dir = os.path.abspath(cache_dir)
        trained_model_path = os.path.join(self.cache_dir, 'active_toxicity_model')
        candidate_model_path = os.path.join(
            self.cache_dir,
            'candidates',
            'rumodernbert_small_russian'
        )
        if os.path.isdir(trained_model_path):
            model_name = trained_model_path
        elif os.path.isdir(candidate_model_path):
            model_name = candidate_model_path
        else:
            model_name = 'cointegrated/rubert-tiny-toxicity'
        model_path = resolve_model_source(
            model_name, self.cache_dir, local_files_only=True
        )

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
                if label == 'Не токсичность'
            ),
            None
        )
        self.extended_labels = [
            'Дискриминация',
            'Призыв к насилию',
            'Клевета',
            'Спам/реклама',
            'Сексуальный контент'
        ]
        self.base_labels = [
            label for label in self.output_labels if label != 'Не токсичность'
        ]
        self.extended_labels = [
            label for label in self.extended_labels
            if label not in self.output_labels
        ]
        self.labels = list(self.output_labels)
        if self.non_toxic_index is None:
            self.labels.insert(0, 'Не токсичность')
            self.non_toxic_index = 0
        self.labels.extend(self.extended_labels)
        logging.info(
            "Модель токсичности загружена; выходные классы: %s",
            ', '.join(self.output_labels)
        )

        self._init_keyword_detector()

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
        self.keywords = {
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
        self.compiled_keywords = {
            cls: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            for cls, patterns in self.keywords.items()
        }

    def _detect_extended_classes(self, text):
        if not text or not text.strip():
            return None, 0.0
        for cls, patterns in self.compiled_keywords.items():
            if any(pattern.search(text) for pattern in patterns):
                return cls, 0.7
        return None, 0.0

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
                max_length=256,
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

    def text2toxicity_batch(self, texts, batch_size=16):
        if batch_size <= 0:
            raise ValueError("batch_size должен быть больше нуля")
        if not texts:
            return np.zeros((0, len(self.labels)))

        base_probas = self._base_model_proba(texts, batch_size)
        full = np.zeros((len(texts), len(self.labels)))
        for output_index, label in enumerate(self.output_labels):
            full[:, self.labels.index(label)] = base_probas[:, output_index]

        for i, text in enumerate(texts):
            detected_cls, confidence = self._detect_extended_classes(text)
            if detected_cls and detected_cls in self.extended_labels:
                extended_index = self.labels.index(detected_cls)
                full[i, extended_index] = confidence

            toxic_indices = [
                index for index, label in enumerate(self.output_labels)
                if label != 'Не токсичность'
            ]
            model_toxic = max(
                (base_probas[i, index] for index in toxic_indices),
                default=0.0
            )
            heuristic_toxic = max(
                (
                    full[i, self.labels.index(label)]
                    for label in self.extended_labels
                ),
                default=0.0
            )
            max_toxic = max(model_toxic, heuristic_toxic)
            if self.output_labels and 'Не токсичность' not in self.output_labels:
                full[i, self.non_toxic_index] = 1.0 - max_toxic
            if detected_cls:
                full[i, self.non_toxic_index] = min(
                    full[i, self.non_toxic_index], 0.3
                )
        return full

    def text2toxicity_class_batch(self, texts, batch_size=16):
        probabilities = self.text2toxicity_batch(texts, batch_size)
        return [
            self.labels[index]
            for index in np.argmax(probabilities, axis=1)
        ]

    def text2toxicity(self, text):
        return self.text2toxicity_batch([text])[0]

    def text2toxicity_class(self, text):
        return self.text2toxicity_class_batch([text])[0]
