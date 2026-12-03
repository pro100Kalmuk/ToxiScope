import hashlib
import json
import math
import re
import csv
from functools import lru_cache
from pathlib import Path

import joblib


APP_DIR = Path(__file__).resolve().parent
DEFAULT_REVIEW_LEXICON = (
    APP_DIR / 'data' / 'extremism_review_lexicon.json'
)
DEFAULT_TARGET_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_target'
)
DEFAULT_BENCHMARK_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_target_benchmark'
)
DEFAULT_SYNTHETIC_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_target_synthetic'
)
TARGET_MODEL_FILENAME = 'model.joblib'
TARGET_METADATA_FILENAME = 'metadata.json'
TARGET_LABELS = (
    'extremism_candidate',
    'terrorism_candidate',
    'not_target'
)
EXTREMIST_RELATED_LABEL = 'extremist_related_candidate'
EXTREMIST_RELATED_SOURCE_LABELS = frozenset({
    'extremism_candidate',
    'terrorism_candidate'
})
TARGET_FILTER_LABELS = (*TARGET_LABELS, EXTREMIST_RELATED_LABEL)
MIWS_SUBTYPE_LABELS = (
    'propaganda',
    'radicalization',
    'recruitment'
)
STANCE_LABELS = (
    'promotes',
    'opposes_or_defends',
    'reports_or_quotes',
    'neutral_or_mixed'
)
STANCE_LABEL_RU = {
    'promotes': 'Пропагандирует / одобряет',
    'opposes_or_defends': 'Осуждает / защищает',
    'reports_or_quotes': 'Сообщает / цитирует',
    'neutral_or_mixed': 'Нейтрально / неоднозначно'
}


def assess_author_stance(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Для анализа позиции нужен непустой текст.')
    folded = text.casefold()

    quotation_patterns = (
        r'[«"“]|(?:по\s+словам|цитата|цитирует|цитиру[ея]т|сообщает\s+со\s+ссылкой|'
        r'журналист|новостн|исследовател|анализир|в\s+статье|в\s+отч[её]те|материал\s+сообщ)',
    )
    quote_detected = bool(
        re.search(r'[«»"“”]|(?:по\s+словам|цитата|цитирует|цитиру[ея]т)', folded)
    )

    negation_patterns = (
        r'(?:я\s+)?не\s+(?:поддерж|одобр|оправдыв|призыв|разделя|продвига)\w*',
        r'никогда\s+не\s+(?:поддерж|одобр|оправдыв)\w*',
        r'не\s+является\s+поддерж\w*',
        r'отказываюсь\s+(?:поддерживать|одобрять|присоединяться)',
    )
    oppose_patterns = (
        r'\b(?:осужда|критику|выступа[её]т\s+против|бор[её]тся\s+против|'
        r'противодейств|разоблач|вызывает\s+осуждение|не\s+поддерж)\w*',
        r'\b(?:защищает|защита|защит\w+\s+(?:прав|люд|групп|общин))',
        r'\b(?:борется|бор[её]тся)\b',
    )
    report_patterns = (
        r'\b(?:сообща|журналист|новостн|исследовател|анализир|цитиру|'
        r'в\s+статье|в\s+отч[её]те|по\s+словам|материал\s+сообщ)',
    )
    promote_patterns = (
        r'\b(?:я\s+)?(?:поддержива|одобр|оправдыв|призыва|продвига|романтизир|'
        r'нормализ|вербу|вступайт|присоедин|убежда|считает\s+допустим)\w*',
        r'\b(?:надо|нужно|следует)\s+(?:поддерж|присоедин|вступ)\w*',
    )

    def has_match(patterns):
        return any(re.search(pattern, folded) for pattern in patterns)

    if has_match(negation_patterns):
        label = 'opposes_or_defends'
        evidence = 'выражено отрицание или отказ от поддержки'
    elif has_match(oppose_patterns):
        label = 'opposes_or_defends'
        evidence = 'найдены маркеры осуждения или защиты'
    elif quote_detected:
        label = 'reports_or_quotes'
        evidence = 'найдена цитата или ссылка на чужое высказывание'
    elif has_match(report_patterns):
        label = 'reports_or_quotes'
        evidence = 'текст сообщает о чужом высказывании или материале'
    elif has_match(promote_patterns):
        label = 'promotes'
        evidence = 'найдены маркеры прямой поддержки или одобрения'
    else:
        label = 'neutral_or_mixed'
        evidence = 'однозначных маркеров позиции автора не найдено'

    return {
        'label': label,
        'label_ru': STANCE_LABEL_RU[label],
        'human_review_required': True,
        'rule_based': True,
        'quote_detected': quote_detected,
        'evidence': evidence,
        'disclaimer': (
            'Сигнал позиции автора является эвристикой и не заменяет '
            'контекстный или экспертный анализ.'
        )
    }


def is_extremist_related_candidate(label):
    return label in EXTREMIST_RELATED_SOURCE_LABELS


def aggregate_target_prediction(label):
    candidate = is_extremist_related_candidate(label)
    return {
        'label': EXTREMIST_RELATED_LABEL if candidate else 'not_target',
        'candidate': candidate,
        'source_label': label if candidate else None
    }


def assess_review_lexicon(text, lexicon_path=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Для словарной проверки нужен непустой текст.')
    lexicon = load_review_lexicon(lexicon_path)
    matches = {}
    for group, patterns in lexicon['patterns'].items():
        group_matches = []
        seen = set()
        for pattern in patterns:
            for match in pattern.finditer(text):
                surface = match.group(0).casefold()
                if surface not in seen:
                    group_matches.append(surface)
                    seen.add(surface)
        matches[group] = group_matches

    has_topic = bool(matches['topic'])
    has_endorsement = bool(matches['endorsement'])
    has_context = bool(matches['context'])
    stance = assess_author_stance(text)
    direct_promotion = stance['label'] == 'promotes'
    return {
        'candidate_signal': (
            has_topic
            and has_endorsement
            and not has_context
            and direct_promotion
        ),
        'topic_matches': matches['topic'],
        'endorsement_matches': matches['endorsement'],
        'context_matches': matches['context'],
        'human_review_required': True,
        'affects_model_prediction': False,
        'disclaimer': lexicon['disclaimer']
    }


def load_review_lexicon(path=None):
    lexicon_path = Path(path or DEFAULT_REVIEW_LEXICON).resolve()
    if not lexicon_path.is_file():
        raise FileNotFoundError(
            f'Файл словаря для ручной проверки не найден: {lexicon_path}'
        )
    return _load_review_lexicon(
        str(lexicon_path),
        lexicon_path.stat().st_mtime_ns
    )


@lru_cache(maxsize=4)
def _load_review_lexicon(path, mtime_ns):
    del mtime_ns
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('В словаре экстремизма неверная схема.')
    groups = payload.get('groups')
    expected_groups = ('topic', 'endorsement', 'context')
    if (
        payload.get('schema_version') != 1
        or not isinstance(groups, dict)
        or set(groups) != set(expected_groups)
    ):
        raise ValueError('В словаре экстремизма неверная схема.')

    patterns = {}
    for group in expected_groups:
        expressions = groups[group]
        if (
            not isinstance(expressions, list)
            or any(
                not isinstance(expression, str) or not expression.strip()
                for expression in expressions
            )
        ):
            raise ValueError(
                f'В группе словаря «{group}» указаны неверные выражения.'
            )
        try:
            patterns[group] = tuple(
                re.compile(expression, re.IGNORECASE | re.UNICODE)
                for expression in expressions
            )
        except re.error as error:
            raise ValueError(
                f'В группе словаря «{group}» есть неверное выражение.'
            ) from error

    key_terms_path = (
        Path(path).resolve().parent.parent
        / 'data'
        / 'extremism_key_terms.csv'
    )
    if key_terms_path.is_file():
        try:
            with key_terms_path.open(
                encoding='utf-8', newline=''
            ) as source:
                terms = [
                    row.get('term', '').strip()
                    for row in csv.DictReader(source)
                    if row.get('term', '').strip()
                ]
            patterns['topic'] += tuple(
                re.compile(re.escape(term), re.IGNORECASE | re.UNICODE)
                for term in terms
            )
        except (OSError, csv.Error) as error:
            raise ValueError(
                'Не удалось загрузить расширенный список ключевых терминов.'
            ) from error

    disclaimer = payload.get('disclaimer')
    if not isinstance(disclaimer, str) or not disclaimer.strip():
        raise ValueError('В словаре отсутствует пояснение ограничений.')
    return {
        'patterns': patterns,
        'disclaimer': disclaimer.strip()
    }


class ExtremismTargetClassifier:
    def __init__(self, pipeline, metadata):
        self.pipeline = pipeline
        self.metadata = metadata
        self.classes = tuple(str(label) for label in pipeline.classes_)
        configured_labels = tuple(metadata.get('target_labels', ()))
        if (
            set(self.classes) != set(configured_labels)
            or not set(self.classes).issubset(TARGET_LABELS)
            or not {'extremism_candidate', 'not_target'}.issubset(
                self.classes
            )
        ):
            raise ValueError(
                'Целевая модель должна поддерживать согласованные '
                'целевые метки.'
            )
        decision_thresholds = metadata.get('decision_thresholds', {})
        if not isinstance(decision_thresholds, dict):
            raise ValueError('В манифесте указаны неверные пороги модели.')
        self.extremism_threshold = decision_thresholds.get(
            'extremism_candidate'
        )
        if self.extremism_threshold is not None and (
            isinstance(self.extremism_threshold, bool)
            or not isinstance(self.extremism_threshold, (int, float))
            or not math.isfinite(self.extremism_threshold)
            or not 0 <= self.extremism_threshold <= 1
            or 'extremism_candidate' not in self.classes
            or 'not_target' not in self.classes
        ):
            raise ValueError('В манифесте указан неверный порог модели.')

    def _evidence_terms(self, text, limit=5):
        if self.metadata.get('scope') != (
            'benchmark_extremism_category_unsafe_vs_other'
        ):
            return []
        steps = getattr(self.pipeline, 'named_steps', {})
        vectorizer = steps.get('tfidf')
        classifier = steps.get('classifier')
        coefficients = getattr(classifier, 'coef_', None)
        if (
            vectorizer is None
            or coefficients is None
            or len(self.classes) != 2
        ):
            return []

        feature_names = vectorizer.get_feature_names_out()
        if (
            getattr(coefficients, 'ndim', 2) != 2
            or coefficients.shape[0] != 1
            or len(feature_names) != coefficients.shape[1]
        ):
            return []
        row = vectorizer.transform([text]).tocsr()
        positive_direction = (
            1.0 if self.classes.index('extremism_candidate') == 1 else -1.0
        )
        contributions = []
        for feature_index, value in zip(row.indices, row.data):
            contribution = (
                float(value)
                * float(coefficients[0, feature_index])
                * positive_direction
            )
            term = str(feature_names[feature_index]).strip()
            if contribution > 0 and term:
                contributions.append((term, contribution))
        contributions.sort(key=lambda item: item[1], reverse=True)
        return [
            {
                'term': term,
                'contribution': round(contribution, 6)
            }
            for term, contribution in contributions[:limit]
        ]

    def predict(self, text):
        return self.predict_batch([text])[0]

    def predict_batch(self, texts):
        if isinstance(texts, str):
            raise TypeError('Для целевой оценки передайте список текстов.')
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Для целевой оценки нужны непустые тексты.')
        if not texts:
            return []

        probability_rows = self.pipeline.predict_proba(texts)
        if len(probability_rows) != len(texts):
            raise ValueError(
                'Целевая модель вернула неверное число результатов.'
            )

        predictions = []
        for text, row in zip(texts, probability_rows):
            if len(row) != len(self.classes):
                raise ValueError(
                    'Целевая модель вернула неверное число классов.'
                )
            scores = {
                label: float(score)
                for label, score in zip(self.classes, row)
            }
            if any(
                not math.isfinite(score) or not 0 <= score <= 1
                for score in scores.values()
            ):
                raise ValueError(
                    'Целевая модель вернула некорректные оценки классов.'
                )
            predicted_label = max(scores, key=scores.get)
            if self.extremism_threshold is not None:
                predicted_label = (
                    'extremism_candidate'
                    if scores['extremism_candidate']
                    >= self.extremism_threshold
                    else 'not_target'
                )
            evidence_terms = (
                self._evidence_terms(text)
                if predicted_label == 'extremism_candidate' else []
            )
            predictions.append({
                'predicted_label': predicted_label,
                'aggregate_class': aggregate_target_prediction(
                    predicted_label
                ),
                'author_stance': assess_author_stance(text),
                'scores': scores,
                'decision_threshold': self.extremism_threshold,
                'evidence_terms': evidence_terms,
                'lexicon_signal': assess_review_lexicon(text),
                'scope': self.metadata.get(
                    'scope',
                    'expert_adjudicated_extremism_labels'
                ),
                'human_review_required': True,
                'disclaimer': self.metadata.get('disclaimer')
            })
        return predictions


def load_target_model(
    artifact_dir=None,
    *,
    allow_benchmark=False,
    allow_synthetic=False
):
    if artifact_dir is not None:
        directory = Path(artifact_dir).resolve()
    elif (
        (DEFAULT_TARGET_DIR / TARGET_MODEL_FILENAME).is_file()
        or (DEFAULT_TARGET_DIR / TARGET_METADATA_FILENAME).is_file()
    ):
        directory = DEFAULT_TARGET_DIR.resolve()
    elif allow_synthetic:
        directory = DEFAULT_SYNTHETIC_DIR.resolve()
    elif allow_benchmark:
        directory = DEFAULT_BENCHMARK_DIR.resolve()
    else:
        return None
    model_path = directory / TARGET_MODEL_FILENAME
    metadata_path = directory / TARGET_METADATA_FILENAME
    if not model_path.exists() and not metadata_path.exists():
        return None
    if not model_path.is_file() or not metadata_path.is_file():
        raise ValueError('Артефакты целевой модели неполные.')

    return _load_cached(
        str(directory.resolve()),
        model_path.stat().st_mtime_ns,
        metadata_path.stat().st_mtime_ns
    )


@lru_cache(maxsize=4)
def _load_cached(directory, model_mtime, metadata_mtime):
    del model_mtime, metadata_mtime
    path = Path(directory)
    metadata = json.loads(
        (path / TARGET_METADATA_FILENAME).read_text(encoding='utf-8')
    )
    if metadata.get('status') != 'experimental_target_classifier':
        raise ValueError('В манифесте целевой модели неверный статус.')
    target_labels = tuple(metadata.get('target_labels', ()))
    if (
        not target_labels
        or len(set(target_labels)) != len(target_labels)
        or not set(target_labels).issubset(TARGET_LABELS)
        or not {'extremism_candidate', 'not_target'}.issubset(target_labels)
    ):
        raise ValueError('В манифесте целевой модели неверные метки.')

    runtime = metadata.get('runtime', {})
    if runtime.get('model_file') != TARGET_MODEL_FILENAME:
        raise ValueError('В манифесте указан неверный файл модели.')
    expected_hash = runtime.get('model_sha256')
    if not isinstance(expected_hash, str) or not expected_hash:
        raise ValueError(
            'В манифесте целевой модели отсутствует контрольная сумма.'
        )
    actual_hash = hashlib.sha256(
        (path / TARGET_MODEL_FILENAME).read_bytes()
    ).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(
            'Контрольная сумма файла целевой модели не совпала.'
        )

    pipeline = joblib.load(path / TARGET_MODEL_FILENAME)
    if not callable(getattr(pipeline, 'predict_proba', None)):
        raise ValueError(
            'Целевая модель не поддерживает predict_proba.'
        )
    if set(pipeline.classes_) != set(target_labels):
        raise ValueError(
            'Метки артефакта модели не совпадают с манифестом.'
        )
    return ExtremismTargetClassifier(pipeline, metadata)


def clear_target_model_cache():
    _load_cached.cache_clear()
    _load_review_lexicon.cache_clear()
