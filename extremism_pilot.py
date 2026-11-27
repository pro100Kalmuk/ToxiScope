import hashlib
import json
import logging
import pickle
from functools import lru_cache
from pathlib import Path

import joblib


APP_DIR = Path(__file__).resolve().parent
DEFAULT_PILOT_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_pilot'
)
PILOT_MODEL_FILENAME = 'model.joblib'
PILOT_METADATA_FILENAME = 'metadata.json'
DEFAULT_SAFE_SCORE_UPPER_BOUND = 0.35
DEFAULT_UNSAFE_SCORE_LOWER_BOUND = 0.65


class ExtremismPilotModel:
    def __init__(self, pipeline, metadata):
        self.pipeline = pipeline
        self.metadata = metadata
        decision_policy = metadata.get('decision_policy', {})
        self.safe_score_upper_bound = float(decision_policy.get(
            'safe_score_upper_bound',
            DEFAULT_SAFE_SCORE_UPPER_BOUND
        ))
        self.unsafe_score_lower_bound = float(decision_policy.get(
            'unsafe_score_lower_bound',
            DEFAULT_UNSAFE_SCORE_LOWER_BOUND
        ))
        if not (
            0 <= self.safe_score_upper_bound
            < self.unsafe_score_lower_bound
            <= 1
        ):
            raise ValueError('Некорректные границы неопределённости пилота.')

    def predict(self, text):
        return self.predict_batch([text])[0]

    def predict_batch(self, texts):
        if isinstance(texts, str):
            raise TypeError('Для пакетной оценки передайте список текстов.')
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Для пилотной оценки нужны непустые тексты.')
        if not texts:
            return []
        probabilities = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.classes_)
        if 1 not in classes:
            raise ValueError('Пилотная модель не содержит класс unsafe.')
        if len(probabilities) != len(texts):
            raise ValueError('Пилот вернул неверное число результатов.')
        return [
            self._prediction_from_score(
                float(probability[classes.index(1)])
            )
            for probability in probabilities
        ]

    def _prediction_from_score(self, unsafe_score):
        if unsafe_score < self.safe_score_upper_bound:
            signal = 'safe'
        elif unsafe_score >= self.unsafe_score_lower_bound:
            signal = 'unsafe'
        else:
            signal = 'uncertain'
        return {
            'signal': signal,
            'unsafe_score': round(unsafe_score, 6),
            'threshold': 0.5,
            'decision_thresholds': {
                'safe_below': self.safe_score_upper_bound,
                'unsafe_at_or_above': self.unsafe_score_lower_bound
            },
            'scope': 'published_extremism_benchmark_safe_unsafe',
            'internal_macro_f1': self.metadata['validation'][
                'metrics'
            ]['macro_f1_mean'],
            'validation_independent': False,
            'disclaimer': (
                'Экспериментальный сигнал по опубликованному benchmark; '
                'пограничный score даёт сигнал «неопределённо»; результат '
                'не является экспертной или юридической оценкой.'
            )
        }


def load_pilot_model(artifact_dir=None):
    directory = Path(artifact_dir or DEFAULT_PILOT_DIR).resolve()
    model_path = directory / PILOT_MODEL_FILENAME
    metadata_path = directory / PILOT_METADATA_FILENAME
    if not model_path.is_file() or not metadata_path.is_file():
        return None

    model_mtime = model_path.stat().st_mtime_ns
    metadata_mtime = metadata_path.stat().st_mtime_ns
    return _load_cached(str(directory), model_mtime, metadata_mtime)


@lru_cache(maxsize=4)
def _load_cached(directory, model_mtime, metadata_mtime):
    del model_mtime, metadata_mtime
    path = Path(directory)
    metadata = json.loads(
        (path / PILOT_METADATA_FILENAME).read_text(encoding='utf-8')
    )
    if metadata.get('status') != 'experimental_pilot':
        raise ValueError('В манифесте пилотной модели неверный статус.')
    if metadata.get('independent_expert_test', {}).get('status') not in {
        'not_run',
        'evaluated'
    }:
        raise ValueError(
            'В манифесте пилота указан неизвестный статус независимого теста.'
        )
    metadata['_metadata_path'] = str(path / PILOT_METADATA_FILENAME)
    expected_hash = metadata.get('runtime', {}).get('model_sha256')
    if expected_hash:
        actual_hash = hashlib.sha256(
            (path / PILOT_MODEL_FILENAME).read_bytes()
        ).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError('Контрольная сумма файла пилотной модели не совпала.')
    pipeline = joblib.load(path / PILOT_MODEL_FILENAME)
    if not callable(getattr(pipeline, 'predict_proba', None)):
        raise ValueError('Пилотная модель не поддерживает predict_proba.')
    if set(pipeline.classes_) != {0, 1}:
        raise ValueError('Пилотная модель должна иметь классы 0 и 1.')
    logging.info('Загружена экспериментальная модель moderation-пилота.')
    return ExtremismPilotModel(pipeline, metadata)


def clear_pilot_model_cache():
    _load_cached.cache_clear()


def normalized_text_hash(text):
    normalized = ' '.join(text.casefold().split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()
