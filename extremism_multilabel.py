import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import joblib

from scripts.validate_extremism_multilabel_annotations import LABEL_CODES


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_multilabel'
)
MODEL_FILENAME = 'model.joblib'
METADATA_FILENAME = 'metadata.json'
TEXT_MODEL_LABELS = tuple(
    label for label in LABEL_CODES
    if label not in {'symbol_promotion', 'official_false_accusation'}
)
NON_TEXT_LABEL_REASONS = {
    'symbol_promotion': (
        'requires visual evidence and a dedicated image/OCR model'
    ),
    'official_false_accusation': (
        'requires external fact-checking and evidence of author knowledge'
    )
}


class ExtremismMultilabelClassifier:
    def __init__(self, pipelines, metadata):
        self.pipelines = pipelines
        self.metadata = metadata
        trained_labels = tuple(metadata.get('trained_labels', ()))
        thresholds = metadata.get('decision_thresholds', {})
        if (
            not trained_labels
            or len(set(trained_labels)) != len(trained_labels)
            or set(trained_labels) != set(pipelines)
            or not set(trained_labels).issubset(TEXT_MODEL_LABELS)
            or not isinstance(thresholds, dict)
            or set(thresholds) != set(trained_labels)
        ):
            raise ValueError('Invalid multi-label model metadata.')
        for label in trained_labels:
            threshold = thresholds[label]
            pipeline = pipelines[label]
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold)
                or not 0 <= threshold <= 1
                or not callable(getattr(pipeline, 'predict_proba', None))
                or set(pipeline.classes_) != {0, 1}
            ):
                raise ValueError(
                    f'Invalid model or threshold for label {label}.'
                )
        self.trained_labels = trained_labels

    def predict(self, text):
        return self.predict_batch([text])[0]

    def predict_batch(self, texts):
        if isinstance(texts, str):
            raise TypeError('Pass a list of texts for batch prediction.')
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Prediction requires non-empty text values.')
        if not texts:
            return []

        scores_by_label = {}
        for label in self.trained_labels:
            pipeline = self.pipelines[label]
            classes = list(pipeline.classes_)
            probabilities = pipeline.predict_proba(texts)
            if len(probabilities) != len(texts):
                raise ValueError(
                    f'Model returned the wrong number of rows for {label}.'
                )
            positive_index = classes.index(1)
            scores = []
            for row in probabilities:
                if len(row) != len(classes):
                    raise ValueError(
                        f'Model returned the wrong number of classes for '
                        f'{label}.'
                    )
                score = float(row[positive_index])
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(
                        f'Model returned an invalid score for {label}.'
                    )
                scores.append(score)
            scores_by_label[label] = scores

        untrained_reasons = self.metadata.get('untrained_labels', {})
        predictions = []
        for row_index in range(len(texts)):
            label_results = {}
            predicted_labels = []
            for label in LABEL_CODES:
                if label not in self.trained_labels:
                    label_results[label] = {
                        'status': 'not_modeled',
                        'reason': untrained_reasons.get(
                            label,
                            'insufficient adjudicated examples in each split'
                        )
                    }
                    continue
                score = scores_by_label[label][row_index]
                threshold = float(
                    self.metadata['decision_thresholds'][label]
                )
                is_candidate = score >= threshold
                label_results[label] = {
                    'status': 'candidate' if is_candidate else 'not_detected',
                    'score': round(score, 6),
                    'threshold': threshold
                }
                if is_candidate:
                    predicted_labels.append(label)
            predictions.append({
                'predicted_labels': predicted_labels,
                'labels': label_results,
                'human_review_required': True,
                'disclaimer': self.metadata.get('disclaimer')
            })
        return predictions


def load_multilabel_model(artifact_dir=None):
    directory = Path(artifact_dir or DEFAULT_MODEL_DIR).resolve()
    model_path = directory / MODEL_FILENAME
    metadata_path = directory / METADATA_FILENAME
    if not model_path.exists() and not metadata_path.exists():
        return None
    if not model_path.is_file() or not metadata_path.is_file():
        raise ValueError('Multi-label model artifacts are incomplete.')
    return _load_cached(
        str(directory),
        model_path.stat().st_mtime_ns,
        metadata_path.stat().st_mtime_ns
    )


@lru_cache(maxsize=4)
def _load_cached(directory, model_mtime, metadata_mtime):
    del model_mtime, metadata_mtime
    path = Path(directory)
    metadata = json.loads(
        (path / METADATA_FILENAME).read_text(encoding='utf-8')
    )
    if metadata.get('status') != 'experimental_multilabel_classifier':
        raise ValueError('Invalid multi-label model status.')
    if metadata.get('runtime', {}).get('model_file') != MODEL_FILENAME:
        raise ValueError('Invalid multi-label model filename.')
    expected_hash = metadata.get('runtime', {}).get('model_sha256')
    if not isinstance(expected_hash, str) or not expected_hash:
        raise ValueError('Multi-label model checksum is missing.')
    actual_hash = hashlib.sha256(
        (path / MODEL_FILENAME).read_bytes()
    ).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError('Multi-label model checksum mismatch.')
    pipelines = joblib.load(path / MODEL_FILENAME)
    if not isinstance(pipelines, dict):
        raise ValueError('Multi-label model artifact has an invalid shape.')
    return ExtremismMultilabelClassifier(pipelines, metadata)


def clear_multilabel_model_cache():
    _load_cached.cache_clear()
