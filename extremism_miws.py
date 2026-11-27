import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import joblib

from extremism_target import MIWS_SUBTYPE_LABELS


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_miws_subtypes'
)
MODEL_FILENAME = 'model.joblib'
METADATA_FILENAME = 'metadata.json'


class MiwsSubtypeClassifier:
    def __init__(self, pipeline, metadata):
        self.pipeline = pipeline
        self.metadata = metadata
        self.classes = tuple(str(label) for label in pipeline.classes_)
        if (
            set(self.classes) != set(MIWS_SUBTYPE_LABELS)
            or tuple(metadata.get('subtype_labels', ()))
            != MIWS_SUBTYPE_LABELS
            or not callable(getattr(pipeline, 'predict_proba', None))
        ):
            raise ValueError('MIWS subtype model has invalid labels.')

    def predict(self, text):
        return self.predict_batch([text])[0]

    def predict_batch(self, texts):
        if isinstance(texts, str):
            raise TypeError('Pass a list of texts for MIWS predictions.')
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('MIWS prediction requires non-empty text.')
        if not texts:
            return []

        probability_rows = self.pipeline.predict_proba(texts)
        predicted_labels = self.pipeline.predict(texts)
        if (
            len(probability_rows) != len(texts)
            or len(predicted_labels) != len(texts)
        ):
            raise ValueError('MIWS model returned the wrong number of rows.')

        results = []
        for label, row in zip(predicted_labels, probability_rows):
            if len(row) != len(self.classes):
                raise ValueError('MIWS model returned the wrong class count.')
            scores = {
                subtype: float(score)
                for subtype, score in zip(self.classes, row)
            }
            if any(
                not math.isfinite(score) or not 0 <= score <= 1
                for score in scores.values()
            ):
                raise ValueError('MIWS model returned an invalid score.')
            if label not in MIWS_SUBTYPE_LABELS:
                raise ValueError('MIWS model returned an unknown subtype.')
            results.append({
                'predicted_subtype': str(label),
                'scores': scores,
                'score_interpretation': (
                    'relative model scores, not calibrated probabilities'
                ),
                'human_review_required': True
            })
        return results


def load_miws_subtype_model(artifact_dir=None):
    directory = Path(artifact_dir or DEFAULT_MODEL_DIR).resolve()
    model_path = directory / MODEL_FILENAME
    metadata_path = directory / METADATA_FILENAME
    if not model_path.exists() and not metadata_path.exists():
        return None
    if not model_path.is_file() or not metadata_path.is_file():
        raise ValueError('MIWS subtype model artifacts are incomplete.')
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
    if metadata.get('status') != 'experimental_miws_subtype_classifier':
        raise ValueError('MIWS subtype model status is invalid.')
    if metadata.get('runtime', {}).get('model_file') != MODEL_FILENAME:
        raise ValueError('MIWS subtype model filename is invalid.')
    expected_hash = metadata.get('runtime', {}).get('model_sha256')
    if not isinstance(expected_hash, str) or not expected_hash:
        raise ValueError('MIWS subtype model checksum is missing.')
    actual_hash = hashlib.sha256(
        (path / MODEL_FILENAME).read_bytes()
    ).hexdigest()
    if actual_hash != expected_hash:
        raise ValueError('MIWS subtype model checksum mismatch.')
    pipeline = joblib.load(path / MODEL_FILENAME)
    return MiwsSubtypeClassifier(pipeline, metadata)


def clear_miws_subtype_model_cache():
    _load_cached.cache_clear()
