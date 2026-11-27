import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.pipeline import FeatureUnion, Pipeline

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from extremism_multilabel import (
    DEFAULT_MODEL_DIR,
    NON_TEXT_LABEL_REASONS,
    TEXT_MODEL_LABELS
)
from scripts.validate_extremism_multilabel_annotations import (
    LABEL_CODES,
    validate_multilabel_annotations
)
from scripts.evaluation_metrics import expected_calibration_error


RANDOM_STATE = 20261122


def read_training_rows(csv_path):
    validation = validate_multilabel_annotations(csv_path)
    with Path(csv_path).open(
        'r', encoding='utf-8-sig', newline=''
    ) as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row['record_id'] = row['record_id'].strip()
        row['source_group'] = row['source_group'].strip()
        row['split'] = row['split'].strip().casefold()
        row['text'] = row['text'].strip()
        row['adjudicated_labels'] = json.loads(
            row['adjudicated_labels_json']
        )
    return rows, validation


def _rows_for_label(rows, split, label):
    return [
        row for row in rows
        if row['split'] == split
        and row['adjudicated_labels'][label] in {'positive', 'negative'}
    ]


def _label_counts(rows, label):
    return {
        split: dict(sorted(Counter(
            row['adjudicated_labels'][label]
            for row in _rows_for_label(rows, split, label)
        ).items()))
        for split in ('train', 'validation', 'test')
    }


def _has_both_classes(counts):
    return all(
        set(counts[split]) == {'negative', 'positive'}
        for split in ('train', 'validation', 'test')
    )


def _make_pipeline():
    features = FeatureUnion([
        ('word', TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            min_df=1,
            max_features=100_000,
            sublinear_tf=True
        )),
        ('char', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(3, 5),
            min_df=1,
            max_features=200_000,
            sublinear_tf=True
        ))
    ])
    return Pipeline([
        ('tfidf', features),
        ('classifier', LogisticRegression(
            C=1,
            class_weight='balanced',
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ])


def _binary_targets(rows, label):
    return [
        1 if row['adjudicated_labels'][label] == 'positive' else 0
        for row in rows
    ]


def _metrics(expected, scores, threshold):
    if not expected or len(expected) != len(scores):
        raise ValueError('Expected labels and scores must be non-empty and aligned.')
    if any(value not in (0, 1) for value in expected):
        raise ValueError('Expected labels must be binary.')
    if any(not 0 <= score <= 1 for score in scores):
        raise ValueError('Scores must be probabilities between 0 and 1.')
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1.')

    predicted = [int(score >= threshold) for score in scores]
    return _metrics_from_predictions(
        expected, scores, predicted, threshold
    )


def _metrics_from_predictions(expected, scores, predicted, threshold=None):
    has_both_classes = set(expected) == {0, 1}
    metrics = {
        'records': len(expected),
        'positive_records': sum(expected),
        'negative_records': len(expected) - sum(expected),
        'precision': round(float(precision_score(
            expected, predicted, zero_division=0
        )), 6),
        'recall': round(float(recall_score(
            expected, predicted, zero_division=0
        )), 6),
        'f1': round(float(f1_score(
            expected, predicted, zero_division=0
        )), 6),
        'balanced_accuracy': (
            round(float(balanced_accuracy_score(expected, predicted)), 6)
            if has_both_classes else None
        ),
        'average_precision': (
            round(float(average_precision_score(expected, scores)), 6)
            if has_both_classes else None
        ),
        'brier_score': round(float(brier_score_loss(expected, scores)), 6),
        'expected_calibration_error_10_bins': round(
            expected_calibration_error(expected, scores), 6
        ),
        'confusion_matrix': confusion_matrix(
            expected, predicted, labels=[0, 1]
        ).tolist()
    }
    if threshold is not None:
        metrics['threshold'] = round(float(threshold), 6)
    return metrics


def _summarize_test_metrics(metrics_by_label, values_by_label):
    metric_names = (
        'precision',
        'recall',
        'f1',
        'balanced_accuracy',
        'average_precision',
        'brier_score',
        'expected_calibration_error_10_bins'
    )
    macro = {}
    for metric in metric_names:
        values = [
            metrics[metric] for metrics in metrics_by_label.values()
            if metrics[metric] is not None
        ]
        macro[metric] = (
            round(sum(values) / len(values), 6) if values else None
        )

    all_expected = [
        value for label_values in values_by_label.values()
        for value in label_values['expected']
    ]
    all_scores = [
        value for label_values in values_by_label.values()
        for value in label_values['scores']
    ]
    all_predictions = [
        value for label_values in values_by_label.values()
        for value in label_values['predicted']
    ]
    micro = _metrics_from_predictions(
        all_expected, all_scores, all_predictions
    )
    return {
        'labels_evaluated': len(metrics_by_label),
        'macro_average': macro,
        'micro_average': {
            metric: micro[metric] for metric in metric_names
        },
        'micro_support': micro['records']
    }


def _source_group_metrics(rows, label, model, threshold):
    groups = sorted({row['source_group'] for row in rows})
    result = {}
    for group in groups:
        group_rows = [
            row for row in rows if row['source_group'] == group
        ]
        expected = _binary_targets(group_rows, label)
        scores = _positive_scores(model, group_rows)
        result[group] = _metrics(expected, scores, threshold)
    return result


def _select_threshold(expected, scores):
    candidates = sorted({0.5, *(float(score) for score in scores)})
    return max(
        candidates,
        key=lambda threshold: (
            f1_score(
                expected,
                [int(score >= threshold) for score in scores],
                zero_division=0
            ),
            precision_score(
                expected,
                [int(score >= threshold) for score in scores],
                zero_division=0
            ),
            -abs(threshold - 0.5)
        )
    )


def _positive_scores(model, rows):
    class_index = list(model.classes_).index(1)
    return [
        float(probability[class_index])
        for probability in model.predict_proba([row['text'] for row in rows])
    ]


def train_multilabel_classifier(
    csv_path,
    output_dir=DEFAULT_MODEL_DIR,
    confirm_approved_taxonomy=False,
    confirm_authorized_data=False
):
    if not confirm_approved_taxonomy:
        raise ValueError(
            'Supervisor-approved multi-label criteria must be confirmed '
            'before training.'
        )
    if not confirm_authorized_data:
        raise ValueError(
            'Authorized collection, reuse basis, and anonymization must be '
            'confirmed before training.'
        )

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            'Output directory is not empty. Use a new directory so prior '
            'model artifacts and evaluation reports are not replaced.'
        )

    rows, source_validation = read_training_rows(csv_path)
    pipelines = {}
    thresholds = {}
    untrained_labels = dict(NON_TEXT_LABEL_REASONS)
    label_counts = {}
    validation_metrics = {}
    test_metrics = {}
    test_values_by_label = {}
    test_source_group_metrics = {}
    test_errors = {}

    for label in LABEL_CODES:
        if label not in TEXT_MODEL_LABELS:
            continue
        counts = _label_counts(rows, label)
        label_counts[label] = counts
        if not _has_both_classes(counts):
            untrained_labels[label] = (
                'requires positive and negative adjudicated examples in '
                'train, validation, and test source splits'
            )
            continue

        train_rows = _rows_for_label(rows, 'train', label)
        validation_rows = _rows_for_label(rows, 'validation', label)
        held_out_rows = _rows_for_label(rows, 'test', label)
        model = _make_pipeline()
        model.fit(
            [row['text'] for row in train_rows],
            _binary_targets(train_rows, label)
        )

        validation_targets = _binary_targets(validation_rows, label)
        validation_scores = _positive_scores(model, validation_rows)
        threshold = _select_threshold(
            validation_targets, validation_scores
        )
        test_targets = _binary_targets(held_out_rows, label)
        held_out_scores = _positive_scores(model, held_out_rows)
        metrics = _metrics(test_targets, held_out_scores, threshold)
        metrics['source_groups'] = sorted({
            row['source_group'] for row in held_out_rows
        })
        test_metrics[label] = metrics
        test_values_by_label[label] = {
            'expected': test_targets,
            'scores': held_out_scores,
            'predicted': [
                int(score >= threshold) for score in held_out_scores
            ]
        }
        test_source_group_metrics[label] = _source_group_metrics(
            held_out_rows, label, model, threshold
        )
        validation_metrics[label] = _metrics(
            validation_targets, validation_scores, threshold
        )
        test_errors[label] = [
            {
                'record_id': row['record_id'],
                'source_group': row['source_group'],
                'expected': int(expected),
                'predicted': int(score >= threshold),
                'score': round(float(score), 6)
            }
            for row, expected, score in zip(
                held_out_rows, test_targets, held_out_scores
            )
            if int(expected) != int(score >= threshold)
        ]
        pipelines[label] = model
        thresholds[label] = float(threshold)

    if not pipelines:
        raise ValueError(
            'No text-based category has both adjudicated classes in all '
            'three source-disjoint splits. Add authorized examples before '
            'training.'
        )

    source_groups = {
        split: sorted({
            row['source_group'] for row in rows
            if row['split'] == split
        })
        for split in ('train', 'validation', 'test')
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.joblib'
    metadata_path = output_dir / 'metadata.json'
    joblib.dump(pipelines, model_path)

    metadata = {
        'status': 'experimental_multilabel_classifier',
        'model_name': 'ToxiScope Expert Multi-label Text Classifier',
        'model_type': 'per_label_word_char_tfidf_logistic_regression',
        'scope': 'expert_adjudicated_text_categories_only',
        'trained_labels': list(pipelines),
        'untrained_labels': untrained_labels,
        'decision_thresholds': thresholds,
        'training_counts_by_label_and_split': label_counts,
        'validation': {
            'metrics_by_label': validation_metrics,
            'threshold_selection': (
                'per-label F1 maximization on validation only; ties prefer '
                'higher precision and then a threshold closer to 0.5'
            ),
            'test_used_for_selection': False
        },
        'source_held_out_test': {
            'metrics_by_label': test_metrics,
            'summary': _summarize_test_metrics(
                test_metrics, test_values_by_label
            ),
            'metrics_by_source_group': test_source_group_metrics,
            'calibration_method': (
                'Brier score and 10 equal-width expected calibration error '
                'bins; these are diagnostics, not post-hoc calibration.'
            ),
            'errors_without_text': test_errors,
            'interpretation': (
                'Evaluation uses the preassigned source-disjoint test split. '
                'Metrics are meaningful only if source grouping, data reuse '
                'rights, rubric, and human adjudication are valid. '
                'Source-group metrics may be unstable for small supports.'
            )
        },
        'data_provenance': {
            'csv_sha256': hashlib.sha256(
                Path(csv_path).read_bytes()
            ).hexdigest(),
            'records_validated': source_validation['records'],
            'source_groups': source_groups,
            'rights_and_expertise_verified_by_script': False
        },
        'trained_at': datetime.now(timezone.utc).isoformat(),
        'runtime': {
            'model_file': model_path.name,
            'model_sha256': hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        },
        'disclaimer': (
            'Экспериментальные многометочные признаки предназначены только '
            'для приоритизации ручной проверки, не являются юридической '
            'оценкой или автоматическим решением модерации.'
        )
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8'
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Train and source-holdout evaluate independent text-category '
            'models from expert-adjudicated multi-label annotations.'
        )
    )
    parser.add_argument('csv_path', type=Path)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_MODEL_DIR
    )
    parser.add_argument(
        '--confirm-approved-taxonomy',
        action='store_true',
        help='Confirm the supervisor approved the category definitions.'
    )
    parser.add_argument(
        '--confirm-authorized-data',
        action='store_true',
        help='Confirm data reuse rights and anonymization were reviewed.'
    )
    args = parser.parse_args()
    if not args.confirm_approved_taxonomy:
        parser.error(
            'Do not train until supervisor-approved category definitions '
            'are available.'
        )
    if not args.confirm_authorized_data:
        parser.error(
            'Do not train until data reuse rights and anonymization are '
            'reviewed.'
        )
    metadata = train_multilabel_classifier(
        args.csv_path,
        args.output_dir,
        confirm_approved_taxonomy=args.confirm_approved_taxonomy,
        confirm_authorized_data=args.confirm_authorized_data
    )
    print(json.dumps({
        'status': metadata['status'],
        'trained_labels': metadata['trained_labels'],
        'untrained_labels': metadata['untrained_labels'],
        'source_held_out_test': metadata['source_held_out_test'],
        'notice': metadata['disclaimer']
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
