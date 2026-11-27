import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

import extremism_target
from extremism_pilot import normalized_text_hash


REQUIRED_COLUMNS = {
    'record_id',
    'source_group',
    'text',
    'context',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'annotator_id',
    'target_label',
    'stance',
    'rationale_code',
    'confidence'
}
TARGET_LABELS = {
    'extremism_candidate',
    'terrorism_candidate',
    'not_target',
    'uncertain'
}
POSITIVE_LABELS = {'extremism_candidate', 'terrorism_candidate'}
STANCE_LABELS = {
    'supports_or_promotes',
    'opposes_or_reports',
    'unrelated',
    'uncertain'
}
RATIONALE_CODES = {
    'explicit_support',
    'recruitment_or_mobilization',
    'neutral_reporting',
    'condemnation_or_counter_speech',
    'unrelated_or_no_target',
    'insufficient_context',
    'other'
}
CONFIDENCE_LEVELS = {'low', 'medium', 'high'}


def read_pilot_annotations(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not REQUIRED_COLUMNS.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                'Self-annotation CSV is missing required columns.'
            )
        rows = list(reader)

    if not rows:
        raise ValueError('Self-annotation CSV contains no records.')

    record_ids = set()
    text_hashes = set()
    normalized_rows = []
    for line_number, row in enumerate(rows, start=2):
        normalized = {
            field: (row.get(field) or '').strip()
            for field in REQUIRED_COLUMNS
        }
        for field in (
            'record_id',
            'source_group',
            'text',
            'source_provenance',
            'reuse_basis',
            'annotation_protocol_version',
            'annotator_id',
            'target_label',
            'stance',
            'rationale_code',
            'confidence'
        ):
            if not normalized[field]:
                raise ValueError(
                    f'CSV row {line_number} is missing {field}.'
                )
        if normalized['record_id'] in record_ids:
            raise ValueError(
                f'CSV row {line_number} repeats record_id.'
            )
        record_ids.add(normalized['record_id'])

        text_hash = normalized_text_hash(normalized['text'])
        if text_hash in text_hashes:
            raise ValueError(
                f'CSV row {line_number} repeats normalized text.'
            )
        text_hashes.add(text_hash)
        if normalized['target_label'] not in TARGET_LABELS:
            raise ValueError(
                f'CSV row {line_number} has an invalid target_label.'
            )
        if normalized['stance'] not in STANCE_LABELS:
            raise ValueError(f'CSV row {line_number} has an invalid stance.')
        if normalized['rationale_code'] not in RATIONALE_CODES:
            raise ValueError(
                f'CSV row {line_number} has an invalid rationale_code.'
            )
        if normalized['confidence'] not in CONFIDENCE_LEVELS:
            raise ValueError(
                f'CSV row {line_number} has an invalid confidence.'
            )
        normalized_rows.append(normalized)
    return normalized_rows


def load_candidate_models():
    candidate_directories = {
        'benchmark': extremism_target.DEFAULT_BENCHMARK_DIR,
        'synthetic': extremism_target.DEFAULT_SYNTHETIC_DIR
    }
    models = {}
    for name, directory in candidate_directories.items():
        model = extremism_target.load_target_model(
            artifact_dir=directory
        )
        if model is None:
            raise FileNotFoundError(
                f'The {name} candidate is not available at {directory}.'
            )
        models[name] = model
    return models


def _binary_target(label):
    if label == 'uncertain':
        return None
    return int(label in POSITIVE_LABELS)


def evaluate_self_annotation_pilot(csv_path, models=None):
    rows = read_pilot_annotations(csv_path)
    if models is None:
        models = load_candidate_models()
    if not models:
        raise ValueError('At least one candidate model is required.')

    evaluated_rows = [
        row for row in rows
        if _binary_target(row['target_label']) is not None
    ]
    if not evaluated_rows:
        raise ValueError(
            'At least one record must have a non-uncertain target_label.'
        )

    y_true = [
        _binary_target(row['target_label'])
        for row in evaluated_rows
    ]
    label_counts = Counter(row['target_label'] for row in rows)
    stance_counts = Counter(row['stance'] for row in rows)
    warnings = [
        'Single-researcher pilot only; labels are not expert-adjudicated.'
    ]
    if len({row['source_group'].casefold() for row in rows}) < 2:
        warnings.append(
            'Fewer than two source groups; transfer to new sources is untested.'
        )
    if set(y_true) != {0, 1}:
        warnings.append(
            'The annotated pilot does not contain both binary target classes.'
        )

    model_results = {}
    for name, model in models.items():
        predictions = model.predict_batch([
            row['text'] for row in evaluated_rows
        ])
        if len(predictions) != len(evaluated_rows):
            raise ValueError(
                f'The {name} model returned the wrong number of predictions.'
            )
        predicted_labels = [
            prediction.get('predicted_label')
            for prediction in predictions
        ]
        if any(
            label not in {'extremism_candidate', 'not_target'}
            for label in predicted_labels
        ):
            raise ValueError(
                f'The {name} model returned an unsupported target label.'
            )
        y_pred = [
            int(label == 'extremism_candidate')
            for label in predicted_labels
        ]
        predicted_by_stance = defaultdict(Counter)
        for row, label in zip(evaluated_rows, predicted_labels):
            predicted_by_stance[row['stance']][label] += 1

        metadata = model.metadata
        model_results[name] = {
            'model_name': metadata.get('model_name'),
            'scope': metadata.get('scope'),
            'decision_threshold': metadata.get(
                'decision_thresholds', {}
            ).get('extremism_candidate'),
            'evaluated_records': len(evaluated_rows),
            'predicted_label_counts': dict(sorted(
                Counter(predicted_labels).items()
            )),
            'predicted_counts_by_stance': {
                stance: dict(sorted(counts.items()))
                for stance, counts in sorted(predicted_by_stance.items())
            },
            'metrics': {
                'accuracy': round(float(accuracy_score(y_true, y_pred)), 6),
                'precision': round(float(precision_score(
                    y_true, y_pred, zero_division=0
                )), 6),
                'recall': round(float(recall_score(
                    y_true, y_pred, zero_division=0
                )), 6),
                'f1': round(float(f1_score(
                    y_true, y_pred, zero_division=0
                )), 6),
                'macro_f1': round(float(f1_score(
                    y_true,
                    y_pred,
                    average='macro',
                    labels=[0, 1],
                    zero_division=0
                )), 6),
                'confusion_matrix_labels': ['not_target', 'target_candidate'],
                'confusion_matrix': confusion_matrix(
                    y_true, y_pred, labels=[0, 1]
                ).tolist(),
                'classification_report': classification_report(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                    target_names=['not_target', 'target_candidate'],
                    output_dict=True,
                    zero_division=0
                )
            }
        }

    return {
        'status': 'self_annotation_pilot_evaluated',
        'evaluation_kind': 'single_researcher_pilot',
        'independent_expert_test': False,
        'model_artifacts_modified': False,
        'target_mapping': {
            'positive_reference_labels': sorted(POSITIVE_LABELS),
            'negative_reference_label': 'not_target',
            'model_positive_label': 'extremism_candidate',
            'limitation': (
                'terrorism_candidate is merged into target_candidate; '
                'the current binary models do not classify terrorism '
                'separately.'
            )
        },
        'records': len(rows),
        'evaluated_records': len(evaluated_rows),
        'excluded_uncertain_records': len(rows) - len(evaluated_rows),
        'distinct_source_groups': len({
            row['source_group'].casefold() for row in rows
        }),
        'target_label_counts': dict(sorted(label_counts.items())),
        'stance_counts': dict(sorted(stance_counts.items())),
        'models': model_results,
        'warnings': warnings,
        'disclaimer': (
            'Metrics measure agreement with one researcher’s provisional '
            'labels. They are exploratory only, do not establish expert '
            'accuracy, and must not be used as evidence of legal classification.'
        )
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Compare extremism candidates against a single-researcher '
            'pilot annotation CSV.'
        )
    )
    parser.add_argument('csv_path', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--confirm-single-researcher-pilot',
        action='store_true',
        help=(
            'Confirm this is an authorized, anonymized, single-researcher '
            'pilot and not an expert test.'
        )
    )
    args = parser.parse_args()
    if not args.confirm_single_researcher_pilot:
        parser.error(
            'Use --confirm-single-researcher-pilot only for an authorized, '
            'anonymized exploratory set.'
        )
    if args.output.resolve() == args.csv_path.resolve():
        parser.error('Report output must not overwrite the annotation CSV.')
    if args.output.exists():
        parser.error('Refusing to overwrite an existing report.')

    result = evaluate_self_annotation_pilot(args.csv_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')


if __name__ == '__main__':
    main()
