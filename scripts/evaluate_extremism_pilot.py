import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from extremism_pilot import load_pilot_model, normalized_text_hash


REQUIRED_COLUMNS = {
    'record_id',
    'text',
    'source_group',
    'source_provenance',
    'reuse_basis',
    'annotator_1_id',
    'annotator_1_qualification',
    'annotator_1_label',
    'annotator_2_id',
    'annotator_2_qualification',
    'annotator_2_label',
    'adjudicator_id',
    'adjudicator_qualification',
    'adjudicated_label'
}


def read_independent_expert_test(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not REQUIRED_COLUMNS.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                'Test CSV must contain the documented provenance, '
                'two-annotator, and adjudication columns.'
            )
        rows = list(reader)

    if not rows:
        raise ValueError('Independent expert test CSV is empty.')
    def value(row, name):
        return (row.get(name) or '').strip()

    required_text_fields = (
        'record_id',
        'text',
        'source_group',
        'source_provenance',
        'reuse_basis',
        'annotator_1_id',
        'annotator_2_id',
        'adjudicator_id'
    )
    for index, row in enumerate(rows, start=2):
        if any(not value(row, name) for name in required_text_fields):
            raise ValueError(f'Test CSV row {index} has missing provenance.')
        if value(row, 'annotator_1_id') == value(row, 'annotator_2_id'):
            raise ValueError(
                f'Test CSV row {index} must have two distinct annotators.'
            )
        if any(not value(row, name) for name in (
            'annotator_1_qualification',
            'annotator_2_qualification',
            'adjudicator_qualification'
        )):
            raise ValueError(
                f'Test CSV row {index} is missing expert role/qualification.'
            )
        for field in (
            'annotator_1_label',
            'annotator_2_label',
            'adjudicated_label'
        ):
            if value(row, field) not in {'safe', 'unsafe'}:
                raise ValueError(
                    f'Test CSV row {index} has an invalid {field}.'
                )
    record_ids = [value(row, 'record_id') for row in rows]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError('Test CSV record_id values must be unique.')
    return rows


def evaluate(path, model=None):
    rows = read_independent_expert_test(path)
    if model is None:
        model = load_pilot_model()
    if model is None:
        raise FileNotFoundError(
            'Experimental pilot is not trained. Run scripts/train_extremism_pilot.py.'
        )
    training = model.metadata['training_dataset']
    benchmark_source_group = training['source_group']
    reused_groups = {
        row['source_group'].strip()
        for row in rows
        if row['source_group'].strip().casefold()
        == benchmark_source_group.casefold()
    }
    if reused_groups:
        raise ValueError(
            'Independent test contains the pilot training benchmark source group.'
        )

    training_hashes = set(model.metadata['training_text_sha256'])
    test_hashes = {normalized_text_hash(row['text']) for row in rows}
    overlaps = training_hashes.intersection(test_hashes)
    if overlaps:
        raise ValueError(
            f'Independent test contains {len(overlaps)} exact training-text duplicates.'
        )

    y_true = [
        1 if row['adjudicated_label'].strip() == 'unsafe' else 0
        for row in rows
    ]
    predictions = [model.predict(row['text']) for row in rows]
    signal_to_label = {'safe': 0, 'unsafe': 1, 'uncertain': -1}
    y_pred = [
        signal_to_label[prediction['signal']]
        for prediction in predictions
    ]
    source_group_ids = sorted({
        row['source_group'].strip() for row in rows
    })
    source_groups = {
        group.casefold() for group in source_group_ids
    }
    if len(source_groups) < 2:
        raise ValueError(
            'Independent expert test must contain at least two source groups.'
        )
    if set(y_true) != {0, 1}:
        raise ValueError(
            'Independent expert test must contain both adjudicated labels.'
        )
    label_counts = Counter('unsafe' if label else 'safe' for label in y_true)
    covered = [
        index for index, prediction in enumerate(y_pred)
        if prediction != -1
    ]
    covered_true = [y_true[index] for index in covered]
    covered_pred = [y_pred[index] for index in covered]
    false_positives = sum(
        actual == 0 and predicted == 1
        for actual, predicted in zip(covered_true, covered_pred)
    )
    false_negatives = sum(
        actual == 1 and predicted == 0
        for actual, predicted in zip(covered_true, covered_pred)
    )
    unsafe_count = sum(label == 1 for label in y_true)
    detected_unsafe = sum(
        actual == 1 and predicted == 1
        for actual, predicted in zip(y_true, y_pred)
    )
    error_rows = [
        {
            'record_id': rows[index]['record_id'].strip(),
            'source_group': rows[index]['source_group'].strip(),
            'adjudicated_label': 'unsafe' if y_true[index] else 'safe',
            'pilot_signal': (
                'uncertain' if y_pred[index] == -1
                else 'unsafe' if y_pred[index] == 1
                else 'safe'
            ),
            'unsafe_score': predictions[index]['unsafe_score']
        }
        for index in range(len(rows))
        if y_pred[index] == -1 or y_pred[index] != y_true[index]
    ]
    return {
        'status': 'independent_expert_test_evaluated',
        'model': model.metadata['model_name'],
        'dataset': training['id'],
        'test_records': len(rows),
        'distinct_source_groups': len(source_groups),
        'source_group_ids': source_group_ids,
        'adjudicated_label_counts': dict(label_counts),
        'metrics': {
            'coverage': round(len(covered) / len(rows), 6),
            'abstention_rate': round(
                (len(rows) - len(covered)) / len(rows), 6
            ),
            'selective_accuracy': round(
                float(accuracy_score(covered_true, covered_pred))
                if covered else 0.0,
                6
            ),
            'selective_macro_f1': round(
                float(f1_score(
                    covered_true,
                    covered_pred,
                    average='macro',
                    labels=[0, 1],
                    zero_division=0
                )) if covered else 0.0,
                6
            ),
            'unsafe_detection_recall_all_records': round(
                detected_unsafe / unsafe_count if unsafe_count else 0.0,
                6
            ),
            'confusion_matrix_labels': ['safe', 'unsafe', 'uncertain'],
            'confusion_matrix': confusion_matrix(
                y_true, y_pred, labels=[0, 1, -1]
            ).tolist(),
            'selective_classification_report': (
                classification_report(
                    covered_true,
                    covered_pred,
                    labels=[0, 1],
                    target_names=['safe', 'unsafe'],
                    output_dict=True,
                    zero_division=0
                ) if covered else {}
            ),
            'false_positive_count_on_covered': false_positives,
            'false_negative_count_on_covered': false_negatives,
            'abstained_count': len(rows) - len(covered)
        },
        'error_analysis': {
            'cases_without_text': error_rows
        },
        'test_csv_sha256': hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest(),
        'disclaimer': (
            'Metrics describe agreement with the supplied adjudicated labels; '
            'they are not a legal determination or proof of generalization.'
        )
    }


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate the pilot on a separate expert-adjudicated CSV.'
    )
    parser.add_argument('csv_path', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument(
        '--confirm-independent-expert-test',
        action='store_true',
        help=(
            'Confirm this is a newly collected, permitted, independently '
            'annotated and adjudicated test set.'
        )
    )
    args = parser.parse_args()
    if not args.confirm_independent_expert_test:
        parser.error(
            'Use --confirm-independent-expert-test only after verifying '
            'dataset rights and annotation procedure.'
        )
    result = evaluate(args.csv_path)
    output = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(output, encoding='utf-8')
        model = load_pilot_model()
        if model is not None:
            metadata_path = model.metadata.get('_metadata_path')
            if metadata_path:
                metadata_path = Path(metadata_path)
                metadata = json.loads(
                    metadata_path.read_text(encoding='utf-8')
                )
                metadata['independent_expert_test'] = {
                    'status': 'evaluated',
                    'report_path': str(args.output),
                    'report_sha256': hashlib.sha256(
                        args.output.read_bytes()
                    ).hexdigest(),
                    'test_csv_sha256': result['test_csv_sha256'],
                    'test_records': result['test_records'],
                    'distinct_source_groups':
                        result['distinct_source_groups']
                }
                metadata_path.write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8'
                )
    print(output, end='')


if __name__ == '__main__':
    main()
