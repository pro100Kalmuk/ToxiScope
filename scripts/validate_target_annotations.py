import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from extremism_pilot import normalized_text_hash


ALLOWED_LABELS = {
    'extremism_candidate',
    'terrorism_candidate',
    'not_target',
    'uncertain'
}
ANNOTATION_LABEL_ORDER = (
    'extremism_candidate',
    'terrorism_candidate',
    'not_target',
    'uncertain'
)
REQUIRED_COLUMNS = {
    'record_id',
    'source_group',
    'text',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'annotator_1_id',
    'annotator_1_qualification',
    'annotator_1_label',
    'annotator_1_rationale_code',
    'annotator_2_id',
    'annotator_2_qualification',
    'annotator_2_label',
    'annotator_2_rationale_code',
    'adjudicator_id',
    'adjudicator_qualification',
    'adjudicated_label'
}
REQUIRED_VALUES = (
    'record_id',
    'source_group',
    'text',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'annotator_1_id',
    'annotator_1_qualification',
    'annotator_1_rationale_code',
    'annotator_2_id',
    'annotator_2_qualification',
    'annotator_2_rationale_code',
    'adjudicator_id',
    'adjudicator_qualification'
)


def validate_target_annotations(path):
    path = Path(path)
    with path.open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not REQUIRED_COLUMNS.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                'Target annotation CSV is missing required provenance, '
                'protocol, or independent review columns.'
            )
        rows = list(reader)
    if not rows:
        raise ValueError('Target annotation CSV contains no annotated rows.')

    record_ids = set()
    text_hashes = set()
    source_groups = set()
    label_counts = Counter()
    annotator_1_counts = Counter()
    annotator_2_counts = Counter()
    confusion_counts = {
        first: Counter() for first in ANNOTATION_LABEL_ORDER
    }
    disagreements = 0
    for line_number, row in enumerate(rows, start=2):
        value = lambda field: (row.get(field) or '').strip()
        missing = [field for field in REQUIRED_VALUES if not value(field)]
        if missing:
            raise ValueError(
                f'CSV row {line_number} is missing required values: '
                f'{", ".join(missing)}.'
            )
        record_id = value('record_id')
        if record_id in record_ids:
            raise ValueError(f'CSV row {line_number} repeats record_id.')
        record_ids.add(record_id)

        text_hash = normalized_text_hash(value('text'))
        if text_hash in text_hashes:
            raise ValueError(
                f'CSV row {line_number} repeats a normalized text.'
            )
        text_hashes.add(text_hash)
        source_groups.add(value('source_group').casefold())

        annotator_ids = {
            value('annotator_1_id'),
            value('annotator_2_id'),
            value('adjudicator_id')
        }
        if len(annotator_ids) != 3:
            raise ValueError(
                f'CSV row {line_number} requires two distinct annotators '
                'and a separate adjudicator.'
            )
        labels = [
            value('annotator_1_label'),
            value('annotator_2_label'),
            value('adjudicated_label')
        ]
        if any(label not in ALLOWED_LABELS for label in labels):
            raise ValueError(f'CSV row {line_number} has an invalid label.')
        disagreements += labels[0] != labels[1]
        annotator_1_counts[labels[0]] += 1
        annotator_2_counts[labels[1]] += 1
        confusion_counts[labels[0]][labels[1]] += 1
        label_counts[labels[2]] += 1

    if len(source_groups) < 2:
        raise ValueError(
            'Target annotations must include at least two source groups '
            'to support source-separated evaluation.'
        )
    record_count = len(rows)
    observed_agreement = 1 - disagreements / record_count
    expected_agreement = sum(
        annotator_1_counts[label]
        * annotator_2_counts[label]
        / record_count ** 2
        for label in ANNOTATION_LABEL_ORDER
    )
    kappa_denominator = 1 - expected_agreement
    cohen_kappa = (
        None
        if math.isclose(kappa_denominator, 0.0, abs_tol=1e-12)
        else (observed_agreement - expected_agreement) / kappa_denominator
    )
    return {
        'status': 'validated_structure_only',
        'records': record_count,
        'distinct_source_groups': len(source_groups),
        'adjudicated_label_counts': dict(sorted(label_counts.items())),
        'annotator_disagreements': disagreements,
        'inter_annotator_agreement': {
            'labels': list(ANNOTATION_LABEL_ORDER),
            'observed_agreement': round(observed_agreement, 6),
            'cohen_kappa': (
                round(cohen_kappa, 6) if cohen_kappa is not None else None
            ),
            'confusion_matrix': [
                [
                    confusion_counts[first][second]
                    for second in ANNOTATION_LABEL_ORDER
                ]
                for first in ANNOTATION_LABEL_ORDER
            ],
            'confusion_matrix_orientation': (
                'rows=annotator_1, columns=annotator_2'
            )
        },
        'csv_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'disclaimer': (
            'Structural validation only. It does not verify source rights, '
            'expert qualifications, label correctness, or legal classification.'
        )
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Validate the structure of a target-specific, expert-annotated '
            'CSV without training or evaluating a model.'
        )
    )
    parser.add_argument('csv_path', type=Path)
    args = parser.parse_args()
    print(json.dumps(
        validate_target_annotations(args.csv_path),
        ensure_ascii=False,
        indent=2
    ))


if __name__ == '__main__':
    main()
