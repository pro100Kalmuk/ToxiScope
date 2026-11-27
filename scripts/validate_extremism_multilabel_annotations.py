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

from extremism_pilot import normalized_text_hash


LABEL_CODES = (
    'violence_call',
    'terrorism_support',
    'group_hate_incitement',
    'supremacy_inferiority',
    'symbol_promotion',
    'rights_obstruction_call',
    'official_false_accusation'
)
LABEL_STATES = {'positive', 'negative', 'uncertain', 'not_applicable'}
SPLITS = {'train', 'validation', 'test'}
MODALITIES = {'text', 'ocr_verified'}
FACT_CHECK_STATES = {
    'not_applicable',
    'pending',
    'verified_false',
    'verified_true',
    'inconclusive'
}
KNOWLEDGE_STATES = {
    'not_assessed',
    'evidence_of_prior_knowledge',
    'no_evidence',
    'inconclusive'
}
VISUAL_REVIEW_STATES = {'not_applicable', 'pending', 'verified'}
MIN_SOURCE_GROUPS = 8
MIN_GROUPS_PER_SPLIT = 2

REQUIRED_COLUMNS = {
    'record_id',
    'source_group',
    'split',
    'modality',
    'text',
    'context',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'annotator_1_id',
    'annotator_1_qualification',
    'annotator_1_labels_json',
    'annotator_1_spans_json',
    'annotator_1_rationale_code',
    'annotator_2_id',
    'annotator_2_qualification',
    'annotator_2_labels_json',
    'annotator_2_spans_json',
    'annotator_2_rationale_code',
    'adjudicator_id',
    'adjudicator_qualification',
    'adjudicated_labels_json',
    'adjudicated_spans_json',
    'adjudication_note',
    'fact_check_status',
    'knowledge_status',
    'fact_check_evidence_ref',
    'knowledge_evidence_ref',
    'visual_review_status',
    'visual_evidence_ref'
}
REQUIRED_VALUES = (
    'record_id',
    'source_group',
    'split',
    'modality',
    'text',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'annotator_1_id',
    'annotator_1_qualification',
    'annotator_1_labels_json',
    'annotator_1_spans_json',
    'annotator_1_rationale_code',
    'annotator_2_id',
    'annotator_2_qualification',
    'annotator_2_labels_json',
    'annotator_2_spans_json',
    'annotator_2_rationale_code',
    'adjudicator_id',
    'adjudicator_qualification',
    'adjudicated_labels_json',
    'adjudicated_spans_json',
    'fact_check_status',
    'knowledge_status',
    'visual_review_status'
)
ANNOTATION_FIELDS = (
    ('annotator_1_labels_json', 'annotator_1_spans_json'),
    ('annotator_2_labels_json', 'annotator_2_spans_json'),
    ('adjudicated_labels_json', 'adjudicated_spans_json')
)


def _parse_json_cell(row, field, line_number):
    try:
        return json.loads(row[field])
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(
            f'CSV row {line_number} has invalid JSON in {field}.'
        ) from error


def _validate_labels(value, field, line_number):
    if not isinstance(value, dict) or set(value) != set(LABEL_CODES):
        raise ValueError(
            f'CSV row {line_number} {field} must contain exactly the '
            'seven configured label codes.'
        )
    for label, state in value.items():
        if not isinstance(state, str) or state not in LABEL_STATES:
            raise ValueError(
                f'CSV row {line_number} has an invalid state for {label}.'
            )
        if state == 'not_applicable' and label != 'symbol_promotion':
            raise ValueError(
                f'CSV row {line_number} may use not_applicable only for '
                'symbol_promotion.'
            )
    return value


def _validate_spans(value, labels, text, field, line_number):
    if not isinstance(value, list):
        raise ValueError(
            f'CSV row {line_number} {field} must be a JSON list.'
        )
    spans_by_label = Counter()
    for span in value:
        if not isinstance(span, dict) or set(span) != {
            'label', 'start', 'end'
        }:
            raise ValueError(
                f'CSV row {line_number} has an invalid span object in '
                f'{field}.'
            )
        label = span['label']
        start = span['start']
        end = span['end']
        if label not in LABEL_CODES:
            raise ValueError(
                f'CSV row {line_number} has an unknown span label.'
            )
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(text)
        ):
            raise ValueError(
                f'CSV row {line_number} has an out-of-range text span.'
            )
        if labels[label] not in {'positive', 'uncertain'}:
            raise ValueError(
                f'CSV row {line_number} has a span for a non-positive or '
                'non-uncertain label.'
            )
        spans_by_label[label] += 1

    missing_positive_spans = [
        label for label, state in labels.items()
        if state == 'positive' and spans_by_label[label] == 0
    ]
    if missing_positive_spans:
        raise ValueError(
            f'CSV row {line_number} lacks evidence spans for positive '
            f'labels: {", ".join(sorted(missing_positive_spans))}.'
        )


def validate_annotation_payload(
    labels_json, spans_json, text, line_number
):
    try:
        labels_value = json.loads(labels_json)
        spans_value = json.loads(spans_json)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(
            f'CSV row {line_number} has invalid annotation JSON.'
        ) from error
    labels = _validate_labels(
        labels_value, 'labels_json', line_number
    )
    _validate_spans(
        spans_value, labels, text, 'spans_json', line_number
    )
    return labels, spans_value


def _validate_external_evidence(row, line_number):
    fact_status = row['fact_check_status']
    knowledge_status = row['knowledge_status']
    if fact_status not in FACT_CHECK_STATES:
        raise ValueError(
            f'CSV row {line_number} has an invalid fact_check_status.'
        )
    if knowledge_status not in KNOWLEDGE_STATES:
        raise ValueError(
            f'CSV row {line_number} has an invalid knowledge_status.'
        )
    for labels_field, _ in ANNOTATION_FIELDS:
        labels = _parse_json_cell(row, labels_field, line_number)
        if (
            labels.get('official_false_accusation') == 'positive'
            and (
                fact_status != 'verified_false'
                or knowledge_status != 'evidence_of_prior_knowledge'
                or not (row.get('fact_check_evidence_ref') or '').strip()
                or not (row.get('knowledge_evidence_ref') or '').strip()
            )
        ):
            raise ValueError(
                f'CSV row {line_number} cannot mark '
                'official_false_accusation positive without verified '
                'falsity and separate evidence of prior knowledge.'
            )


def _validate_visual_evidence(row, labels_by_field, line_number):
    modality = row['modality']
    visual_status = row['visual_review_status']
    if modality not in MODALITIES:
        raise ValueError(f'CSV row {line_number} has an invalid modality.')
    if visual_status not in VISUAL_REVIEW_STATES:
        raise ValueError(
            f'CSV row {line_number} has an invalid visual_review_status.'
        )
    symbol_positive = any(
        labels.get('symbol_promotion') == 'positive'
        for labels in labels_by_field.values()
    )
    if symbol_positive and (
        modality != 'ocr_verified'
        or visual_status != 'verified'
        or not (row.get('visual_evidence_ref') or '').strip()
    ):
        raise ValueError(
            f'CSV row {line_number} cannot mark symbol_promotion positive '
            'without verified visual evidence.'
        )
    if modality == 'text' and (
        visual_status != 'not_applicable'
        or (row.get('visual_evidence_ref') or '').strip()
    ):
        raise ValueError(
            f'CSV row {line_number} has visual evidence on a text-only row.'
        )
    if modality == 'text' and any(
        labels.get('symbol_promotion') != 'not_applicable'
        for labels in labels_by_field.values()
    ):
        raise ValueError(
            f'CSV row {line_number} must mark symbol_promotion '
            'not_applicable for text-only records.'
        )
    if modality == 'ocr_verified' and any(
        labels.get('symbol_promotion') == 'not_applicable'
        for labels in labels_by_field.values()
    ):
        raise ValueError(
            f'CSV row {line_number} must assess symbol_promotion for '
            'OCR-verified records.'
        )


def validate_multilabel_annotations(path):
    path = Path(path)
    with path.open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not REQUIRED_COLUMNS.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                'Multi-label annotation CSV is missing required columns.'
            )
        rows = list(reader)
    if not rows:
        raise ValueError(
            'Multi-label annotation CSV has a header only; no expert '
            'annotations are present.'
        )

    record_ids = set()
    text_hashes = set()
    group_splits = {}
    groups_by_split = {split: set() for split in SPLITS}
    label_counts = {
        split: {label: Counter() for label in LABEL_CODES}
        for split in SPLITS
    }
    disagreements = Counter()

    for line_number, row in enumerate(rows, start=2):
        missing = [
            field for field in REQUIRED_VALUES
            if not (row.get(field) or '').strip()
        ]
        if missing:
            raise ValueError(
                f'CSV row {line_number} is missing required values: '
                f'{", ".join(missing)}.'
            )

        record_id = row['record_id'].strip()
        source_group = row['source_group'].strip().casefold()
        split = row['split'].strip().casefold()
        text = row['text']
        if record_id in record_ids:
            raise ValueError(f'CSV row {line_number} repeats record_id.')
        record_ids.add(record_id)
        if split not in SPLITS:
            raise ValueError(f'CSV row {line_number} has an invalid split.')
        existing_split = group_splits.get(source_group)
        if existing_split is not None and existing_split != split:
            raise ValueError(
                f'CSV row {line_number} leaks source_group across splits.'
            )
        group_splits[source_group] = split
        groups_by_split[split].add(source_group)

        text_hash = normalized_text_hash(text)
        if text_hash in text_hashes:
            raise ValueError(
                f'CSV row {line_number} repeats a normalized text.'
            )
        text_hashes.add(text_hash)

        labels_by_field = {}
        for labels_field, spans_field in ANNOTATION_FIELDS:
            labels, _ = validate_annotation_payload(
                row[labels_field],
                row[spans_field],
                text,
                line_number
            )
            labels_by_field[labels_field] = labels

        _validate_external_evidence(row, line_number)
        _validate_visual_evidence(
            row, labels_by_field, line_number
        )

        reviewer_ids = {
            row['annotator_1_id'].strip(),
            row['annotator_2_id'].strip(),
            row['adjudicator_id'].strip()
        }
        if len(reviewer_ids) != 3:
            raise ValueError(
                f'CSV row {line_number} requires two distinct annotators '
                'and a separate adjudicator.'
            )
        first = labels_by_field['annotator_1_labels_json']
        second = labels_by_field['annotator_2_labels_json']
        adjudicated = labels_by_field['adjudicated_labels_json']
        for label in LABEL_CODES:
            label_counts[split][label][adjudicated[label]] += 1
            disagreements[label] += first[label] != second[label]

    if len(group_splits) < MIN_SOURCE_GROUPS:
        raise ValueError(
            f'At least {MIN_SOURCE_GROUPS} distinct source groups are '
            'required for source-disjoint evaluation.'
        )
    if any(
        len(groups_by_split[split]) < MIN_GROUPS_PER_SPLIT
        for split in SPLITS
    ):
        raise ValueError(
            'Each of train, validation, and test must contain at least '
            f'{MIN_GROUPS_PER_SPLIT} distinct source groups.'
        )

    return {
        'status': 'validated_structure_only',
        'records': len(rows),
        'distinct_source_groups': len(group_splits),
        'source_groups_by_split': {
            split: len(groups_by_split[split])
            for split in sorted(SPLITS)
        },
        'adjudicated_label_states_by_split': {
            split: {
                label: dict(sorted(counts.items()))
                for label, counts in sorted(label_counts[split].items())
            }
            for split in sorted(SPLITS)
        },
        'annotator_disagreements_by_label': dict(
            sorted(disagreements.items())
        ),
        'csv_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'disclaimer': (
            'Structural validation only. It does not verify source rights, '
            'expert qualifications, visual/fact-check evidence, label '
            'correctness, or legal classification.'
        )
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Validate the structure of an expert-annotated multi-label '
            'extremism dataset; this does not train a model.'
        )
    )
    parser.add_argument('csv_path', type=Path)
    args = parser.parse_args()
    print(json.dumps(
        validate_multilabel_annotations(args.csv_path),
        ensure_ascii=False,
        indent=2
    ))


if __name__ == '__main__':
    main()
