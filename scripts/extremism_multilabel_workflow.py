import argparse
import csv
import json
import random
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from extremism_pilot import normalized_text_hash
from scripts.validate_extremism_multilabel_annotations import (
    MIN_GROUPS_PER_SPLIT,
    MIN_SOURCE_GROUPS,
    MODALITIES,
    SPLITS,
    validate_annotation_payload,
    validate_multilabel_annotations
)


POOL_COLUMNS = (
    'record_id',
    'source_group',
    'split',
    'modality',
    'text',
    'context',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'visual_evidence_ref'
)
MANIFEST_COLUMNS = (
    'record_id',
    'source_group',
    'split',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'modality',
    'visual_evidence_ref'
)
BATCH_COLUMNS = (
    'record_id',
    'text',
    'context',
    'modality',
    'annotation_protocol_version',
    'visual_evidence_ref',
    'annotator_id',
    'annotator_qualification',
    'labels_json',
    'spans_json',
    'rationale_code'
)
ANNOTATOR_FIELDS = (
    'id',
    'qualification',
    'labels_json',
    'spans_json',
    'rationale_code'
)
ANNOTATOR_BATCH_FIELD_NAMES = {
    'id': 'annotator_id',
    'qualification': 'annotator_qualification',
    'labels_json': 'labels_json',
    'spans_json': 'spans_json',
    'rationale_code': 'rationale_code'
}
ADJUDICATION_COLUMNS = (
    'record_id',
    'text',
    'context',
    'modality',
    'annotation_protocol_version',
    'visual_evidence_ref',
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
    'visual_review_status'
)
ANNOTATION_OUTPUT_COLUMNS = (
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
)


def _read_csv(path, required_columns, description):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not required_columns.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'{description} is missing required columns.')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{description} contains no rows.')
    return rows


def _required_value(row, field, line_number, description):
    value = (row.get(field) or '').strip()
    if not value:
        raise ValueError(
            f'{description} row {line_number} is missing {field}.'
        )
    return value


def _annotator_value(row, field):
    return row[ANNOTATOR_BATCH_FIELD_NAMES[field]]


def _write_rows(path, columns, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _ensure_new_paths(paths, input_paths=()):
    normalized_inputs = {Path(path).resolve() for path in input_paths}
    normalized_paths = [Path(path).resolve() for path in paths]
    if len(set(normalized_paths)) != len(normalized_paths):
        raise ValueError('Output paths must be different.')
    if any(path in normalized_inputs for path in normalized_paths):
        raise ValueError('Output paths must not overwrite an input file.')
    for path in normalized_paths:
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite {path}.')
    for path in normalized_paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def read_candidate_pool(path):
    rows = _read_csv(path, set(POOL_COLUMNS), 'Candidate pool')
    normalized_rows = []
    record_ids = set()
    text_hashes = set()
    group_splits = {}
    groups_by_split = {split: set() for split in SPLITS}

    required_fields = (
        'record_id',
        'source_group',
        'split',
        'modality',
        'text',
        'source_provenance',
        'reuse_basis',
        'annotation_protocol_version'
    )
    for line_number, row in enumerate(rows, start=2):
        normalized = {
            field: (row.get(field) or '').strip()
            for field in POOL_COLUMNS
        }
        for field in required_fields:
            if not normalized[field]:
                raise ValueError(
                    f'Candidate pool row {line_number} is missing {field}.'
                )
        normalized['split'] = normalized['split'].casefold()
        normalized['modality'] = normalized['modality'].casefold()
        if normalized['split'] not in SPLITS:
            raise ValueError(
                f'Candidate pool row {line_number} has an invalid split.'
            )
        if normalized['modality'] not in MODALITIES:
            raise ValueError(
                f'Candidate pool row {line_number} has an invalid modality.'
            )
        if (
            normalized['modality'] == 'text'
            and normalized['visual_evidence_ref']
        ):
            raise ValueError(
                f'Candidate pool row {line_number} has visual evidence '
                'for a text-only record.'
            )
        if (
            normalized['modality'] == 'ocr_verified'
            and not normalized['visual_evidence_ref']
        ):
            raise ValueError(
                f'Candidate pool row {line_number} requires a visual '
                'evidence reference for OCR-verified content.'
            )
        if normalized['record_id'] in record_ids:
            raise ValueError(
                f'Candidate pool row {line_number} repeats record_id.'
            )
        record_ids.add(normalized['record_id'])
        text_hash = normalized_text_hash(normalized['text'])
        if text_hash in text_hashes:
            raise ValueError(
                f'Candidate pool row {line_number} repeats a normalized text.'
            )
        text_hashes.add(text_hash)

        source_group = normalized['source_group'].casefold()
        split = normalized['split']
        existing_split = group_splits.get(source_group)
        if existing_split is not None and existing_split != split:
            raise ValueError(
                f'Candidate pool row {line_number} assigns one source_group '
                'to multiple splits.'
            )
        group_splits[source_group] = split
        groups_by_split[split].add(source_group)
        normalized_rows.append(normalized)

    if len(group_splits) < MIN_SOURCE_GROUPS:
        raise ValueError(
            f'Candidate pool requires at least {MIN_SOURCE_GROUPS} '
            'distinct source groups.'
        )
    if any(
        len(groups_by_split[split]) < MIN_GROUPS_PER_SPLIT
        for split in SPLITS
    ):
        raise ValueError(
            'Candidate pool requires at least '
            f'{MIN_GROUPS_PER_SPLIT} source groups in each split.'
        )
    return normalized_rows


def _index_batch(path, pool_by_id, description):
    rows = _read_csv(path, set(BATCH_COLUMNS), description)
    indexed = {}
    annotator_ids = set()
    qualifications = set()
    for line_number, row in enumerate(rows, start=2):
        record_id = _required_value(
            row, 'record_id', line_number, description
        )
        if record_id in indexed:
            raise ValueError(
                f'{description} repeats record_id {record_id}.'
            )
        if record_id not in pool_by_id:
            raise ValueError(
                f'{description} contains a record outside the candidate pool.'
            )
        pool_row = pool_by_id[record_id]
        for field in (
            'text',
            'modality',
            'annotation_protocol_version',
            'annotator_id',
            'annotator_qualification',
            'labels_json',
            'spans_json',
            'rationale_code'
        ):
            _required_value(row, field, line_number, description)
        for field in (
            'text',
            'context',
            'modality',
            'annotation_protocol_version',
            'visual_evidence_ref'
        ):
            if (row.get(field) or '').strip() != pool_row[field]:
                raise ValueError(
                    f'{description} changed {field} for record {record_id}.'
                )
        validate_annotation_payload(
            row['labels_json'],
            row['spans_json'],
            row['text'],
            line_number
        )
        indexed[record_id] = row
        annotator_ids.add(row['annotator_id'].strip())
        qualifications.add(row['annotator_qualification'].strip())

    if set(indexed) != set(pool_by_id):
        raise ValueError(
            f'{description} must cover exactly the candidate pool IDs.'
        )
    if len(annotator_ids) != 1 or len(qualifications) != 1:
        raise ValueError(
            f'{description} must have one consistent annotator and '
            'qualification record.'
        )
    return indexed, next(iter(annotator_ids)), next(iter(qualifications))


def _read_two_batches(
    pool_rows,
    annotator_1_path,
    annotator_2_path
):
    pool_by_id = {row['record_id']: row for row in pool_rows}
    first, first_id, _ = _index_batch(
        annotator_1_path, pool_by_id, 'Annotator 1 batch'
    )
    second, second_id, _ = _index_batch(
        annotator_2_path, pool_by_id, 'Annotator 2 batch'
    )
    if first_id == second_id:
        raise ValueError('The two batches require distinct annotators.')
    return (
        first,
        second,
        first_id,
        second_id
    )


def create_blind_batches(
    pool_path,
    annotator_1_output,
    annotator_2_output,
    provenance_manifest_output,
    seed=20261120,
    confirm_approved_taxonomy=False,
    confirm_authorized_data=False
):
    if not confirm_approved_taxonomy:
        raise ValueError('Supervisor-approved criteria are required.')
    if not confirm_authorized_data:
        raise ValueError('Authorized and anonymized data are required.')
    pool_rows = read_candidate_pool(pool_path)
    output_paths = (
        annotator_1_output,
        annotator_2_output,
        provenance_manifest_output
    )
    _ensure_new_paths(output_paths, (pool_path,))

    for annotator_index, output_path in enumerate(
        (annotator_1_output, annotator_2_output)
    ):
        batch_rows = [{
            'record_id': row['record_id'],
            'text': row['text'],
            'context': row['context'],
            'modality': row['modality'],
            'annotation_protocol_version':
                row['annotation_protocol_version'],
            'visual_evidence_ref': row['visual_evidence_ref'],
            'annotator_id': '',
            'annotator_qualification': '',
            'labels_json': '',
            'spans_json': '',
            'rationale_code': ''
        } for row in pool_rows]
        random.Random(seed + annotator_index).shuffle(batch_rows)
        _write_rows(output_path, BATCH_COLUMNS, batch_rows)

    manifest_rows = [{
        field: row[field]
        for field in MANIFEST_COLUMNS
    } for row in pool_rows]
    _write_rows(
        provenance_manifest_output,
        MANIFEST_COLUMNS,
        manifest_rows
    )
    return {
        'records': len(pool_rows),
        'annotator_batch_1': str(annotator_1_output),
        'annotator_batch_2': str(annotator_2_output),
        'provenance_manifest': str(provenance_manifest_output),
        'notice': (
            'Give annotators only their own batch. Keep the provenance '
            'manifest private and do not show model predictions or the other '
            'annotator labels before submission.'
        )
    }


def create_adjudication_batch(
    pool_path,
    annotator_1_path,
    annotator_2_path,
    adjudication_output,
    confirm_approved_taxonomy=False,
    confirm_authorized_data=False
):
    if not confirm_approved_taxonomy:
        raise ValueError('Supervisor-approved criteria are required.')
    if not confirm_authorized_data:
        raise ValueError('Authorized and anonymized data are required.')
    pool_rows = read_candidate_pool(pool_path)
    output_paths = (adjudication_output,)
    _ensure_new_paths(
        output_paths,
        (pool_path, annotator_1_path, annotator_2_path)
    )
    (
        first,
        second,
        first_id,
        second_id
    ) = _read_two_batches(pool_rows, annotator_1_path, annotator_2_path)

    packet_rows = []
    for pool_row in pool_rows:
        record_id = pool_row['record_id']
        first_row = first[record_id]
        second_row = second[record_id]
        packet = {
            'record_id': record_id,
            'text': pool_row['text'],
            'context': pool_row['context'],
            'modality': pool_row['modality'],
            'annotation_protocol_version':
                pool_row['annotation_protocol_version'],
            'visual_evidence_ref': pool_row['visual_evidence_ref']
        }
        for index, batch in ((1, first_row), (2, second_row)):
            for field in ANNOTATOR_FIELDS:
                packet[f'annotator_{index}_{field}'] = (
                    _annotator_value(batch, field)
                )
        packet.update({
            'adjudicator_id': '',
            'adjudicator_qualification': '',
            'adjudicated_labels_json': '',
            'adjudicated_spans_json': '',
            'adjudication_note': '',
            'fact_check_status': 'pending',
            'knowledge_status': 'not_assessed',
            'fact_check_evidence_ref': '',
            'knowledge_evidence_ref': '',
            'visual_review_status': (
                'not_applicable'
                if pool_row['modality'] == 'text'
                else 'pending'
            )
        })
        packet_rows.append(packet)

    _write_rows(adjudication_output, ADJUDICATION_COLUMNS, packet_rows)
    return {
        'records': len(packet_rows),
        'adjudication_batch': str(adjudication_output),
        'annotators': [first_id, second_id],
        'notice': (
            'Give this packet only to the separate adjudicator. The source '
            'provenance manifest is not included.'
        )
    }


def _write_validated_output(output_path, rows):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            newline='',
            suffix='.csv',
            prefix='extremism-multilabel-',
            dir=Path(output_path).parent,
            delete=False
        ) as output:
            temporary_path = Path(output.name)
            writer = csv.DictWriter(
                output,
                fieldnames=ANNOTATION_OUTPUT_COLUMNS
            )
            writer.writeheader()
            writer.writerows(rows)
        validation = validate_multilabel_annotations(temporary_path)
        temporary_path.rename(output_path)
        return validation
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def merge_adjudicated_annotations(
    pool_path,
    annotator_1_path,
    annotator_2_path,
    adjudication_path,
    output_path,
    confirm_approved_taxonomy=False,
    confirm_authorized_data=False
):
    if not confirm_approved_taxonomy:
        raise ValueError('Supervisor-approved criteria are required.')
    if not confirm_authorized_data:
        raise ValueError('Authorized and anonymized data are required.')
    pool_rows = read_candidate_pool(pool_path)
    _ensure_new_paths(
        (output_path,),
        (pool_path, annotator_1_path, annotator_2_path, adjudication_path)
    )
    (
        first,
        second,
        first_id,
        second_id
    ) = _read_two_batches(pool_rows, annotator_1_path, annotator_2_path)
    adjudication_rows = _read_csv(
        adjudication_path,
        set(ADJUDICATION_COLUMNS),
        'Adjudication batch'
    )
    adjudication_by_id = {}
    adjudicator_ids = set()
    adjudicator_qualifications = set()
    output_rows = []
    expected_ids = {row['record_id'] for row in pool_rows}
    for line_number, row in enumerate(adjudication_rows, start=2):
        record_id = _required_value(
            row, 'record_id', line_number, 'Adjudication batch'
        )
        if record_id in adjudication_by_id:
            raise ValueError(
                f'Adjudication batch repeats record_id {record_id}.'
            )
        adjudication_by_id[record_id] = row
    if set(adjudication_by_id) != expected_ids:
        raise ValueError(
            'Adjudication batch must cover exactly the candidate pool IDs.'
        )

    for pool_row in pool_rows:
        record_id = pool_row['record_id']
        first_row = first[record_id]
        second_row = second[record_id]
        adjudication = adjudication_by_id[record_id]
        for field in (
            'text',
            'context',
            'modality',
            'annotation_protocol_version',
            'visual_evidence_ref'
        ):
            if (adjudication.get(field) or '').strip() != pool_row[field]:
                raise ValueError(
                    f'Adjudication changed {field} for record {record_id}.'
                )
        for index, batch in ((1, first_row), (2, second_row)):
            for field in ANNOTATOR_FIELDS:
                packet_field = f'annotator_{index}_{field}'
                if (
                    (adjudication.get(packet_field) or '').strip()
                    != _annotator_value(batch, field).strip()
                ):
                    raise ValueError(
                        f'Adjudication packet changed {packet_field} for '
                        f'record {record_id}.'
                    )

        for field in (
            'adjudicator_id',
            'adjudicator_qualification',
            'adjudicated_labels_json',
            'adjudicated_spans_json',
            'fact_check_status',
            'knowledge_status',
            'visual_review_status'
        ):
            _required_value(
                adjudication,
                field,
                f'for record {record_id}',
                'Adjudication batch'
            )
        validate_annotation_payload(
            adjudication['adjudicated_labels_json'],
            adjudication['adjudicated_spans_json'],
            pool_row['text'],
            line_number
        )
        adjudicator_ids.add(adjudication['adjudicator_id'].strip())
        adjudicator_qualifications.add(
            adjudication['adjudicator_qualification'].strip()
        )

        output_row = dict(pool_row)
        for index, batch in ((1, first_row), (2, second_row)):
            for field in ANNOTATOR_FIELDS:
                output_row[f'annotator_{index}_{field}'] = (
                    _annotator_value(batch, field).strip()
                )
        output_row.update({
            'adjudicator_id': adjudication['adjudicator_id'].strip(),
            'adjudicator_qualification':
                adjudication['adjudicator_qualification'].strip(),
            'adjudicated_labels_json':
                adjudication['adjudicated_labels_json'].strip(),
            'adjudicated_spans_json':
                adjudication['adjudicated_spans_json'].strip(),
            'adjudication_note':
                (adjudication.get('adjudication_note') or '').strip(),
            'fact_check_status':
                adjudication['fact_check_status'].strip(),
            'knowledge_status':
                adjudication['knowledge_status'].strip(),
            'fact_check_evidence_ref':
                (adjudication.get('fact_check_evidence_ref') or '').strip(),
            'knowledge_evidence_ref':
                (adjudication.get('knowledge_evidence_ref') or '').strip(),
            'visual_review_status':
                adjudication['visual_review_status'].strip()
        })
        output_rows.append(output_row)

    if len(adjudicator_ids) != 1 or len(adjudicator_qualifications) != 1:
        raise ValueError(
            'The adjudication batch must have one consistent adjudicator '
            'and qualification record.'
        )
    adjudicator_id = next(iter(adjudicator_ids))
    if adjudicator_id in {first_id, second_id}:
        raise ValueError('Adjudicator must be separate from both annotators.')

    validation = _write_validated_output(output_path, output_rows)
    return {
        'status': validation['status'],
        'records': validation['records'],
        'source_groups': validation['distinct_source_groups'],
        'source_groups_by_split': validation['source_groups_by_split'],
        'annotator_disagreements_by_label':
            validation['annotator_disagreements_by_label'],
        'output': str(output_path),
        'notice': validation['disclaimer']
    }


def _add_approval_flags(parser):
    parser.add_argument(
        '--confirm-approved-taxonomy',
        action='store_true'
    )
    parser.add_argument(
        '--confirm-authorized-data',
        action='store_true'
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Prepare blinded multi-label annotation batches, adjudication, '
            'and a structurally validated dataset.'
        )
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    create_parser = subparsers.add_parser('create-blind')
    create_parser.add_argument('candidate_pool', type=Path)
    create_parser.add_argument(
        '--annotator-1-output', type=Path, required=True
    )
    create_parser.add_argument(
        '--annotator-2-output', type=Path, required=True
    )
    create_parser.add_argument('--manifest-output', type=Path, required=True)
    create_parser.add_argument('--seed', type=int, default=20261120)

    adjudication_parser = subparsers.add_parser('prepare-adjudication')
    adjudication_parser.add_argument('candidate_pool', type=Path)
    adjudication_parser.add_argument('annotator_1_csv', type=Path)
    adjudication_parser.add_argument('annotator_2_csv', type=Path)
    adjudication_parser.add_argument('adjudication_output', type=Path)

    merge_parser = subparsers.add_parser('merge')
    merge_parser.add_argument('candidate_pool', type=Path)
    merge_parser.add_argument('annotator_1_csv', type=Path)
    merge_parser.add_argument('annotator_2_csv', type=Path)
    merge_parser.add_argument('adjudication_csv', type=Path)
    merge_parser.add_argument('output_csv', type=Path)

    for command_parser in (
        create_parser,
        adjudication_parser,
        merge_parser
    ):
        _add_approval_flags(command_parser)

    args = parser.parse_args()
    if args.command == 'create-blind':
        result = create_blind_batches(
            args.candidate_pool,
            args.annotator_1_output,
            args.annotator_2_output,
            args.manifest_output,
            seed=args.seed,
            confirm_approved_taxonomy=args.confirm_approved_taxonomy,
            confirm_authorized_data=args.confirm_authorized_data
        )
    elif args.command == 'prepare-adjudication':
        result = create_adjudication_batch(
            args.candidate_pool,
            args.annotator_1_csv,
            args.annotator_2_csv,
            args.adjudication_output,
            confirm_approved_taxonomy=args.confirm_approved_taxonomy,
            confirm_authorized_data=args.confirm_authorized_data
        )
    else:
        result = merge_adjudicated_annotations(
            args.candidate_pool,
            args.annotator_1_csv,
            args.annotator_2_csv,
            args.adjudication_csv,
            args.output_csv,
            confirm_approved_taxonomy=args.confirm_approved_taxonomy,
            confirm_authorized_data=args.confirm_authorized_data
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
