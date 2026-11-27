import argparse
import csv
import json
import random
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from extremism_pilot import normalized_text_hash
from scripts.validate_target_annotations import (
    ALLOWED_LABELS,
    validate_target_annotations
)


POOL_COLUMNS = (
    'record_id',
    'source_group',
    'text',
    'context',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version'
)
BATCH_COLUMNS = (
    'record_id',
    'text',
    'context',
    'annotation_protocol_version',
    'annotator_id',
    'annotator_qualification',
    'label',
    'rationale_code'
)
ADJUDICATION_COLUMNS = (
    'record_id',
    'adjudicator_id',
    'adjudicator_qualification',
    'adjudicated_label',
    'adjudication_note'
)
ANNOTATION_COLUMNS = (
    'record_id',
    'source_group',
    'text',
    'context',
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
    'adjudicated_label',
    'adjudication_note'
)


def _read_csv(path, required_columns, description):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        if not required_columns.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'{description} is missing required columns.')
        return list(reader)


def _required_value(row, field, line_number, description):
    value = (row.get(field) or '').strip()
    if not value:
        raise ValueError(
            f'{description} row {line_number} is missing {field}.'
        )
    return value


def read_candidate_pool(path):
    rows = _read_csv(
        path,
        set(POOL_COLUMNS),
        'Candidate pool'
    )
    if not rows:
        raise ValueError('Candidate pool is empty.')
    record_ids = set()
    text_hashes = set()
    source_groups = set()
    normalized_rows = []
    for line_number, row in enumerate(rows, start=2):
        normalized = {
            field: (row.get(field) or '').strip()
            for field in POOL_COLUMNS
        }
        for field in (
            'record_id',
            'source_group',
            'text',
            'source_provenance',
            'reuse_basis',
            'annotation_protocol_version'
        ):
            if not normalized[field]:
                raise ValueError(
                    f'Candidate pool row {line_number} is missing {field}.'
                )
        if normalized['record_id'] in record_ids:
            raise ValueError(
                f'Candidate pool row {line_number} repeats record_id.'
            )
        record_ids.add(normalized['record_id'])
        text_hash = normalized_text_hash(normalized['text'])
        if text_hash in text_hashes:
            raise ValueError(
                f'Candidate pool row {line_number} repeats normalized text.'
            )
        text_hashes.add(text_hash)
        source_groups.add(normalized['source_group'].casefold())
        normalized_rows.append(normalized)
    if len(source_groups) < 2:
        raise ValueError('Candidate pool must include at least two sources.')
    return normalized_rows


def _ensure_new_paths(paths):
    normalized_paths = [Path(path).resolve() for path in paths]
    if len(set(normalized_paths)) != len(normalized_paths):
        raise ValueError('Output paths must be different.')
    for path in normalized_paths:
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite {path}.')
        path.parent.mkdir(parents=True, exist_ok=True)


def _write_rows(path, columns, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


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
    rows = read_candidate_pool(pool_path)
    output_paths = (
        annotator_1_output,
        annotator_2_output,
        provenance_manifest_output
    )
    if Path(pool_path).resolve() in {
        Path(path).resolve() for path in output_paths
    }:
        raise ValueError('Output paths must not overwrite the candidate pool.')
    _ensure_new_paths(output_paths)

    for annotator_index, output_path in enumerate(
        (annotator_1_output, annotator_2_output)
    ):
        batch_rows = [{
            'record_id': row['record_id'],
            'text': row['text'],
            'context': row['context'],
            'annotation_protocol_version':
                row['annotation_protocol_version'],
            'annotator_id': '',
            'annotator_qualification': '',
            'label': '',
            'rationale_code': ''
        } for row in rows]
        random.Random(seed + annotator_index).shuffle(batch_rows)
        _write_rows(output_path, BATCH_COLUMNS, batch_rows)

    manifest_rows = [{
        'record_id': row['record_id'],
        'source_group': row['source_group'],
        'source_provenance': row['source_provenance'],
        'reuse_basis': row['reuse_basis'],
        'annotation_protocol_version':
            row['annotation_protocol_version']
    } for row in rows]
    _write_rows(
        provenance_manifest_output,
        (
            'record_id',
            'source_group',
            'source_provenance',
            'reuse_basis',
            'annotation_protocol_version'
        ),
        manifest_rows
    )
    return {
        'records': len(rows),
        'annotator_batch_1': str(annotator_1_output),
        'annotator_batch_2': str(annotator_2_output),
        'provenance_manifest': str(provenance_manifest_output),
        'notice': (
            'Give annotators only their own batch. Keep the provenance '
            'manifest private and do not show model predictions or the other '
            'annotator labels before adjudication.'
        )
    }


def merge_blind_annotations(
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
    output_path = Path(output_path)
    _ensure_new_paths((output_path,))
    pool_rows = read_candidate_pool(pool_path)
    pool_by_id = {row['record_id']: row for row in pool_rows}
    annotator_1_rows = _read_csv(
        annotator_1_path,
        set(BATCH_COLUMNS),
        'Annotator 1 batch'
    )
    annotator_2_rows = _read_csv(
        annotator_2_path,
        set(BATCH_COLUMNS),
        'Annotator 2 batch'
    )
    adjudication_rows = _read_csv(
        adjudication_path,
        set(ADJUDICATION_COLUMNS),
        'Adjudication file'
    )

    def index_rows(rows, description):
        indexed = {}
        for line_number, row in enumerate(rows, start=2):
            record_id = _required_value(
                row, 'record_id', line_number, description
            )
            if record_id in indexed:
                raise ValueError(
                    f'{description} repeats record_id {record_id}.'
                )
            indexed[record_id] = row
        return indexed

    first_by_id = index_rows(annotator_1_rows, 'Annotator 1 batch')
    second_by_id = index_rows(annotator_2_rows, 'Annotator 2 batch')
    adjudication_by_id = index_rows(
        adjudication_rows,
        'Adjudication file'
    )
    expected_ids = set(pool_by_id)
    if any(set(indexed) != expected_ids for indexed in (
        first_by_id,
        second_by_id,
        adjudication_by_id
    )):
        raise ValueError(
            'Both annotator batches and adjudication must cover exactly the '
            'candidate pool record IDs.'
        )

    annotation_rows = []
    annotator_ids = [set(), set()]
    annotator_qualifications = [set(), set()]
    adjudicator_ids = set()
    adjudicator_qualifications = set()
    for record_id, pool_row in pool_by_id.items():
        first = first_by_id[record_id]
        second = second_by_id[record_id]
        adjudication = adjudication_by_id[record_id]
        for batch, batch_name in (
            (first, 'Annotator 1 batch'),
            (second, 'Annotator 2 batch')
        ):
            for field in (
                'text',
                'annotation_protocol_version',
                'annotator_id',
                'annotator_qualification',
                'label',
                'rationale_code'
            ):
                _required_value(
                    batch, field, f'for record {record_id}', batch_name
                )
            if batch['label'].strip() not in ALLOWED_LABELS:
                raise ValueError(f'{batch_name} has an invalid label.')
            if (
                batch['text'].strip() != pool_row['text']
                or batch['context'].strip() != pool_row['context']
                or batch['annotation_protocol_version'].strip()
                != pool_row['annotation_protocol_version']
            ):
                raise ValueError(
                    f'Annotation content changed for record {record_id}.'
                )
        first_annotator_id = first['annotator_id'].strip()
        second_annotator_id = second['annotator_id'].strip()
        annotator_ids[0].add(first_annotator_id)
        annotator_ids[1].add(second_annotator_id)
        annotator_qualifications[0].add(
            first['annotator_qualification'].strip()
        )
        annotator_qualifications[1].add(
            second['annotator_qualification'].strip()
        )

        adjudicator_id = _required_value(
            adjudication,
            'adjudicator_id',
            f'for record {record_id}',
            'Adjudication file'
        )
        adjudicator_qualification = _required_value(
            adjudication,
            'adjudicator_qualification',
            f'for record {record_id}',
            'Adjudication file'
        )
        final_label = _required_value(
            adjudication,
            'adjudicated_label',
            f'for record {record_id}',
            'Adjudication file'
        )
        if final_label not in ALLOWED_LABELS:
            raise ValueError('Adjudication file has an invalid label.')
        adjudicator_ids.add(adjudicator_id)
        adjudicator_qualifications.add(adjudicator_qualification)
        annotation_rows.append({
            'record_id': record_id,
            'source_group': pool_row['source_group'],
            'text': pool_row['text'],
            'context': pool_row['context'],
            'source_provenance': pool_row['source_provenance'],
            'reuse_basis': pool_row['reuse_basis'],
            'annotation_protocol_version':
                pool_row['annotation_protocol_version'],
            'annotator_1_id': first_annotator_id,
            'annotator_1_qualification': (
                first['annotator_qualification'].strip()
            ),
            'annotator_1_label': first['label'].strip(),
            'annotator_1_rationale_code':
                first['rationale_code'].strip(),
            'annotator_2_id': second_annotator_id,
            'annotator_2_qualification':
                second['annotator_qualification'].strip(),
            'annotator_2_label': second['label'].strip(),
            'annotator_2_rationale_code':
                second['rationale_code'].strip(),
            'adjudicator_id': adjudicator_id,
            'adjudicator_qualification': adjudicator_qualification,
            'adjudicated_label': final_label,
            'adjudication_note': (
                adjudication.get('adjudication_note') or ''
            ).strip()
        })

    if len(annotator_ids[0]) != 1 or len(annotator_ids[1]) != 1:
        raise ValueError(
            'Each blind batch must be completed by one consistent annotator.'
        )
    if any(len(qualifications) != 1 for qualifications in
           annotator_qualifications):
        raise ValueError(
            'Each annotator must use one consistent qualification record.'
        )
    if len(adjudicator_qualifications) != 1:
        raise ValueError(
            'The adjudicator must use one consistent qualification record.'
        )
    first_annotator_id = next(iter(annotator_ids[0]))
    second_annotator_id = next(iter(annotator_ids[1]))
    if first_annotator_id == second_annotator_id:
        raise ValueError('The two batches require distinct annotators.')
    if adjudicator_ids != {next(iter(adjudicator_ids))}:
        raise ValueError('Adjudicator identity must be consistent.')
    adjudicator_id = next(iter(adjudicator_ids))
    if adjudicator_id in {first_annotator_id, second_annotator_id}:
        raise ValueError('Adjudicator must be separate from both annotators.')

    _write_rows(output_path, ANNOTATION_COLUMNS, annotation_rows)
    validation = validate_target_annotations(output_path)
    return {
        'status': validation['status'],
        'records': validation['records'],
        'source_groups': validation['distinct_source_groups'],
        'adjudicated_label_counts':
            validation['adjudicated_label_counts'],
        'inter_annotator_agreement':
            validation['inter_annotator_agreement'],
        'annotator_disagreements': sum(
            row['annotator_1_label'] != row['annotator_2_label']
            for row in annotation_rows
        ),
        'output': str(output_path),
        'notice': validation['disclaimer']
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Create blinded annotation batches or merge independent human '
            'labels and adjudication.'
        )
    )
    subparsers = parser.add_subparsers(dest='command', required=True)
    create_parser = subparsers.add_parser('create')
    create_parser.add_argument('candidate_pool', type=Path)
    create_parser.add_argument('--annotator-1-output', type=Path, required=True)
    create_parser.add_argument('--annotator-2-output', type=Path, required=True)
    create_parser.add_argument('--manifest-output', type=Path, required=True)
    create_parser.add_argument('--seed', type=int, default=20261120)

    merge_parser = subparsers.add_parser('merge')
    merge_parser.add_argument('candidate_pool', type=Path)
    merge_parser.add_argument('annotator_1_csv', type=Path)
    merge_parser.add_argument('annotator_2_csv', type=Path)
    merge_parser.add_argument('adjudication_csv', type=Path)
    merge_parser.add_argument('output_csv', type=Path)

    for command_parser in (create_parser, merge_parser):
        command_parser.add_argument(
            '--confirm-approved-taxonomy',
            action='store_true'
        )
        command_parser.add_argument(
            '--confirm-authorized-data',
            action='store_true'
        )
    args = parser.parse_args()
    if args.command == 'create':
        result = create_blind_batches(
            args.candidate_pool,
            args.annotator_1_output,
            args.annotator_2_output,
            args.manifest_output,
            seed=args.seed,
            confirm_approved_taxonomy=args.confirm_approved_taxonomy,
            confirm_authorized_data=args.confirm_authorized_data
        )
    else:
        result = merge_blind_annotations(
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
