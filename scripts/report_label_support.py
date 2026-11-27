import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT_DIR / 'data' / 'toxic_dataset_expanded.csv'
DEFAULT_MANIFEST = ROOT_DIR / 'data' / 'toxic_dataset_expanded_manifest.json'
LABEL_STATES = {
    '0': 'negative',
    '1': 'positive'
}


def _support_counts(counter):
    positive = counter['positive']
    negative = counter['negative']
    unknown = counter['unknown']
    known = positive + negative
    return {
        'positive': positive,
        'negative': negative,
        'unknown': unknown,
        'known': known,
        'positive_rate_among_known': (
            round(positive / known, 6) if known else None
        )
    }


def _display_path(path):
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return path.name


def build_label_support_report(dataset_path, manifest_path):
    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    label_columns = manifest.get('label_columns')
    unknown_value = str(manifest.get('unknown_label_value'))
    if (
        not isinstance(label_columns, list)
        or not label_columns
        or any(not isinstance(label, str) or not label for label in label_columns)
        or len(set(label_columns)) != len(label_columns)
        or unknown_value in LABEL_STATES
    ):
        raise ValueError('Dataset manifest has invalid label definitions.')

    label_counts = {label: Counter() for label in label_columns}
    source_counts = {
        label: defaultdict(Counter) for label in label_columns
    }
    record_count = 0
    with dataset_path.open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        missing_columns = set(label_columns) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                'Dataset is missing label columns: '
                + ', '.join(sorted(missing_columns))
            )
        for line_number, row in enumerate(reader, start=2):
            record_count += 1
            source_name = (row.get('source') or '').strip() or 'unknown'
            for label in label_columns:
                raw_value = (row.get(label) or '').strip()
                if raw_value == unknown_value:
                    state = 'unknown'
                elif raw_value in LABEL_STATES:
                    state = LABEL_STATES[raw_value]
                else:
                    raise ValueError(
                        f'Dataset row {line_number} has invalid value '
                        f'for label {label!r}.'
                    )
                label_counts[label][state] += 1
                source_counts[label][source_name][state] += 1

    if not record_count:
        raise ValueError('Dataset contains no records.')

    return {
        'dataset': _display_path(dataset_path),
        'manifest': _display_path(manifest_path),
        'records': record_count,
        'unknown_label_value': unknown_value,
        'scope': (
            'Support counts only; unknown labels are not treated as negative. '
            'This report does not measure classifier quality or verify '
            'annotation expertise, source rights, or adjudication.'
        ),
        'labels': {
            label: {
                **_support_counts(label_counts[label]),
                'by_source': {
                    source_name: _support_counts(counts)
                    for source_name, counts in sorted(
                        source_counts[label].items()
                    )
                }
            }
            for label in label_columns
        }
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            'Count positive, negative, and unknown labels by class and source.'
        )
    )
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)

    report = build_label_support_report(args.dataset, args.manifest)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n', encoding='utf-8')
        print(f'Отчёт сохранён: {args.output}')
    else:
        print(rendered)


if __name__ == '__main__':
    main()
