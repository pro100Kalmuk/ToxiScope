import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from extremism_miws import DEFAULT_MODEL_DIR
from extremism_target import MIWS_SUBTYPE_LABELS


MIN_EXAMPLES_PER_SUBTYPE = 2
MODEL_FILENAME = 'model.joblib'
METADATA_FILENAME = 'metadata.json'


def _column_name(fieldnames, candidates):
    normalized = {
        str(field).strip().casefold(): field
        for field in (fieldnames or [])
    }
    for candidate in candidates:
        if candidate.casefold() in normalized:
            return normalized[candidate.casefold()]
    return None


def read_miws_rows(csv_path):
    path = Path(csv_path)
    with path.open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        text_column = _column_name(
            reader.fieldnames, ('tweets', 'text')
        )
        label_column = _column_name(
            reader.fieldnames, ('labels', 'label')
        )
        if text_column is None or label_column is None:
            raise ValueError(
                'MIWS CSV must contain a tweets/Text and Labels/Label column.'
            )

        by_text = defaultdict(set)
        for line_number, row in enumerate(reader, start=2):
            text = (row.get(text_column) or '').strip()
            label = (row.get(label_column) or '').strip().casefold()
            if not text:
                continue
            if label not in {item.casefold() for item in MIWS_SUBTYPE_LABELS}:
                raise ValueError(
                    f'MIWS CSV row {line_number} has an unsupported subtype.'
                )
            by_text[text.casefold()].add(label)

    rows = []
    conflicting_duplicates = 0
    for text_key, labels in by_text.items():
        if len(labels) != 1:
            conflicting_duplicates += 1
            continue
        rows.append((text_key, next(iter(labels))))

    counts = Counter(label for _, label in rows)
    insufficient = {
        label: counts.get(label, 0)
        for label in MIWS_SUBTYPE_LABELS
        if counts.get(label, 0) < MIN_EXAMPLES_PER_SUBTYPE
    }
    if insufficient:
        raise ValueError(
            'MIWS CSV needs at least two unique examples for every subtype: '
            + ', '.join(
                f'{label}={count}'
                for label, count in sorted(insufficient.items())
            )
        )
    return rows, {
        'records': len(rows),
        'label_counts': dict(sorted(counts.items())),
        'conflicting_duplicate_texts_excluded': conflicting_duplicates,
        'unique_texts': len(rows)
    }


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
            random_state=20261123
        ))
    ])


def train_miws_subtype_model(
    csv_path,
    output_dir=DEFAULT_MODEL_DIR,
    *,
    source_reference,
    reuse_basis,
    confirm_authorized_data=False,
    confirm_miws_subtype_mapping=False
):
    if not confirm_authorized_data:
        raise ValueError(
            'Confirm permission to use and retain the MIWS text data.'
        )
    if not confirm_miws_subtype_mapping:
        raise ValueError(
            'Confirm MIWS labels are subtype suggestions, not target labels.'
        )
    if not isinstance(source_reference, str) or not source_reference.strip():
        raise ValueError('A source reference is required for provenance.')
    if not isinstance(reuse_basis, str) or not reuse_basis.strip():
        raise ValueError('A reuse basis is required for provenance.')

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            'Output directory is not empty; use a new directory.'
        )

    rows, counts = read_miws_rows(csv_path)
    model = _make_pipeline()
    model.fit(
        [text for text, _ in rows],
        [label for _, label in rows]
    )
    if set(model.classes_) != set(MIWS_SUBTYPE_LABELS):
        raise ValueError('Trained MIWS model has an incomplete class set.')

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILENAME
    metadata_path = output_dir / METADATA_FILENAME
    temporary_model_path = output_dir / f'{MODEL_FILENAME}.tmp'
    joblib.dump(model, temporary_model_path, compress=3)
    temporary_model_path.replace(model_path)
    metadata = {
        'status': 'experimental_miws_subtype_classifier',
        'model_name': 'ToxiScope MIWS Subtype Baseline',
        'model_type': 'word_char_tfidf_logistic_regression',
        'scope': 'subtype_among_extremist_related_candidates_only',
        'subtype_labels': list(MIWS_SUBTYPE_LABELS),
        'class_semantics': (
            'MIWS weak labels for propaganda, radicalization, and recruitment; '
            'not a neutral-vs-extremist classifier.'
        ),
        'training_data': {
            'sha256': hashlib.sha256(
                Path(csv_path).read_bytes()
            ).hexdigest(),
            **counts,
            'source_reference': source_reference.strip(),
            'reuse_basis_operator_assertion': reuse_basis.strip(),
            'authorization_independently_verified': False,
            'evaluation': 'not_performed',
            'limitations': [
                'MIWS labels are weakly assigned, not expert-adjudicated.',
                'No not_target examples; do not use this model alone to detect the parent class.',
                'No independent or source-held-out evaluation was performed.',
                'Scores are not calibrated probabilities.'
            ]
        },
        'trained_at': datetime.now(timezone.utc).isoformat(),
        'runtime': {
            'model_file': model_path.name,
            'model_sha256': hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        },
        'disclaimer': (
            'Экспериментальная подсказка о возможном подтипе MIWS только '
            'для уже отобранного кандидата; обязательна ручная проверка.'
        )
    }
    temporary_metadata_path = output_dir / f'{METADATA_FILENAME}.tmp'
    temporary_metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8'
    )
    temporary_metadata_path.replace(metadata_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Train an explicitly experimental MIWS subtype baseline. '
            'This is not a binary extremist-content detector.'
        )
    )
    parser.add_argument('csv_path', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument('--source-reference', required=True)
    parser.add_argument('--reuse-basis', required=True)
    parser.add_argument(
        '--confirm-authorized-data',
        action='store_true',
        help='Confirm the actual text reuse rights were reviewed.'
    )
    parser.add_argument(
        '--confirm-miws-subtype-mapping',
        action='store_true',
        help='Confirm MIWS labels are only weak subtype suggestions.'
    )
    args = parser.parse_args()
    metadata = train_miws_subtype_model(
        args.csv_path,
        args.output_dir,
        source_reference=args.source_reference,
        reuse_basis=args.reuse_basis,
        confirm_authorized_data=args.confirm_authorized_data,
        confirm_miws_subtype_mapping=args.confirm_miws_subtype_mapping
    )
    print(json.dumps({
        'status': metadata['status'],
        'scope': metadata['scope'],
        'training_data': metadata['training_data'],
        'disclaimer': metadata['disclaimer']
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
