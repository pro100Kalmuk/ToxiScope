import json
import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from train_modernbert import DATASET_PATH, LABEL_COLUMNS, load_training_data


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / 'data'
OUTPUT_PATH = OUTPUT_DIR / 'toxic_dataset_expanded.csv'
MANIFEST_PATH = OUTPUT_DIR / 'toxic_dataset_expanded_manifest.json'
PUBLIC_DATASET = 'Xeonil/ru-merged-toxic-comments'
PUBLIC_REVISION = 'b8374270a20f224536177a72578a9bcbdf816dbb'
PUBLIC_LICENSE = 'MIT'

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def normalize_text(text):
    normalized = unicodedata.normalize('NFKC', str(text)).casefold()
    return re.sub(r'\s+', ' ', normalized).strip()


def build_expanded_frame(local_frame, public_frame):
    local = local_frame[['text', *LABEL_COLUMNS]].copy()
    local['text'] = local['text'].astype(str).str.strip()
    local['_normalized'] = local['text'].map(normalize_text)
    local = local[local['_normalized'] != '']
    local_groups = local.groupby('_normalized', sort=False)
    local_conflicts = {
        key: [
            label for label in LABEL_COLUMNS
            if group[label].nunique() > 1
        ]
        for key, group in local_groups
    }
    main_label_conflicts = {
        key for key, labels in local_conflicts.items()
        if LABEL_COLUMNS[0] in labels
    }
    local_rows = []
    for key, group in local_groups:
        if key in main_label_conflicts:
            continue
        row = {'text': group['text'].iloc[0], '_normalized': key}
        for label in LABEL_COLUMNS:
            values = group[label].unique()
            row[label] = int(values[0]) if len(values) == 1 else -1
        local_rows.append(row)
    local_unique = pd.DataFrame(local_rows)
    local_keys = set(local_unique['_normalized'])

    public = public_frame[['text', 'target']].copy()
    public['text'] = public['text'].fillna('').astype(str).str.strip()
    public['target'] = pd.to_numeric(public['target'], errors='raise')
    if not public['target'].isin([0, 1]).all():
        raise ValueError('Публичный датасет должен иметь бинарные метки 0/1')
    public['_normalized'] = public['text'].map(normalize_text)
    public = public[public['_normalized'] != '']

    duplicate_labels = public.groupby('_normalized')['target'].nunique()
    conflicting_keys = set(duplicate_labels[duplicate_labels > 1].index)
    overlapping_local = int(public['_normalized'].isin(local_keys).sum())
    public = public[
        ~public['_normalized'].isin(local_keys | conflicting_keys)
    ].drop_duplicates('_normalized', keep='first')

    public_rows = pd.DataFrame({
        'text': public['text'],
        **{
            label: (
                public['target'].astype('int8')
                if label == LABEL_COLUMNS[0]
                else -1
            )
            for label in LABEL_COLUMNS
        },
        'source': PUBLIC_DATASET
    })
    local_rows = local_unique[['text', *LABEL_COLUMNS]].copy()
    local_rows['source'] = DATASET_PATH.name
    expanded = pd.concat([local_rows, public_rows], ignore_index=True)
    expanded['text'] = expanded['text'].astype(str)

    return expanded, {
        'local_rows_before_deduplication': int(len(local)),
        'local_rows_after_deduplication': int(len(local_rows)),
        'local_conflicting_subtype_labels': int(sum(
            label != LABEL_COLUMNS[0]
            for labels in local_conflicts.values()
            for label in labels
        )),
        'local_rows_removed_for_conflicting_toxicity': int(
            sum(len(local_groups.get_group(key)) for key in main_label_conflicts)
        ),
        'public_rows_before_filtering': int(len(public_frame)),
        'public_rows_after_filtering': int(len(public_rows)),
        'public_rows_overlapping_local': overlapping_local,
        'public_conflicting_duplicate_texts': int(len(conflicting_keys)),
        'total_rows': int(len(expanded)),
        'toxicity_positive_rows': int(expanded[LABEL_COLUMNS[0]].eq(1).sum()),
        'toxicity_negative_rows': int(expanded[LABEL_COLUMNS[0]].eq(0).sum()),
        'rows_with_only_binary_labels': int(
            expanded[LABEL_COLUMNS[1:]].eq(-1).all(axis=1).sum()
        )
    }


def main():
    local = load_training_data(DATASET_PATH)
    public = load_dataset(
        PUBLIC_DATASET,
        split='train',
        revision=PUBLIC_REVISION
    ).to_pandas()
    expanded, counts = build_expanded_frame(local, public)

    OUTPUT_DIR.mkdir(exist_ok=True)
    temporary_path = OUTPUT_PATH.with_suffix('.csv.tmp')
    expanded.to_csv(temporary_path, index=False, encoding='utf-8')
    temporary_path.replace(OUTPUT_PATH)

    manifest = {
        'dataset': str(OUTPUT_PATH.relative_to(SCRIPT_DIR)),
        'label_columns': LABEL_COLUMNS,
        'unknown_label_value': -1,
        'sources': [
            {
                'name': DATASET_PATH.name,
                'description': 'Project dataset with seven multilabel annotations'
            },
            {
                'name': PUBLIC_DATASET,
                'revision': PUBLIC_REVISION,
                'license_declared_by_dataset_card': PUBLIC_LICENSE,
                'url': f'https://huggingface.co/datasets/{PUBLIC_DATASET}'
            }
        ],
        'counts': counts,
        'notes': [
            'External binary toxicity labels are mapped only to the first label.',
            'Other categories are unknown (-1), not negative examples.',
            'Normalized exact duplicates are removed; local fine-grained labels take precedence.',
            'Conflicting local subtype labels are set to unknown; groups conflicting on toxicity are excluded.',
            'Conflicting duplicate labels in the external dataset are excluded.'
        ]
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    logging.info('Saved expanded dataset to %s', OUTPUT_PATH)
    logging.info('Dataset counts: %s', json.dumps(counts, ensure_ascii=False))


if __name__ == '__main__':
    main()
