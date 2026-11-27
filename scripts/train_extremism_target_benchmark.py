import argparse
import csv
import hashlib
import io
import json
import logging
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from extremism_pilot import normalized_text_hash
from extremism_target import DEFAULT_BENCHMARK_DIR
from scripts.train_target_extremism_model import make_candidate


DATASET_ID = 'redmadrobot-rnd/nsfw_benchmark'
DATASET_REVISION = 'b2295b98dc4c09e8609ebc591f3ff8cfbbc5b76a'
DATASET_URL = (
    'https://huggingface.co/datasets/redmadrobot-rnd/nsfw_benchmark/'
    f'resolve/{DATASET_REVISION}/test.csv'
)
DATASET_SHA256 = (
    '66c040a5e9b6f8dae18f3123b061bd787edf5a8c4694463f6cf62cb3a83b6e94'
)
TARGET_LABELS = ('extremism_candidate', 'not_target')
RANDOM_STATE = 20261122
MAX_DATASET_BYTES = 10 * 1024 * 1024
CANDIDATE = 'word_svm_c1'
VALID_CATEGORIES = {
    'animal_cruelty', 'drug_abuse', 'erotic', 'extremism',
    'politics', 'self_harm', 'violence'
}
THRESHOLD_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)


def benchmark_target_label(category, raw_label):
    normalized_category = category.strip().casefold()
    normalized_label = raw_label.strip()
    if normalized_category not in VALID_CATEGORIES:
        raise ValueError(f'Unknown benchmark category: {category}')
    if normalized_label not in {'0', '1'}:
        raise ValueError(f'Unknown benchmark safety label: {raw_label}')
    if normalized_category == 'extremism' and normalized_label == '1':
        return 'extremism_candidate'
    return 'not_target'


def download_dataset():
    request = urllib.request.Request(
        DATASET_URL,
        headers={'User-Agent': 'ToxiScope-extremism-benchmark/1.0'}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read(MAX_DATASET_BYTES + 1)
    if len(content) > MAX_DATASET_BYTES:
        raise ValueError('Benchmark dataset exceeds the download size limit.')
    if hashlib.sha256(content).hexdigest() != DATASET_SHA256:
        raise ValueError(
            f'Benchmark checksum mismatch for revision {DATASET_REVISION}.'
        )
    return content


def prepare_target_examples(content):
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
    required = {'text', 'label', 'category', 'language'}
    if not required.issubset(set(reader.fieldnames or [])):
        raise ValueError('Benchmark dataset is missing required columns.')

    by_hash = defaultdict(list)
    for line_number, row in enumerate(reader, start=2):
        if row['language'].strip().casefold() != 'ru':
            continue
        text = (row.get('text') or '').strip()
        category = (row.get('category') or '').strip().casefold()
        raw_label = (row.get('label') or '').strip()
        if not text:
            raise ValueError(
                f'Benchmark row {line_number} has invalid text or labels.'
            )
        try:
            target_label = benchmark_target_label(category, raw_label)
        except ValueError as error:
            raise ValueError(
                f'Benchmark row {line_number} has invalid text or labels.'
            ) from error
        by_hash[normalized_text_hash(text)].append((text, target_label))

    rows = []
    conflicting_texts = 0
    for duplicate_rows in by_hash.values():
        labels = {label for _, label in duplicate_rows}
        if len(labels) != 1:
            conflicting_texts += 1
            continue
        rows.append(duplicate_rows[0])

    labels = [label for _, label in rows]
    counts = Counter(labels)
    if (
        len(rows) < 1000
        or counts.get('extremism_candidate', 0) < 100
        or counts.get('not_target', 0) < 100
    ):
        raise ValueError(
            'Russian benchmark subset is too small for this candidate model.'
        )
    return rows, {
        'records': len(rows),
        'unique_normalized_texts': len(rows),
        'conflicting_text_hashes_excluded': conflicting_texts,
        'label_counts': dict(sorted(counts.items()))
    }


def _fold_metrics(expected, predicted):
    return {
        'accuracy': float(accuracy_score(expected, predicted)),
        'macro_f1': float(f1_score(
            expected,
            predicted,
            labels=list(TARGET_LABELS),
            average='macro',
            zero_division=0
        )),
        'extremism_precision': float(precision_score(
            expected,
            predicted,
            pos_label='extremism_candidate',
            zero_division=0
        )),
        'extremism_recall': float(recall_score(
            expected,
            predicted,
            pos_label='extremism_candidate',
            zero_division=0
        ))
    }


def cross_validate_benchmark_model(rows):
    texts = [text for text, _ in rows]
    labels = [label for _, label in rows]
    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    results_by_threshold = {
        threshold: [] for threshold in THRESHOLD_GRID
    }
    for train_indices, test_indices in splitter.split(texts, labels):
        candidate = make_candidate(CANDIDATE)
        candidate.fit(
            [texts[index] for index in train_indices],
            [labels[index] for index in train_indices]
        )
        classes = list(candidate.classes_)
        positive_index = classes.index('extremism_candidate')
        probabilities = candidate.predict_proba([
            texts[index] for index in test_indices
        ])
        positive_scores = [
            float(probability[positive_index])
            for probability in probabilities
        ]
        expected = [labels[index] for index in test_indices]
        for threshold in THRESHOLD_GRID:
            predicted = [
                'extremism_candidate'
                if score >= threshold else 'not_target'
                for score in positive_scores
            ]
            results_by_threshold[threshold].append(
                _fold_metrics(expected, predicted)
            )

    metrics_by_threshold = {}
    for threshold, fold_results in results_by_threshold.items():
        metrics = {}
        for metric_name in fold_results[0]:
            values = [fold[metric_name] for fold in fold_results]
            mean = sum(values) / len(values)
            metrics[f'{metric_name}_mean'] = round(mean, 6)
            metrics[f'{metric_name}_std'] = round((
                sum((value - mean) ** 2 for value in values)
                / len(values)
            ) ** 0.5, 6)
        metrics_by_threshold[f'{threshold:.2f}'] = {
            **metrics,
            'folds': len(fold_results)
        }
    selected_threshold = max(
        THRESHOLD_GRID,
        key=lambda threshold: (
            metrics_by_threshold[f'{threshold:.2f}']['macro_f1_mean'],
            metrics_by_threshold[f'{threshold:.2f}'][
                'extremism_recall_mean'
            ],
            -threshold
        )
    )
    return (
        CANDIDATE,
        selected_threshold,
        {
            CANDIDATE: metrics_by_threshold[
                f'{selected_threshold:.2f}'
            ]
        },
        metrics_by_threshold
    )


def train_benchmark_classifier(
    output_dir=DEFAULT_BENCHMARK_DIR,
    confirm_benchmark_label_mapping=False,
    overwrite=False
):
    if not confirm_benchmark_label_mapping:
        raise ValueError(
            'Confirm that benchmark extremism+unsafe is only a proxy '
            'target for human-review triage.'
        )
    output_dir = Path(output_dir)
    if output_dir.exists():
        existing_paths = list(output_dir.iterdir())
        artifact_names = {'model.joblib', 'metadata.json'}
        unexpected = [
            path.name for path in existing_paths
            if not path.is_file() or path.name not in artifact_names
        ]
        if unexpected:
            raise FileExistsError(
                'Refusing to overwrite unexpected artifact contents: '
                + ', '.join(sorted(unexpected))
            )
        if existing_paths and not overwrite:
            raise FileExistsError(
                f'Refusing to overwrite non-empty artifact directory: '
                f'{output_dir}. Pass --overwrite to replace its model files.'
            )

    content = download_dataset()
    rows, counts = prepare_target_examples(content)
    (
        selected_candidate,
        decision_threshold,
        candidate_metrics,
        threshold_metrics
    ) = cross_validate_benchmark_model(rows)
    model = make_candidate(selected_candidate)
    model.fit(
        [text for text, _ in rows],
        [label for _, label in rows]
    )
    if set(model.classes_) != set(TARGET_LABELS):
        raise ValueError('Trained benchmark model has an incomplete class set.')

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.joblib'
    metadata_path = output_dir / 'metadata.json'
    temporary_model_path = output_dir / 'model.joblib.tmp'
    joblib.dump(model, temporary_model_path, compress=3)
    temporary_model_path.replace(model_path)
    metadata = {
        'status': 'experimental_target_classifier',
        'model_name': 'ToxiScope Russian Extremism Benchmark Candidate',
        'model_type': selected_candidate,
        'target_labels': list(TARGET_LABELS),
        'scope': 'benchmark_extremism_category_unsafe_vs_other',
        'evaluation_kind': 'within_source_benchmark_cross_validation',
        'training_dataset': {
            'id': DATASET_ID,
            'revision': DATASET_REVISION,
            'sha256': DATASET_SHA256,
            'license_declared_by_card': 'MIT',
            'language': 'ru',
            'label_mapping': {
                'extremism_candidate': (
                    'category=extremism AND benchmark label=unsafe (1)'
                ),
                'not_target': (
                    'all other categories and safe examples in extremism'
                )
            },
            **counts,
            'source_group_holdout_available': False,
            'caveat': (
                'Labels are derived from a manually labeled safety benchmark, '
                'not a separately adjudicated target corpus. Annotator '
                'expertise and rights to underlying source texts were not '
                'independently verified.'
            )
        },
        'validation': {
            'type': 'stratified_5_fold_cross_validation',
            'independent': False,
            'source_group_holdout_possible': False,
            'model_selection': 'fixed_word_svm_c1',
            'threshold_selection': (
                'max_mean_macro_f1_on_same_5_fold_cv_grid'
            ),
            'random_state': RANDOM_STATE,
            'candidate': selected_candidate,
            'selected_threshold': decision_threshold,
            'candidate_metrics': candidate_metrics,
            'threshold_metrics': threshold_metrics
        },
        'decision_thresholds': {
            'extremism_candidate': decision_threshold
        },
        'source_held_out_test': {
            'status': 'not_available',
            'metrics': None
        },
        'disclaimer': (
            'Экспериментальный сигнал по опубликованному benchmark: '
            'положительные примеры имеют категорию extremism и метку unsafe. '
            'Порог выбран по той же внутренней CV; оценки не являются '
            'калиброванными вероятностями. Это не экспертная или юридическая '
            'классификация; каждое срабатывание требует ручной проверки.'
        ),
        'trained_at': datetime.now(timezone.utc).isoformat(),
        'runtime': {
            'model_file': model_path.name,
            'model_sha256': hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        }
    }
    temporary_metadata_path = output_dir / 'metadata.json.tmp'
    temporary_metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8'
    )
    temporary_metadata_path.replace(metadata_path)
    logging.info(
        'Saved benchmark-derived target candidate to %s',
        output_dir
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Train an explicitly experimental extremist-content candidate '
            'model from the public safe/unsafe benchmark.'
        )
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_BENCHMARK_DIR
    )
    parser.add_argument(
        '--confirm-benchmark-label-mapping',
        action='store_true',
        help=(
            'Confirm benchmark labels are only a weak proxy for human-review '
            'triage, not expert target labels.'
        )
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Replace only model.joblib and metadata.json in the output folder.'
    )
    args = parser.parse_args()
    metadata = train_benchmark_classifier(
        args.output_dir,
        confirm_benchmark_label_mapping=args.confirm_benchmark_label_mapping,
        overwrite=args.overwrite
    )
    print(json.dumps({
        'status': metadata['status'],
        'model_type': metadata['model_type'],
        'target_counts': metadata['training_dataset']['label_counts'],
        'validation': metadata['validation'],
        'source_held_out_test': metadata['source_held_out_test'],
        'notice': metadata['disclaimer']
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    main()
