import argparse
import csv
import hashlib
import io
import json
import logging
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score
)
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import SVC


APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
from extremism_pilot import (
    DEFAULT_SAFE_SCORE_UPPER_BOUND,
    DEFAULT_UNSAFE_SCORE_LOWER_BOUND,
    normalized_text_hash
)

DEFAULT_OUTPUT_DIR = (
    APP_DIR / 'model' / 'candidates' / 'extremism_pilot'
)
DATASET_URL = (
    'https://huggingface.co/datasets/redmadrobot-rnd/nsfw_benchmark/'
    'resolve/b2295b98dc4c09e8609ebc591f3ff8cfbbc5b76a/test.csv'
)
DATASET_REVISION = 'b2295b98dc4c09e8609ebc591f3ff8cfbbc5b76a'
DATASET_SHA256 = (
    '66c040a5e9b6f8dae18f3123b061bd787edf5a8c4694463f6cf62cb3a83b6e94'
)
RANDOM_STATE = 20261120
ABSTENTION_BANDS = (
    (DEFAULT_SAFE_SCORE_UPPER_BOUND, DEFAULT_UNSAFE_SCORE_LOWER_BOUND),
    (0.4, 0.6),
    (0.45, 0.55)
)


def download_dataset():
    request = urllib.request.Request(
        DATASET_URL,
        headers={'User-Agent': 'ToxiScope-extremism-pilot/1.0'}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise ValueError('Dataset exceeds the 10 MiB download limit.')
    actual_hash = hashlib.sha256(content).hexdigest()
    if actual_hash != DATASET_SHA256:
        raise ValueError(
            f'Dataset checksum mismatch for revision {DATASET_REVISION}.'
        )
    return content


def extract_russian_extremism_rows(content):
    rows = csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
    required = {'text', 'label', 'category', 'language'}
    if not required.issubset(set(rows.fieldnames or [])):
        raise ValueError('Dataset is missing required columns.')

    texts = []
    labels = []
    for row in rows:
        if (
            row['category'].strip().lower() != 'extremism'
            or row['language'].strip().lower() != 'ru'
        ):
            continue
        text = row['text'].strip()
        label = row['label'].strip()
        if text and label in {'0', '1'}:
            texts.append(text)
            labels.append(int(label))
    if len(texts) < 100 or set(labels) != {0, 1}:
        raise ValueError(
            'Dataset subset is too small or does not contain both classes.'
        )
    return texts, labels


def make_pipeline():
    return Pipeline([
        (
            'tfidf',
            TfidfVectorizer(
                analyzer='char_wb',
                ngram_range=(3, 5),
                min_df=2,
                max_features=200_000,
                sublinear_tf=True
            )
        ),
        (
            'classifier',
            SVC(
                C=5,
                kernel='linear',
                class_weight='balanced',
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ])


def make_word_char_pipeline():
    return Pipeline([
        (
            'tfidf',
            FeatureUnion([
                (
                    'word',
                    TfidfVectorizer(
                        analyzer='word',
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=100_000,
                        sublinear_tf=True
                    )
                ),
                (
                    'char',
                    TfidfVectorizer(
                        analyzer='char_wb',
                        ngram_range=(3, 5),
                        min_df=2,
                        max_features=200_000,
                        sublinear_tf=True
                    )
                )
            ])
        ),
        (
            'classifier',
            SVC(
                C=5,
                kernel='linear',
                class_weight='balanced',
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ])


def make_word_pipeline(c=5):
    return Pipeline([
        (
            'tfidf',
            TfidfVectorizer(
                analyzer='word',
                ngram_range=(1, 2),
                min_df=2,
                max_features=100_000,
                sublinear_tf=True
            )
        ),
        (
            'classifier',
            SVC(
                C=c,
                kernel='linear',
                class_weight='balanced',
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ])


def make_initial_logistic_baseline():
    return Pipeline([
        (
            'tfidf',
            TfidfVectorizer(
                analyzer='char',
                ngram_range=(2, 5),
                min_df=2,
                max_features=200_000,
                sublinear_tf=True
            )
        ),
        (
            'classifier',
            LogisticRegression(
                C=1,
                class_weight='balanced',
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )
    ])


def _summarize_repeats(repeat_metrics):
    metric_names = repeat_metrics[0]
    means = {
        f'{name}_mean': round(
            sum(metrics[name] for metrics in repeat_metrics)
            / len(repeat_metrics),
            6
        )
        for name in metric_names
    }
    standard_deviations = {
        f'{name}_std': round(
            (
                sum(
                    (metrics[name] - sum(
                        item[name] for item in repeat_metrics
                    ) / len(repeat_metrics)) ** 2
                    for metrics in repeat_metrics
                ) / len(repeat_metrics)
            ) ** 0.5,
            6
        )
        for name in metric_names
    }
    return means | standard_deviations | {'per_repeat': repeat_metrics}


def cross_validate_pilot(
    texts,
    labels,
    pipeline_factory=make_pipeline,
    diagnostic_thresholds=(0.35, 0.5, 0.65)
):
    labels = list(labels)
    repeat_metrics = []
    threshold_repeat_metrics = {
        threshold: [] for threshold in diagnostic_thresholds
    }
    abstention_repeat_metrics = {
        band: [] for band in ABSTENTION_BANDS
    }
    for repeat in range(3):
        fold_splitter = StratifiedKFold(
            n_splits=4,
            shuffle=True,
            random_state=RANDOM_STATE + repeat
        )
        unsafe_scores = [None] * len(texts)
        for train_indices, validation_indices in fold_splitter.split(
            texts, labels
        ):
            model = pipeline_factory()
            train_texts = [texts[index] for index in train_indices]
            train_labels = [labels[index] for index in train_indices]
            validation_texts = [
                texts[index] for index in validation_indices
            ]
            model.fit(train_texts, train_labels)
            probabilities = model.predict_proba(validation_texts)
            unsafe_index = list(model.classes_).index(1)
            for index, probability in zip(
                validation_indices, probabilities
            ):
                unsafe_scores[index] = float(probability[unsafe_index])
        if any(score is None for score in unsafe_scores):
            raise RuntimeError('Cross-validation did not predict every row.')
        for threshold in diagnostic_thresholds:
            predictions = [
                1 if score >= threshold else 0
                for score in unsafe_scores
            ]
            threshold_repeat_metrics[threshold].append({
                'accuracy': float(accuracy_score(labels, predictions)),
                'macro_f1': float(f1_score(
                    labels, predictions, average='macro'
                )),
                'unsafe_precision': float(precision_score(
                    labels, predictions, pos_label=1, zero_division=0
                )),
                'unsafe_recall': float(recall_score(
                    labels, predictions, pos_label=1, zero_division=0
                ))
            })
        for safe_upper, unsafe_lower in ABSTENTION_BANDS:
            abstaining_predictions = [
                0 if score < safe_upper
                else 1 if score >= unsafe_lower
                else -1
                for score in unsafe_scores
            ]
            covered = [
                (label, prediction)
                for label, prediction in zip(labels, abstaining_predictions)
                if prediction != -1
            ]
            covered_labels = [label for label, _ in covered]
            covered_predictions = [prediction for _, prediction in covered]
            positive_count = sum(label == 1 for label in labels)
            detected_unsafe = sum(
                label == 1 and prediction == 1
                for label, prediction in zip(labels, abstaining_predictions)
            )
            abstention_repeat_metrics[(safe_upper, unsafe_lower)].append({
                'coverage': len(covered) / len(labels),
                'abstention_rate': (
                    len(labels) - len(covered)
                ) / len(labels),
                'selective_accuracy': (
                    float(accuracy_score(
                        covered_labels,
                        covered_predictions
                    ))
                    if covered else 0.0
                ),
                'selective_macro_f1': (
                    float(f1_score(
                        covered_labels,
                        covered_predictions,
                        average='macro',
                        labels=[0, 1],
                        zero_division=0
                    ))
                    if covered else 0.0
                ),
                'unsafe_detection_recall_all_records': (
                    detected_unsafe / positive_count if positive_count else 0.0
                )
            })
        repeat_metrics.append(threshold_repeat_metrics[0.5][-1])

    return _summarize_repeats(repeat_metrics) | {
        'threshold_diagnostics': {
            str(threshold): _summarize_repeats(metrics)
            for threshold, metrics in threshold_repeat_metrics.items()
        },
        'abstention_band_diagnostics': {
            f'{safe_upper:.2f}-{unsafe_lower:.2f}': _summarize_repeats(
                repeat_metrics
            )
            for (safe_upper, unsafe_lower), repeat_metrics
            in abstention_repeat_metrics.items()
        }
    }


def train_pilot(content, output_dir=DEFAULT_OUTPUT_DIR):
    texts, labels = extract_russian_extremism_rows(content)
    candidate_factories = {
        'char_wb_linear_svc': make_pipeline,
        'word_char_linear_svc': make_word_char_pipeline,
        'word_linear_svc': make_word_pipeline,
        'word_linear_svc_c1': lambda: make_word_pipeline(c=1),
        'initial_char_logistic_regression': make_initial_logistic_baseline
    }
    candidate_metrics = {
        name: cross_validate_pilot(texts, labels, pipeline_factory=factory)
        for name, factory in candidate_factories.items()
    }
    selected_candidate = 'word_linear_svc_c1'
    metrics = dict(candidate_metrics[selected_candidate])
    metrics['candidate_models'] = candidate_metrics
    metrics['selected_candidate'] = selected_candidate
    baseline_metrics = candidate_metrics[
        'initial_char_logistic_regression'
    ]
    metrics['macro_f1_mean_delta_vs_initial_logistic'] = round(
        metrics['macro_f1_mean'] - baseline_metrics['macro_f1_mean'],
        6
    )
    final_model = candidate_factories[selected_candidate]()
    final_model.fit(texts, labels)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'model.joblib'
    metadata_path = output_dir / 'metadata.json'
    joblib.dump(final_model, model_path)
    metadata = {
        'status': 'experimental_pilot',
        'model_name': 'ToxiScope Russian Extremism Safety Pilot',
        'model_type': 'word_tfidf_linear_svc_c1',
        'target_category': 'benchmark-extremism category safe/unsafe signal',
        'language': 'ru',
        'label_mapping': {'0': 'safe', '1': 'unsafe'},
        'training_dataset': {
            'id': 'redmadrobot-rnd/nsfw_benchmark',
            'revision': DATASET_REVISION,
            'sha256': hashlib.sha256(content).hexdigest(),
            'license_declared_by_card': 'MIT',
            'subset': 'category=extremism, language=ru',
            'source_group': 'redmadrobot-rnd/nsfw_benchmark',
            'records': len(texts),
            'unique_normalized_texts': len({
                normalized_text_hash(text) for text in texts
            }),
            'exact_normalized_duplicate_rows': len(texts) - len({
                normalized_text_hash(text) for text in texts
            }),
            'label_counts': {
                'safe': labels.count(0),
                'unsafe': labels.count(1)
            },
            'caveat': (
                'The dataset card describes manually labeled safety data; '
                'annotator expertise and rights to underlying source text '
                'were not independently verified.'
            )
        },
        'validation': {
            'type': (
                '4_fold_stratified_cross_validation_repeated_3_times_'
                'with_fixed_threshold_diagnostics'
            ),
            'independent': False,
            'selection_bias_possible': True,
            'source_group_holdout_possible': False,
            'random_state': RANDOM_STATE,
            'metrics': metrics,
            'interpretation': (
                'Internal model and threshold comparison only. The selected '
                'candidate and its hyperparameter were chosen after comparing '
                'settings on this same published benchmark, so its score is '
                'selection-biased. The benchmark provides no row-level source '
                'groups for a source-held-out estimate. This is not an '
                'independent expert test and does not establish legal '
                'classification quality.'
            )
        },
        'decision_policy': {
            'safe_score_upper_bound': DEFAULT_SAFE_SCORE_UPPER_BOUND,
            'unsafe_score_lower_bound': DEFAULT_UNSAFE_SCORE_LOWER_BOUND,
            'uncertain_interval': '[0.35, 0.65)',
            'calibrated': False,
            'interpretation': (
                'Conservative abstention heuristic for manual review only; '
                'bounds are not expert-calibrated.'
            )
        },
        'independent_expert_test': {'status': 'not_run'},
        'threshold': 0.5,
        'training_text_sha256': sorted({
            normalized_text_hash(text) for text in texts
        }),
        'trained_at': datetime.now(timezone.utc).isoformat(),
        'runtime': {
            'model_file': model_path.name,
            'model_sha256': hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        }
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8'
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Train a separate experimental Russian-language moderation '
            'signal on the pinned public benchmark.'
        )
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    content = download_dataset()
    metadata = train_pilot(content, args.output_dir)
    print(json.dumps({
        'status': metadata['status'],
        'model_dir': str(args.output_dir),
        'dataset': metadata['training_dataset']['id'],
        'records': metadata['training_dataset']['records'],
        'internal_validation': metadata['validation']['metrics'],
        'independent_expert_test': metadata['independent_expert_test'],
        'notice': metadata['validation']['interpretation']
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
