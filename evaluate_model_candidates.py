import argparse
import gc
import hashlib
import json
import logging
import re
import tempfile
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from model_loader import load_sequence_classification_model
from scripts.evaluation_metrics import expected_calibration_error


SCRIPT_DIR = Path(__file__).resolve().parent
OLD_MODEL = SCRIPT_DIR / 'model' / 'candidates' / 'rumodernbert_small_russian'
NEW_MODEL = (
    SCRIPT_DIR / 'model' / 'candidates'
    / 'rumodernbert_small_expanded_full_resumed_20261109_0742'
)
TRAINING_DATA = SCRIPT_DIR / 'data' / 'toxic_dataset_expanded.csv'
DATASET_URL = (
    'https://huggingface.co/datasets/klamas/russian-toxic/resolve/'
    'eea2e077780960596524fc5bffcdd473775edaed/'
    'data/test-00000-of-00001.parquet'
)
DATASET_REPOSITORY = 'klamas/russian-toxic'
DATASET_REVISION = 'eea2e077780960596524fc5bffcdd473775edaed'
DEFAULT_REPORT = NEW_MODEL / 'external_evaluation_klamas_calibrated_holdout.json'
logger = logging.getLogger('candidate_evaluation')


def normalize_text(text):
    normalized = unicodedata.normalize('NFKC', str(text)).casefold()
    return re.sub(r'\s+', ' ', normalized).strip()


def select_application_toxicity_scores(probabilities, labels):
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2:
        raise ValueError('Ожидалась матрица вероятностей по классам.')
    toxicity_indices = [
        int(index)
        for index, label in labels.items()
        if str(label).strip().casefold() not in {
            'не токсичность', 'non-toxic', 'non_toxic', 'nontoxic'
        }
    ]
    if not toxicity_indices:
        raise ValueError(
            'В конфигурации модели нет выходов для токсичных категорий.'
        )
    if any(index < 0 or index >= probabilities.shape[1] for index in toxicity_indices):
        raise ValueError(
            'Индекс токсичной метки не соответствует выходам модели.'
        )
    return np.max(probabilities[:, toxicity_indices], axis=1)


def download_dataset():
    request = Request(
        DATASET_URL,
        headers={'User-Agent': 'ToxiScope-model-evaluation/1.0'}
    )
    with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as file:
        temporary_path = Path(file.name)
        try:
            with urlopen(request, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    file.write(chunk)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
    return temporary_path


def load_disjoint_test_data(dataset_path, training_data_path):
    test_frame = pd.read_parquet(dataset_path)
    source_rows = len(test_frame)
    if not {'text', 'label'}.issubset(test_frame.columns):
        raise ValueError('Ожидались колонки text и label в parquet-тесте.')
    test_frame = test_frame[['text', 'label']].dropna(subset=['text']).copy()
    test_frame['text'] = test_frame['text'].astype(str)
    test_frame['label'] = pd.to_numeric(test_frame['label'], errors='raise')
    if not test_frame['label'].isin({0, 1}).all():
        raise ValueError('Внешняя тестовая разметка должна содержать 0 или 1.')
    test_frame['_normalized'] = test_frame['text'].map(normalize_text)
    test_frame = test_frame[test_frame['_normalized'] != ''].copy()
    nonempty_rows = len(test_frame)
    test_frame = test_frame.drop_duplicates('_normalized', keep='first')
    unique_nonempty_rows = len(test_frame)
    duplicates_removed = nonempty_rows - unique_nonempty_rows

    training_texts = pd.read_csv(
        training_data_path, encoding='utf-8', usecols=['text']
    )['text'].dropna()
    training_keys = set(training_texts.map(normalize_text))
    disjoint_mask = ~test_frame['_normalized'].isin(training_keys)
    excluded_training_overlap = int((~disjoint_mask).sum())
    test_frame = test_frame[disjoint_mask].reset_index(drop=True)
    if test_frame.empty:
        raise ValueError('После удаления точных пересечений тестовая выборка пуста.')

    return test_frame, {
        'source_rows': int(source_rows),
        'nonempty_rows': int(nonempty_rows),
        'unique_nonempty_rows': int(unique_nonempty_rows),
        'excluded_exact_training_overlap': excluded_training_overlap,
        'internal_exact_duplicates_removed': int(duplicates_removed),
        'evaluation_rows': int(len(test_frame)),
        'positive_support': int((test_frame['label'] == 1).sum()),
        'negative_support': int((test_frame['label'] == 0).sum()),
        'exact_normalized_text_disjoint_from_training': True
    }


def predict_toxicity_scores(model_path, texts, batch_size, max_length):
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True
    )
    model = load_sequence_classification_model(
        str(model_path), local_files_only=True
    )
    model.to(torch.device('cpu'))
    model.eval()
    labels = model.config.id2label
    normalized_labels = {
        int(index): str(label)
        for index, label in labels.items()
    }
    if len(normalized_labels) != int(model.config.num_labels):
        raise ValueError(f'Некорректная конфигурация классов: {model_path}')

    predicted_scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = tokenizer(
                batch,
                return_tensors='pt',
                truncation=True,
                padding=True,
                max_length=max_length,
                return_token_type_ids=False
            )
            logits = model(**inputs).logits
            probabilities = torch.sigmoid(logits).cpu().numpy()
            predicted_scores.extend(
                select_application_toxicity_scores(probabilities, labels)
            )
            if (start + len(batch)) % 1000 < batch_size:
                logger.info(
                    '%s: обработано %d/%d',
                    model_path.name,
                    min(start + len(batch), len(texts)),
                    len(texts)
                )

    scores = np.asarray(predicted_scores, dtype=np.float64)
    del model, tokenizer
    gc.collect()
    return scores, hashlib.sha256(
        np.asarray(scores, dtype='<f8').tobytes()
    ).hexdigest()


def calculate_metrics(scores, expected, threshold, model_path=None):
    scores = np.asarray(scores, dtype=np.float64)
    expected = np.asarray(expected, dtype=int)
    predictions = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        expected, predictions, average='binary', zero_division=0
    )
    class_precision, class_recall, class_f1, class_support = (
        precision_recall_fscore_support(
            expected, predictions, labels=[0, 1], zero_division=0
        )
    )
    matrix = confusion_matrix(expected, predictions, labels=[0, 1])
    results = {
        'threshold': threshold,
        'accuracy': float(accuracy_score(expected, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(expected, predictions)),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'average_precision': float(average_precision_score(expected, scores)),
        'brier_score': float(brier_score_loss(expected, scores)),
        'expected_calibration_error_10_bins': expected_calibration_error(
            expected, scores
        ),
        'per_class_metrics': {
            label: {
                'precision': float(class_precision[index]),
                'recall': float(class_recall[index]),
                'f1': float(class_f1[index]),
                'support': int(class_support[index])
            }
            for index, label in enumerate(('non_toxic', 'toxic'))
        },
        'confusion_matrix': {
            'true_negative': int(matrix[0, 0]),
            'false_positive': int(matrix[0, 1]),
            'false_negative': int(matrix[1, 0]),
            'true_positive': int(matrix[1, 1])
        }
    }
    if model_path is not None:
        results['model_path'] = str(model_path.relative_to(SCRIPT_DIR))
    return results


def tune_threshold_for_recall(scores, expected, target_recall):
    scores = np.asarray(scores, dtype=np.float64)
    expected = np.asarray(expected, dtype=int)
    if scores.ndim != 1 or len(scores) != len(expected) or not len(scores):
        raise ValueError('Ожидались непустые одномерные оценки и метки одинаковой длины.')
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Оценки модели должны быть конечными числами от 0 до 1.')
    if not 0 < target_recall <= 1:
        raise ValueError('Целевая полнота должна быть между 0 и 1.')
    if not np.isin(expected, [0, 1]).all() or not (expected == 1).any():
        raise ValueError('Для настройки порога нужны бинарные метки с положительными примерами.')

    _, recalls, thresholds = precision_recall_curve(expected, scores)
    eligible = np.flatnonzero(recalls[:-1] >= target_recall)
    if not len(eligible):
        raise RuntimeError(
            f'Не удалось найти порог с полнотой не ниже {target_recall:.3f}.'
        )
    threshold = float(thresholds[eligible[-1]])
    return threshold, calculate_metrics(scores, expected, threshold)


def split_calibration_and_holdout(frame, calibration_fraction, seed):
    if not 0 < calibration_fraction < 1:
        raise ValueError('Доля calibration-части должна быть между 0 и 1.')
    labels = frame['label'].to_numpy(dtype=int)
    calibration_indices, holdout_indices = train_test_split(
        np.arange(len(frame)),
        train_size=calibration_fraction,
        random_state=seed,
        stratify=labels
    )
    return calibration_indices, holdout_indices


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Сравнение моделей на внешнем бинарном тесте токсичности.'
    )
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--training-data', type=Path, default=TRAINING_DATA)
    parser.add_argument('--old-model', type=Path, default=OLD_MODEL)
    parser.add_argument('--new-model', type=Path, default=NEW_MODEL)
    parser.add_argument('--output', type=Path, default=DEFAULT_REPORT)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--target-recall', type=float, default=0.9)
    parser.add_argument('--calibration-fraction', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size <= 0 or args.max_length <= 0:
        raise ValueError('Размер пакета и длина токенизации должны быть > 0.')
    if not 0 < args.threshold < 1:
        raise ValueError('Порог должен быть между 0 и 1.')
    if not 0 < args.target_recall <= 1:
        raise ValueError('Целевая полнота должна быть между 0 и 1.')
    if not 0 < args.calibration_fraction < 1:
        raise ValueError('Доля calibration-части должна быть между 0 и 1.')
    for path in (args.training_data, args.old_model, args.new_model):
        if not path.exists():
            raise FileNotFoundError(f'Не найден требуемый путь: {path}')

    temporary_dataset = None
    dataset_path = args.dataset
    if dataset_path is None:
        temporary_dataset = download_dataset()
        dataset_path = temporary_dataset
    try:
        frame, dataset_stats = load_disjoint_test_data(
            dataset_path, args.training_data
        )
        calibration_indices, holdout_indices = split_calibration_and_holdout(
            frame, args.calibration_fraction, args.seed
        )
        old_scores, old_scores_hash = predict_toxicity_scores(
            args.old_model, frame['text'].tolist(), args.batch_size,
            args.max_length
        )
        new_scores, new_scores_hash = predict_toxicity_scores(
            args.new_model, frame['text'].tolist(), args.batch_size,
            args.max_length
        )
        calibration_frame = frame.iloc[calibration_indices]
        holdout_frame = frame.iloc[holdout_indices]
        calibration_expected = calibration_frame['label'].to_numpy(dtype=int)
        holdout_expected = holdout_frame['label'].to_numpy(dtype=int)
        tuned_threshold, calibration_metrics = tune_threshold_for_recall(
            new_scores[calibration_indices],
            calibration_expected,
            args.target_recall
        )
        holdout_metrics = {
            'previous_candidate_default': calculate_metrics(
                old_scores[holdout_indices],
                holdout_expected,
                args.threshold,
                args.old_model
            ),
            'expanded_candidate_default': calculate_metrics(
                new_scores[holdout_indices],
                holdout_expected,
                args.threshold,
                args.new_model
            ),
            'expanded_candidate_recall_tuned': calculate_metrics(
                new_scores[holdout_indices],
                holdout_expected,
                tuned_threshold,
                args.new_model
            )
        }
    finally:
        if temporary_dataset is not None:
            temporary_dataset.unlink(missing_ok=True)

    report = {
        'dataset': {
            'repository': DATASET_REPOSITORY,
            'revision': DATASET_REVISION,
            'split': 'test',
            'license_declared_by_dataset_card': 'MIT',
            **dataset_stats,
            'calibration_rows': int(len(calibration_frame)),
            'calibration_positive_support': int(
                (calibration_frame['label'] == 1).sum()
            ),
            'holdout_rows': int(len(holdout_frame)),
            'holdout_positive_support': int(
                (holdout_frame['label'] == 1).sum()
            )
        },
        'protocol': {
            'task': 'application-level binary toxicity',
            'prediction_rule': (
                'Positive if the maximum sigmoid output over toxic categories '
                'reaches the threshold, matching the application '
                'decision path.'
            ),
            'default_threshold': args.threshold,
            'target_recall': args.target_recall,
            'threshold_tuned_on_calibration_only': tuned_threshold,
            'calibration_fraction': args.calibration_fraction,
            'split_seed': args.seed,
            'holdout_used_for_threshold_selection': False,
            'max_length': args.max_length,
            'exact_training_texts_removed': True,
            'models_evaluated_independently_on_identical_rows': True,
            'source_independence': (
                'Not guaranteed: this public benchmark merges sources also '
                'present in the expanded training corpus. Exact normalized '
                'text overlap was removed, but provenance-level and semantic '
                'overlap may remain. Treat as external diagnostic, not a fully '
                'independent Telegram benchmark.'
            ),
            'prior_benchmark_inspection': (
                'Aggregate results on this benchmark were previously reported '
                'using a different score rule (the named Toxicity output). '
                'This holdout was not used for threshold selection, but the '
                'benchmark is not a pristine blind test.'
            ),
            'fine_grained_category_metrics': (
                'Unavailable: the benchmark has binary labels only.'
            )
        },
        'models': {
            'calibration': {
                'expanded_candidate_recall_target': calibration_metrics
            },
            'holdout': holdout_metrics,
            'score_vector_sha256': {
                'previous_candidate': old_scores_hash,
                'expanded_candidate': new_scores_hash
            },
            'threshold_tradeoff_on_holdout': {
                metric: (
                    holdout_metrics['expanded_candidate_recall_tuned'][metric]
                    - holdout_metrics['expanded_candidate_default'][metric]
                )
                for metric in (
                    'accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1'
                )
            }
        }
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'Отчёт сохранён: {args.output}')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    main()
