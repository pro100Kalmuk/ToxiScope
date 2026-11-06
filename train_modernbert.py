import json
import logging
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.nn import functional as torch_functional
from transformers import AutoTokenizer, Trainer, TrainingArguments

from model_loader import load_sequence_classification_model


SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_PATH = SCRIPT_DIR / 'toxic_dataset.csv'
EXPANDED_DATASET_PATH = SCRIPT_DIR / 'data' / 'toxic_dataset_expanded.csv'
MODEL_NAME = 'deepvk/RuModernBERT-small'
MODEL_CACHE = SCRIPT_DIR / 'model'
LABEL_COLUMNS = [
    'Токсичность',
    'Крайняя токсичность',
    'Непристойность',
    'Угроза',
    'Оскорбление',
    'Дискриминация по признаку',
    'Сексуальный контент'
]
CANDIDATE_DIR = (
    SCRIPT_DIR / 'model' / 'candidates' / 'rumodernbert_small_russian'
)
CHECKPOINT_ROOT = SCRIPT_DIR / 'model' / 'training_checkpoints'
CHECKPOINT_NAME = 'rumodernbert_small_russian'


def load_training_data(dataset_path=None):
    if dataset_path is None:
        dataset_path = (
            EXPANDED_DATASET_PATH
            if EXPANDED_DATASET_PATH.is_file()
            else DATASET_PATH
        )
    dataframe = pd.read_csv(dataset_path, encoding='utf-8')
    required_columns = {'text', *LABEL_COLUMNS}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"В обучающем CSV отсутствуют обязательные столбцы: "
            f"{', '.join(sorted(missing_columns))}"
        )

    dataframe = dataframe.dropna(subset=['text']).copy()
    dataframe['text'] = dataframe['text'].astype(str).str.strip()
    dataframe = dataframe[dataframe['text'] != ''].copy()
    if dataframe.empty:
        raise ValueError("В обучающем CSV нет непустых сообщений")

    for column in LABEL_COLUMNS:
        dataframe[column] = pd.to_numeric(dataframe[column], errors='raise')
        allowed_values = {-1, 0, 1} if column != LABEL_COLUMNS[0] else {0, 1}
        if not dataframe[column].isin(allowed_values).all():
            allowed = '0, 1 или -1 (неизвестно)' if -1 in allowed_values else '0 или 1'
            raise ValueError(
                f"Метка {column!r} должна содержать только {allowed}"
            )

    if dataframe['Токсичность'].nunique() < 2:
        raise ValueError(
            "Для стратифицированного разбиения нужны примеры обоих классов "
            "основной метки «Токсичность»"
        )
    return dataframe


def compute_metrics(eval_prediction):
    logits, labels = eval_prediction
    probabilities = torch.sigmoid(torch.as_tensor(logits)).numpy()
    predictions = (probabilities >= 0.5).astype(int)
    expected = np.asarray(labels).astype(int)
    known = expected >= 0
    if not known.any():
        return {'f1_micro': 0.0, 'f1_macro': 0.0}
    flat_expected = expected[known]
    flat_predictions = predictions[known]
    per_label_f1 = []
    for index in range(expected.shape[1]):
        label_known = known[:, index]
        if label_known.any():
            per_label_f1.append(f1_score(
                expected[label_known, index],
                predictions[label_known, index],
                zero_division=0
            ))
    return {
        'f1_micro': f1_score(
            flat_expected, flat_predictions, zero_division=0
        ),
        'f1_macro': float(np.mean(per_label_f1)) if per_label_f1 else 0.0
    }


def select_training_subset(dataframe, max_samples, seed):
    if not max_samples or max_samples >= len(dataframe):
        return dataframe.sample(frac=1, random_state=seed).reset_index(drop=True)
    if max_samples < 2:
        raise ValueError('--max-samples должен быть не меньше 2')
    if 'source' not in dataframe:
        return train_test_split(
            dataframe,
            train_size=max_samples,
            random_state=seed,
            stratify=dataframe[LABEL_COLUMNS[0]]
        )[0].sample(frac=1, random_state=seed).reset_index(drop=True)

    fine_grained_rows = dataframe[
        dataframe[LABEL_COLUMNS[1:]].ge(0).any(axis=1)
    ]
    binary_only_rows = dataframe.drop(index=fine_grained_rows.index)
    if max_samples < len(fine_grained_rows):
        raise ValueError(
            f'--max-samples не может быть меньше {len(fine_grained_rows)}: '
            'сначала сохраняются все строки с детальными метками'
        )
    remaining = max_samples - len(fine_grained_rows)
    if remaining > len(binary_only_rows):
        raise ValueError(
            f'Недостаточно бинарных строк для выборки из {max_samples}'
        )
    if remaining:
        sampled_binary, _ = train_test_split(
            binary_only_rows,
            train_size=remaining,
            random_state=seed,
            stratify=binary_only_rows[LABEL_COLUMNS[0]]
        )
        selected = pd.concat(
            [fine_grained_rows, sampled_binary], ignore_index=True
        )
    else:
        selected = fine_grained_rows.copy()
    return selected.sample(frac=1, random_state=seed).reset_index(drop=True)


def make_batch_collator(tokenizer):
    def collate(features):
        labels = torch.stack([feature['labels'] for feature in features])
        token_features = [
            {
                key: value
                for key, value in feature.items()
                if key != 'labels'
            }
            for feature in features
        ]
        batch = tokenizer.pad(token_features, return_tensors='pt')
        batch['labels'] = labels
        return batch

    return collate


class MaskedMultiLabelTrainer(Trainer):
    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        known = labels >= 0
        if not known.any():
            raise ValueError('В батче нет ни одной известной метки')
        losses = torch_functional.binary_cross_entropy_with_logits(
            outputs.logits,
            labels.clamp(min=0).to(outputs.logits.dtype),
            reduction='none'
        )
        loss = losses.masked_select(known).mean()
        return (loss, outputs) if return_outputs else loss


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Fine-tune a RuModernBERT size on the project toxicity data.'
    )
    parser.add_argument('--model-name', default=MODEL_NAME)
    parser.add_argument('--dataset', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=CANDIDATE_DIR)
    parser.add_argument('--max-samples', type=int, default=0,
                        help='Deterministic stratified subset size; 0 uses all data.')
    parser.add_argument('--epochs', type=float, default=5)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--resume-from-checkpoint',
        type=Path,
        default=None,
        help='Resume optimizer, scheduler, and model state from a Trainer checkpoint.'
    )
    parser.add_argument('--local-files-only', action='store_true')
    return parser.parse_args(argv)


def main(args=None):
    args = args or parse_args()
    if args.output_dir.exists():
        raise FileExistsError(
            f"Каталог результата уже существует: {args.output_dir}. "
            "Выберите новый --output-dir; существующие модели не перезаписываются."
        )
    if args.resume_from_checkpoint is not None:
        if not args.resume_from_checkpoint.is_dir():
            raise FileNotFoundError(
                f"Checkpoint для продолжения не найден: "
                f"{args.resume_from_checkpoint}"
            )
        if not (args.resume_from_checkpoint / 'trainer_state.json').is_file():
            raise ValueError(
                f"Папка не содержит checkpoint Trainer: "
                f"{args.resume_from_checkpoint}"
            )
    if args.max_samples < 0 or args.max_length <= 0 or args.batch_size <= 0:
        raise ValueError('Размеры выборки, длина и batch size должны быть положительными')

    dataframe = load_training_data(args.dataset)
    if args.max_samples < 0 or args.max_samples > len(dataframe):
        raise ValueError(f"--max-samples должен быть от 0 до {len(dataframe)}")
    dataframe = select_training_subset(
        dataframe, args.max_samples, args.seed
    )
    logging.info(
        'Модель %s; строк данных: %d; устройство: %s',
        args.model_name,
        len(dataframe),
        'CUDA' if torch.cuda.is_available() else 'CPU'
    )
    positive_counts = dataframe[LABEL_COLUMNS].eq(1).sum()
    rare_labels = positive_counts[positive_counts < 30]
    if not rare_labels.empty:
        logging.warning(
            "Для некоторых меток мало положительных примеров: %s",
            ', '.join(f'{label}={int(count)}' for label, count in rare_labels.items())
        )

    train_frame, validation_frame = train_test_split(
        dataframe,
        test_size=0.2,
        random_state=args.seed,
        stratify=dataframe['Токсичность']
    )
    train_frame = train_frame.copy()
    validation_frame = validation_frame.copy()
    train_frame['labels'] = train_frame[LABEL_COLUMNS].astype(float).values.tolist()
    validation_frame['labels'] = (
        validation_frame[LABEL_COLUMNS].astype(float).values.tolist()
    )
    train_dataset = Dataset.from_pandas(
        train_frame[['text', 'labels']].reset_index(drop=True),
        preserve_index=False
    )
    validation_dataset = Dataset.from_pandas(
        validation_frame[['text', 'labels']].reset_index(drop=True),
        preserve_index=False
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        cache_dir=str(MODEL_CACHE),
        local_files_only=args.local_files_only
    )

    def tokenize_batch(batch):
        return tokenizer(
            batch['text'],
            truncation=True,
            max_length=args.max_length,
            return_token_type_ids=False
        )

    train_dataset = train_dataset.map(tokenize_batch, batched=True)
    validation_dataset = validation_dataset.map(tokenize_batch, batched=True)
    columns = ['input_ids', 'attention_mask', 'labels']
    train_dataset.set_format(type='torch', columns=columns)
    validation_dataset.set_format(type='torch', columns=columns)

    label_to_id = {label: index for index, label in enumerate(LABEL_COLUMNS)}
    model = load_sequence_classification_model(
        args.model_name,
        cache_dir=str(MODEL_CACHE),
        local_files_only=args.local_files_only,
        ignore_mismatched_sizes=True,
        num_labels=len(LABEL_COLUMNS),
        problem_type='multi_label_classification',
        id2label={index: label for label, index in label_to_id.items()},
        label2id=label_to_id
    )

    run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    checkpoint_dir = CHECKPOINT_ROOT / args.output_dir.name / run_id
    training_batch_size = args.batch_size if torch.cuda.is_available() else min(args.batch_size, 4)
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=2,
        learning_rate=2e-5,
        per_device_train_batch_size=training_batch_size,
        per_device_eval_batch_size=max(training_batch_size, 4),
        gradient_accumulation_steps=max(1, args.batch_size // training_batch_size),
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model='f1_micro',
        greater_is_better=True,
        logging_dir=str(checkpoint_dir / 'logs'),
        logging_steps=20,
        report_to='none',
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0
    )
    trainer = MaskedMultiLabelTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=make_batch_collator(tokenizer),
        compute_metrics=compute_metrics
    )

    train_output = trainer.train(
        resume_from_checkpoint=(
            str(args.resume_from_checkpoint)
            if args.resume_from_checkpoint is not None else None
        )
    )
    metrics = trainer.evaluate()
    args.output_dir.mkdir(parents=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    predictions = trainer.predict(validation_dataset)
    probabilities = torch.sigmoid(torch.as_tensor(predictions.predictions)).numpy()
    expected = predictions.label_ids.astype(int)
    observed_metrics = {}
    for index, label in enumerate(LABEL_COLUMNS):
        known = expected[:, index] >= 0
        if not known.any():
            continue
        predicted = probabilities[known, index] >= 0.5
        precision, recall, f1, support = precision_recall_fscore_support(
            expected[known, index],
            predicted,
            average='binary',
            zero_division=0
        )
        observed_metrics[label] = {
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'positive_support': int(expected[known, index].sum()),
            'known_support': int(known.sum())
        }
    serializable_metrics = {
        key: float(value) if isinstance(value, (int, float, np.number)) else value
        for key, value in metrics.items()
    }
    serializable_metrics['training_runtime_seconds'] = float(
        train_output.metrics['train_runtime']
    )
    serializable_metrics['training_samples_per_second'] = float(
        train_output.metrics['train_samples_per_second']
    )
    serializable_metrics['training_sample_count'] = int(
        train_output.metrics['train_samples']
    )
    serializable_metrics['parameter_count'] = sum(
        parameter.numel() for parameter in model.parameters()
    )
    serializable_metrics.update({
        'model_name': args.model_name,
        'dataset_path': str(args.dataset or (
            EXPANDED_DATASET_PATH
            if EXPANDED_DATASET_PATH.is_file()
            else DATASET_PATH
        )),
        'sample_count': int(len(dataframe)),
        'max_length': args.max_length,
        'seed': args.seed,
        'metrics_by_label': observed_metrics,
        'independent_external_set': False
    })
    with (args.output_dir / 'evaluation_metrics.json').open(
        'w', encoding='utf-8'
    ) as metrics_file:
        json.dump(serializable_metrics, metrics_file, ensure_ascii=False, indent=2)
    print(f"Кандидат {args.model_name} сохранён: {args.output_dir}")
    print("Кандидат не активирован; сначала сравните его на независимой выборке.")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
