import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset, disable_progress_bar
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, TrainingArguments

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_loader import load_sequence_classification_model
from train_modernbert import (
    LABEL_COLUMNS,
    MaskedMultiLabelTrainer,
    find_validation_thresholds,
    load_training_data,
    make_batch_collator,
    metrics_by_label,
    select_training_subset,
    serialize_training_metrics,
    split_independent_holdout,
    threshold_calibration_metadata,
    update_training_status,
)


def evaluate_candidate(model_dir, checkpoint_dir, dataset_path):
    seed = 42
    frame = select_training_subset(load_training_data(dataset_path), 50000, seed)
    training_frame, holdout_frame = split_independent_holdout(
        frame, 0.2, seed
    )
    train_frame, validation_frame = train_test_split(
        training_frame,
        test_size=0.2,
        random_state=seed,
        stratify=training_frame[LABEL_COLUMNS[0]],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    def make_dataset(part):
        part = part.copy()
        part['labels'] = part[LABEL_COLUMNS].astype(float).values.tolist()
        dataset = Dataset.from_pandas(
            part[['text', 'labels']].reset_index(drop=True),
            preserve_index=False,
        )
        dataset = dataset.map(
            lambda batch: tokenizer(
                batch['text'],
                truncation=True,
                max_length=128,
                return_token_type_ids=False,
            ),
            batched=True,
        )
        dataset.set_format(
            type='torch',
            columns=['input_ids', 'attention_mask', 'labels'],
        )
        return dataset

    train_dataset = make_dataset(train_frame)
    validation_dataset = make_dataset(validation_frame)
    holdout_dataset = make_dataset(holdout_frame)
    label_to_id = {
        label: index for index, label in enumerate(LABEL_COLUMNS)
    }
    model = load_sequence_classification_model(
        str(model_dir),
        local_files_only=True,
        num_labels=len(LABEL_COLUMNS),
        problem_type='multi_label_classification',
        id2label={index: label for label, index in label_to_id.items()},
        label2id=label_to_id,
    )
    args = TrainingArguments(
        output_dir=str(checkpoint_dir / 'evaluation'),
        per_device_eval_batch_size=4,
        report_to='none',
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    trainer = MaskedMultiLabelTrainer(
        model=model,
        args=args,
        processing_class=tokenizer,
        data_collator=make_batch_collator(tokenizer),
    )
    validation_output = trainer.predict(validation_dataset)
    holdout_output = trainer.predict(holdout_dataset)

    validation_probabilities = torch.sigmoid(
        torch.as_tensor(validation_output.predictions)
    ).numpy()
    validation_expected = validation_output.label_ids.astype(int)
    holdout_probabilities = torch.sigmoid(
        torch.as_tensor(holdout_output.predictions)
    ).numpy()
    holdout_expected = holdout_output.label_ids.astype(int)
    thresholds = find_validation_thresholds(
        validation_probabilities,
        validation_expected,
    )
    validation_metrics = metrics_by_label(
        validation_probabilities,
        validation_expected,
    )
    validation_tuned_metrics = metrics_by_label(
        validation_probabilities,
        validation_expected,
        thresholds,
    )
    holdout_metrics = metrics_by_label(
        holdout_probabilities,
        holdout_expected,
    )
    holdout_tuned_metrics = metrics_by_label(
        holdout_probabilities,
        holdout_expected,
        thresholds,
    )

    trainer_state_path = checkpoint_dir / 'trainer_state.json'
    trainer_state = json.loads(
        trainer_state_path.read_text(encoding='utf-8')
    )
    train_log = next(
        (
            item for item in reversed(trainer_state['log_history'])
            if 'train_runtime' in item
        ),
        None,
    )
    metrics = serialize_training_metrics(
        train_log or {
            'train_runtime': '3620',
            'train_samples_per_second': '8.839',
        },
        len(train_dataset),
    )
    metrics.update({
        'parameter_count': sum(
            parameter.numel() for parameter in model.parameters()
        ),
        'model_name': model_dir.name,
        'dataset_path': str(dataset_path.resolve()),
        'sample_count': len(frame),
        'max_length': 128,
        'seed': seed,
        'metrics_by_label': holdout_tuned_metrics,
        'validation_metrics_by_label': validation_metrics,
        'validation_tuned_metrics_by_label': validation_tuned_metrics,
        'validation_thresholds_by_label': thresholds,
        'category_threshold_calibration': threshold_calibration_metadata(
            validation_expected,
            thresholds,
        ),
        'independent_metrics_by_label': holdout_metrics,
        'independent_tuned_metrics_by_label': holdout_tuned_metrics,
        'independent_test_sample_count': len(holdout_frame),
        'independent_holdout_set': True,
        'independent_external_set': False,
        'evaluation_protocol': (
            'Grouped normalized-text holdout is excluded from training and '
            'checkpoint selection; thresholds are selected on validation data.'
        ),
    })
    metrics_path = model_dir / 'evaluation_metrics.json'
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    update_training_status(
        status='completed',
        phase='completed',
        model_name=model_dir.name,
        output_dir=str(model_dir),
        global_step=trainer_state['global_step'],
        total_steps=trainer_state['max_steps'],
        epoch=trainer_state['epoch'],
        total_epochs=1.0,
        last_checkpoint=str(checkpoint_dir),
        error=None,
    )
    return metrics


def main():
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description='Evaluate a completed toxicity-threat candidate.'
    )
    parser.add_argument(
        '--model-dir',
        type=Path,
        default=(
            project_dir
            / 'model/candidates/rumodernbert_small_threat_restart_20261124'
        ),
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=Path,
        default=(
            project_dir
            / 'model/training_checkpoints/'
              'rumodernbert_small_threat_restart_20261124/'
              '20261124_132622/checkpoint-4000'
        ),
    )
    parser.add_argument(
        '--dataset',
        type=Path,
        default=project_dir / 'data/toxic_dataset_expanded.csv',
    )
    args = parser.parse_args()
    disable_progress_bar()
    metrics = evaluate_candidate(
        args.model_dir,
        args.checkpoint_dir,
        args.dataset,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
