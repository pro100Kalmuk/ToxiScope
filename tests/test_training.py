import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch

import train_modernbert
from model_loader import sequence_classification_class
from prepare_expanded_dataset import build_expanded_frame
from train_modernbert import (
    LABEL_COLUMNS,
    compute_metrics,
    load_training_data,
    make_batch_collator,
    find_validation_thresholds,
    metrics_by_label,
    threshold_calibration_metadata,
    parse_args,
    PeriodicCheckpointCallback,
    select_training_subset,
    serialize_training_metrics,
    split_independent_holdout
)


class TrainingDataTests(unittest.TestCase):
    def test_periodic_checkpoint_callback_saves_at_configured_steps(self):
        with TemporaryDirectory() as temp_dir:
            with patch.object(
                train_modernbert,
                'TRAINING_STATUS_PATH',
                Path(temp_dir) / 'training_status.json'
            ):
                callback = PeriodicCheckpointCallback(
                    save_steps=250,
                    model_name='test-model',
                    output_dir=Path(temp_dir) / 'candidate'
                )
                control = SimpleNamespace(should_save=False)

                callback.on_step_end(
                    SimpleNamespace(num_train_epochs=5),
                    SimpleNamespace(global_step=249, max_steps=1000, epoch=1.0),
                    control
                )
                self.assertFalse(control.should_save)

                state = SimpleNamespace(
                    global_step=250, max_steps=1000, epoch=1.25
                )
                callback.on_step_end(
                    SimpleNamespace(num_train_epochs=5), state, control
                )
                self.assertTrue(control.should_save)
                callback.on_save(
                    SimpleNamespace(output_dir=temp_dir),
                    state,
                    control
                )
                status = json.loads(
                    (Path(temp_dir) / 'training_status.json').read_text(
                        encoding='utf-8'
                    )
                )

        self.assertEqual(status['global_step'], 250)
        self.assertEqual(status['total_steps'], 1000)
        self.assertEqual(
            Path(status['last_checkpoint']).name,
            'checkpoint-250'
        )

    def test_rumodernbert_uses_its_explicit_transformers_classifier(self):
        from transformers import AutoConfig, AutoModelForSequenceClassification
        from transformers.models.modernbert import ModernBertForSequenceClassification

        config = AutoConfig.for_model('modernbert')

        self.assertIs(
            sequence_classification_class(config),
            ModernBertForSequenceClassification
        )
        self.assertIsNot(
            sequence_classification_class(config),
            AutoModelForSequenceClassification
        )

    def test_load_training_data_validates_and_drops_blank_text(self):
        rows = [
            {'text': 'сообщение', **{label: 0 for label in LABEL_COLUMNS}},
            {'text': '', **{label: 0 for label in LABEL_COLUMNS}},
            {'text': 'токсичное', **{label: 0 for label in LABEL_COLUMNS}}
        ]
        rows[0]['Токсичность'] = 0
        rows[2]['Токсичность'] = 1

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'dataset.csv'
            pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8')
            dataframe = load_training_data(path)

        self.assertEqual(len(dataframe), 2)
        self.assertTrue(set(LABEL_COLUMNS).issubset(dataframe.columns))

    def test_load_training_data_rejects_non_binary_labels(self):
        rows = [
            {'text': 'message', **{label: 0 for label in LABEL_COLUMNS}},
            {'text': 'another', **{label: 0 for label in LABEL_COLUMNS}}
        ]
        rows[0]['Токсичность'] = 0
        rows[1]['Токсичность'] = 1
        rows[0]['Угроза'] = 2

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'dataset.csv'
            pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8')

            with self.assertRaisesRegex(ValueError, '0, 1 или -1'):
                load_training_data(path)

    def test_load_training_data_allows_unknown_secondary_labels(self):
        rows = [
            {'text': 'neutral', **{label: 0 for label in LABEL_COLUMNS}},
            {'text': 'toxic', **{label: 0 for label in LABEL_COLUMNS}}
        ]
        rows[1]['Токсичность'] = 1
        rows[0]['Угроза'] = -1
        rows[1]['Угроза'] = -1

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'dataset.csv'
            pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8')
            dataframe = load_training_data(path)

        self.assertEqual(len(dataframe), 2)
        self.assertTrue(dataframe['Угроза'].eq(-1).all())

    def test_metrics_ignore_unknown_category_labels(self):
        metrics = compute_metrics((
            [[10.0, 1000.0], [-10.0, -10.0]],
            [[1, -1], [0, 0]]
        ))

        self.assertEqual(metrics['f1_micro'], 1.0)
        self.assertEqual(metrics['f1_macro'], 0.5)

    def test_training_metrics_use_dataset_size_without_train_samples_key(self):
        metrics = serialize_training_metrics(
            {
                'train_runtime': '3620',
                'train_samples_per_second': '8.839'
            },
            training_sample_count=32000
        )

        self.assertEqual(metrics['training_runtime_seconds'], 3620.0)
        self.assertEqual(metrics['training_samples_per_second'], 8.839)
        self.assertEqual(metrics['training_sample_count'], 32000)

    def test_independent_holdout_is_deterministic_and_groups_normalized_duplicates(self):
        rows = []
        for index in range(80):
            row = {
                'text': f'Message {index}',
                **{label: -1 for label in LABEL_COLUMNS}
            }
            row[LABEL_COLUMNS[0]] = index % 2
            rows.append(row)
            if index < 12:
                duplicate = dict(row)
                duplicate['text'] = f'  MESSAGE {index}  '
                rows.append(duplicate)
        frame = pd.DataFrame(rows)

        training, held_out = split_independent_holdout(frame, 0.2, 42)
        training_groups = set(
            training['text'].str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
        )
        held_out_groups = set(
            held_out['text'].str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
        )
        training_again, held_out_again = split_independent_holdout(frame, 0.2, 42)

        self.assertFalse(training_groups & held_out_groups)
        self.assertEqual(set(training[LABEL_COLUMNS[0]].unique()), {0, 1})
        self.assertEqual(set(held_out[LABEL_COLUMNS[0]].unique()), {0, 1})
        self.assertEqual(training['text'].tolist(), training_again['text'].tolist())
        self.assertEqual(held_out['text'].tolist(), held_out_again['text'].tolist())

    def test_validation_thresholds_transfer_to_independent_metrics(self):
        labels = ['toxicity', 'subtype']
        validation_expected = [[0, -1], [1, -1], [0, 0], [1, 1]]
        validation_probabilities = [
            [0.2, 0.0], [0.8, 0.0], [0.2, 0.4], [0.8, 0.9]
        ]
        thresholds = find_validation_thresholds(
            validation_probabilities, validation_expected, labels
        )
        independent_metrics = metrics_by_label(
            validation_probabilities, validation_expected, thresholds, labels
        )

        self.assertEqual(thresholds, {'toxicity': 0.5, 'subtype': 0.5})
        self.assertEqual(independent_metrics['toxicity']['f1'], 1.0)
        self.assertEqual(independent_metrics['toxicity']['known_support'], 4)
        self.assertEqual(independent_metrics['subtype']['known_support'], 2)

    def test_threshold_metadata_marks_low_support_labels_provisional(self):
        calibration = threshold_calibration_metadata(
            [[1, 1], [0, 0], [1, -1], [0, -1]],
            {'toxicity': 0.5, 'subtype': 0.4},
            labels=['toxicity', 'subtype'],
            minimum_positive_support=2
        )

        self.assertFalse(calibration['independent'])
        self.assertEqual(
            calibration['labels']['toxicity']['status'],
            'internal_validation_provisional'
        )
        self.assertEqual(
            calibration['labels']['subtype']['status'],
            'low_support_internal_validation'
        )
        self.assertEqual(
            calibration['labels']['subtype']['known_support'],
            2
        )

    def test_batch_collator_pads_to_longest_sequence_in_batch(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            'model/models--deepvk--RuModernBERT-small/snapshots/06d09cc59b2c4f61cb84e398e96e17aeead5b8b8',
            local_files_only=True
        )
        collate = make_batch_collator(tokenizer)
        examples = [
            {
                **tokenizer('короткий текст', return_tensors='pt'),
                'labels': torch.tensor([1, -1], dtype=torch.float32)
            },
            {
                **tokenizer('чуть более длинное сообщение', return_tensors='pt'),
                'labels': torch.tensor([0, 0], dtype=torch.float32)
            }
        ]
        examples = [
            {
                key: value.squeeze(0) if key != 'labels' else value
                for key, value in example.items()
            }
            for example in examples
        ]

        batch = collate(examples)

        self.assertEqual(batch['input_ids'].shape[0], 2)
        self.assertLess(batch['input_ids'].shape[1], 128)
        self.assertEqual(batch['labels'].tolist(), [[1.0, -1.0], [0.0, 0.0]])

    def test_expanded_data_masks_conflicting_local_subtype_labels(self):
        rows = [
            {'text': 'same text', **{label: 0 for label in LABEL_COLUMNS}},
            {'text': 'same text', **{label: 0 for label in LABEL_COLUMNS}}
        ]
        rows[0]['Токсичность'] = rows[1]['Токсичность'] = 1
        rows[0]['Угроза'] = 0
        rows[1]['Угроза'] = 1
        expanded, counts = build_expanded_frame(
            pd.DataFrame(rows),
            pd.DataFrame(columns=['text', 'target'])
        )

        self.assertEqual(len(expanded), 1)
        self.assertEqual(expanded.iloc[0]['Угроза'], -1)
        self.assertEqual(counts['local_conflicting_subtype_labels'], 1)

    def test_expanded_data_keeps_unknown_subtypes_and_local_labels(self):
        local_rows = [
            {'text': 'Toxic local', **{label: 0 for label in LABEL_COLUMNS}},
            {'text': 'Neutral local', **{label: 0 for label in LABEL_COLUMNS}}
        ]
        local_rows[0]['Токсичность'] = 1
        local_rows[0]['Угроза'] = 1
        local = pd.DataFrame(local_rows)
        public = pd.DataFrame([
            {'text': 'Toxic local', 'target': 0},
            {'text': 'Public toxic', 'target': 1},
            {'text': 'Public toxic', 'target': 1},
            {'text': 'Conflicting', 'target': 0},
            {'text': 'Conflicting', 'target': 1}
        ])

        expanded, counts = build_expanded_frame(local, public)

        public_toxic = expanded[expanded['text'] == 'Public toxic'].iloc[0]
        local_toxic = expanded[expanded['text'] == 'Toxic local'].iloc[0]
        self.assertEqual(len(expanded), 3)
        self.assertEqual(public_toxic['Токсичность'], 1)
        self.assertEqual(public_toxic['Угроза'], -1)
        self.assertEqual(local_toxic['Угроза'], 1)
        self.assertEqual(counts['public_rows_overlapping_local'], 1)
        self.assertEqual(counts['public_conflicting_duplicate_texts'], 1)

    def test_comparison_subset_retains_all_fine_grained_examples(self):
        rows = [
            {
                'text': f'detailed {index}',
                'source': 'toxic_dataset.csv',
                **{label: 0 for label in LABEL_COLUMNS}
            }
            for index in range(4)
        ]
        rows.extend(
            {
                'text': f'binary {index}',
                'source': 'public',
                **{
                    label: (index % 2 if label == LABEL_COLUMNS[0] else -1)
                    for label in LABEL_COLUMNS
                }
            }
            for index in range(6)
        )
        frame = pd.DataFrame(rows)

        subset = select_training_subset(frame, 7, 42)

        self.assertEqual(len(subset), 7)
        self.assertEqual(
            int(subset[LABEL_COLUMNS[1:]].ge(0).any(axis=1).sum()),
            4
        )
        self.assertEqual(
            subset['text'].tolist(),
            select_training_subset(frame, 7, 42)['text'].tolist()
        )

    def test_training_cli_accepts_a_resume_checkpoint(self):
        args = parse_args([
            '--resume-from-checkpoint',
            'model/training_checkpoints/run/checkpoint-1000'
        ])

        self.assertEqual(
            args.resume_from_checkpoint.as_posix(),
            'model/training_checkpoints/run/checkpoint-1000'
        )
        self.assertEqual(args.independent_test_size, 0.0)

    def test_training_cli_accepts_an_independent_holdout_size(self):
        args = parse_args(['--independent-test-size', '0.2'])

        self.assertEqual(args.independent_test_size, 0.2)


if __name__ == '__main__':
    unittest.main()
