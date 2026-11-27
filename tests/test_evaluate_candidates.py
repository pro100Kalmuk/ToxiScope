import tempfile
import unittest
from pathlib import Path

import pandas as pd

from evaluate_model_candidates import (
    calculate_metrics,
    load_disjoint_test_data,
    normalize_text,
    parse_args,
    select_application_toxicity_scores,
    split_calibration_and_holdout,
    tune_threshold_for_recall,
)


class CandidateEvaluationTests(unittest.TestCase):
    def test_text_normalization_collapses_compatibility_and_whitespace(self):
        self.assertEqual(
            normalize_text('  Ｈｅｌｌｏ \tWORLD\n'),
            'hello world'
        )

    def test_application_defaults_match_runtime_and_preserve_legacy_report(self):
        args = parse_args([])

        self.assertEqual(args.max_length, 128)
        self.assertEqual(
            args.output.name,
            'external_evaluation_klamas_calibrated_holdout.json'
        )

    def test_application_toxicity_uses_maximum_toxic_category_score(self):
        scores = select_application_toxicity_scores(
            [
                [0.2, 0.9, 0.1],
                [0.8, 0.3, 0.4],
                [0.95, 0.2, 0.7]
            ],
            {
                0: 'Не токсичность',
                1: 'Оскорбление',
                2: 'Угроза'
            }
        )

        self.assertEqual(scores.tolist(), [0.9, 0.4, 0.7])

    def test_application_toxicity_requires_at_least_one_toxic_category(self):
        with self.assertRaisesRegex(ValueError, 'нет выходов'):
            select_application_toxicity_scores(
                [[0.9]],
                {0: 'Не токсичность'}
            )

    def test_threshold_tuning_meets_recall_target_at_highest_possible_threshold(self):
        threshold, metrics = tune_threshold_for_recall(
            [0.9, 0.8, 0.7, 0.6, 0.4],
            [1, 1, 1, 0, 0],
            target_recall=2 / 3
        )

        self.assertEqual(threshold, 0.8)
        self.assertEqual(metrics['recall'], 2 / 3)
        self.assertEqual(metrics['precision'], 1.0)

    def test_binary_toxicity_metrics_include_classes_pr_and_calibration(self):
        metrics = calculate_metrics(
            scores=[0.1, 0.8, 0.4, 0.7],
            expected=[0, 1, 1, 0],
            threshold=0.5
        )

        self.assertAlmostEqual(metrics['average_precision'], 0.833333, places=6)
        self.assertAlmostEqual(metrics['brier_score'], 0.225, places=6)
        self.assertAlmostEqual(
            metrics['expected_calibration_error_10_bins'], 0.4, places=6
        )
        self.assertEqual(
            metrics['per_class_metrics']['non_toxic']['support'], 2
        )
        self.assertEqual(
            metrics['per_class_metrics']['toxic']['support'], 2
        )

    def test_calibration_and_holdout_are_stratified_and_disjoint(self):
        frame = pd.DataFrame({
            'text': [f'message {index}' for index in range(100)],
            'label': [index % 2 for index in range(100)]
        })

        calibration_indices, holdout_indices = split_calibration_and_holdout(
            frame, calibration_fraction=0.3, seed=42
        )

        self.assertEqual(len(calibration_indices), 30)
        self.assertEqual(len(holdout_indices), 70)
        self.assertFalse(set(calibration_indices) & set(holdout_indices))
        self.assertEqual(
            set(frame.iloc[calibration_indices]['label'].unique()), {0, 1}
        )
        self.assertEqual(
            set(frame.iloc[holdout_indices]['label'].unique()), {0, 1}
        )

    def test_external_test_filter_removes_training_overlap_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            training_path = root / 'training.csv'
            test_path = root / 'test.parquet'
            pd.DataFrame({
                'text': ['known  text'],
                'label': [1]
            }).to_csv(training_path, index=False)
            pd.DataFrame({
                'text': [
                    ' KNOWN text ',
                    'unseen positive',
                    'unseen\tpositive',
                    'unseen negative',
                    '   ',
                    None
                ],
                'label': [1, 1, 1, 0, 0, 0]
            }).to_parquet(test_path, index=False)

            frame, stats = load_disjoint_test_data(test_path, training_path)

        self.assertEqual(frame['text'].tolist(), [
            'unseen positive', 'unseen negative'
        ])
        self.assertEqual(stats['source_rows'], 6)
        self.assertEqual(stats['nonempty_rows'], 4)
        self.assertEqual(stats['internal_exact_duplicates_removed'], 1)
        self.assertEqual(stats['excluded_exact_training_overlap'], 1)
        self.assertEqual(stats['evaluation_rows'], 2)
        self.assertEqual(stats['positive_support'], 1)
        self.assertEqual(stats['negative_support'], 1)
        self.assertTrue(stats['exact_normalized_text_disjoint_from_training'])


if __name__ == '__main__':
    unittest.main()
