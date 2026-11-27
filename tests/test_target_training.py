import tempfile
import unittest
from pathlib import Path

from scripts.train_target_extremism_model import (
    TARGET_LABELS,
    split_by_source,
    train_target_classifier
)


class TargetTrainingTests(unittest.TestCase):
    def test_source_split_keeps_groups_disjoint_and_labels_present(self):
        rows = [
            {
                'source_group': f'source-{source_index}',
                'adjudicated_label': label
            }
            for source_index in range(10)
            for label in TARGET_LABELS
        ]

        split = split_by_source(rows)
        groups = split['source_groups']

        self.assertTrue(set(groups['train']).isdisjoint(groups['validation']))
        self.assertTrue(set(groups['train']).isdisjoint(groups['test']))
        self.assertTrue(set(groups['validation']).isdisjoint(groups['test']))
        self.assertEqual(len(groups['train']), 6)
        self.assertEqual(len(groups['validation']), 2)
        self.assertEqual(len(groups['test']), 2)
        for split_name in ('train', 'validation', 'test'):
            labels = {
                rows[index]['adjudicated_label']
                for index in split[split_name]
            }
            self.assertEqual(labels, set(TARGET_LABELS))

    def test_training_requires_external_approvals_before_data_access(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_csv = Path(directory) / 'not-present.csv'
            with self.assertRaisesRegex(ValueError, 'Supervisor-approved'):
                train_target_classifier(missing_csv)

            with self.assertRaisesRegex(ValueError, 'Authorized collection'):
                train_target_classifier(
                    missing_csv,
                    confirm_approved_taxonomy=True
                )


if __name__ == '__main__':
    unittest.main()
