import csv
import tempfile
import unittest
from pathlib import Path

from scripts.validate_target_annotations import (
    REQUIRED_COLUMNS,
    validate_target_annotations
)


class TargetAnnotationValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'annotations.csv'

    def _row(self, record_id, source_group, text, label):
        return {
            'record_id': record_id,
            'source_group': source_group,
            'text': text,
            'context': '',
            'source_provenance': 'documented source reference',
            'reuse_basis': 'permission documented',
            'annotation_protocol_version': 'draft-v1',
            'annotator_1_id': 'reviewer-a',
            'annotator_1_qualification': 'expert reviewer',
            'annotator_1_label': label,
            'annotator_1_rationale_code': 'context-reviewed',
            'annotator_2_id': 'reviewer-b',
            'annotator_2_qualification': 'expert reviewer',
            'annotator_2_label': label,
            'annotator_2_rationale_code': 'context-reviewed',
            'adjudicator_id': 'reviewer-c',
            'adjudicator_qualification': 'adjudicator',
            'adjudicated_label': label,
            'adjudication_note': ''
        }

    def _write(self, rows):
        fields = sorted(REQUIRED_COLUMNS | {'context', 'adjudication_note'})
        with self.path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_validates_structure_without_claiming_expert_correctness(self):
        self._write([
            self._row(
                'record-a', 'source-a', 'unique example one',
                'extremism_candidate'
            ),
            self._row(
                'record-b', 'source-b', 'unique example two', 'not_target'
            )
        ])

        report = validate_target_annotations(self.path)

        self.assertEqual(report['status'], 'validated_structure_only')
        self.assertEqual(report['records'], 2)
        self.assertEqual(report['distinct_source_groups'], 2)
        self.assertEqual(
            report['inter_annotator_agreement']['observed_agreement'],
            1.0
        )
        self.assertEqual(
            report['inter_annotator_agreement']['cohen_kappa'],
            1.0
        )
        self.assertIn('does not verify', report['disclaimer'])

    def test_reports_nominal_agreement_and_undefined_kappa(self):
        rows = [
            self._row(
                'record-a', 'source-a', 'unique example one',
                'extremism_candidate'
            ),
            self._row(
                'record-b', 'source-b', 'unique example two',
                'extremism_candidate'
            ),
            self._row(
                'record-c', 'source-c', 'unique example three', 'not_target'
            ),
            self._row(
                'record-d', 'source-d', 'unique example four', 'not_target'
            )
        ]
        rows[1]['annotator_2_label'] = 'not_target'
        rows[3]['annotator_2_label'] = 'extremism_candidate'
        self._write(rows)

        report = validate_target_annotations(self.path)

        agreement = report['inter_annotator_agreement']
        self.assertEqual(agreement['observed_agreement'], 0.5)
        self.assertEqual(agreement['cohen_kappa'], 0.0)
        self.assertEqual(
            agreement['confusion_matrix'],
            [
                [1, 0, 1, 0],
                [0, 0, 0, 0],
                [1, 0, 1, 0],
                [0, 0, 0, 0]
            ]
        )

        for row in rows:
            row['annotator_2_label'] = row['annotator_1_label']
            row['annotator_1_label'] = 'not_target'
            row['annotator_2_label'] = 'not_target'
        self._write(rows)
        agreement = validate_target_annotations(
            self.path
        )['inter_annotator_agreement']
        self.assertEqual(agreement['observed_agreement'], 1.0)
        self.assertIsNone(agreement['cohen_kappa'])

    def test_rejects_duplicate_text_and_same_annotator_twice(self):
        first = self._row(
            'record-a', 'source-a', 'same text', 'not_target'
        )
        duplicate = self._row(
            'record-b', 'source-b', '  SAME   TEXT  ', 'not_target'
        )
        self._write([first, duplicate])
        with self.assertRaisesRegex(ValueError, 'repeats a normalized text'):
            validate_target_annotations(self.path)

        duplicate['text'] = 'another unique text'
        duplicate['record_id'] = 'record-a'
        self._write([first, duplicate])
        with self.assertRaisesRegex(ValueError, 'repeats record_id'):
            validate_target_annotations(self.path)

        duplicate['record_id'] = 'record-b'
        duplicate['annotator_2_id'] = duplicate['annotator_1_id']
        self._write([first, duplicate])
        with self.assertRaisesRegex(ValueError, 'separate adjudicator'):
            validate_target_annotations(self.path)


if __name__ == '__main__':
    unittest.main()
