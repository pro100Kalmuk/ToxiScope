import csv
import tempfile
import unittest
from pathlib import Path

from scripts.target_annotation_workflow import (
    BATCH_COLUMNS,
    create_blind_batches,
    merge_blind_annotations
)


class TargetAnnotationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.pool_path = root / 'pool.csv'
        self.batch_1_path = root / 'annotator-1.csv'
        self.batch_2_path = root / 'annotator-2.csv'
        self.manifest_path = root / 'private-manifest.csv'
        self.adjudication_path = root / 'adjudication.csv'
        self.output_path = root / 'merged.csv'
        self._write_pool()

    def _write_pool(self):
        fields = [
            'record_id',
            'source_group',
            'text',
            'context',
            'source_provenance',
            'reuse_basis',
            'annotation_protocol_version'
        ]
        with self.pool_path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for record_id, source_group, text in (
                ('record-a', 'source-a', 'fixture alpha'),
                ('record-b', 'source-a', 'fixture beta'),
                ('record-c', 'source-b', 'fixture gamma')
            ):
                writer.writerow({
                    'record_id': record_id,
                    'source_group': source_group,
                    'text': text,
                    'context': '',
                    'source_provenance': 'documented fixture provenance',
                    'reuse_basis': 'fixture permission record',
                    'annotation_protocol_version': 'draft-v1'
                })

    def _fill_batch(self, path, annotator_id, labels):
        with path.open('r', encoding='utf-8', newline='') as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            row['annotator_id'] = annotator_id
            row['annotator_qualification'] = 'fixture qualification'
            row['label'] = labels[row['record_id']]
            row['rationale_code'] = 'fixture rationale'
        with path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=BATCH_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    def test_blind_batches_merge_only_after_separate_adjudication(self):
        result = create_blind_batches(
            self.pool_path,
            self.batch_1_path,
            self.batch_2_path,
            self.manifest_path,
            confirm_approved_taxonomy=True,
            confirm_authorized_data=True
        )
        self.assertEqual(result['records'], 3)
        with self.batch_1_path.open('r', encoding='utf-8', newline='') as source:
            first_rows = list(csv.DictReader(source))
        with self.batch_2_path.open('r', encoding='utf-8', newline='') as source:
            second_rows = list(csv.DictReader(source))
        self.assertTrue(all(not row['label'] for row in first_rows))
        self.assertEqual(
            {row['record_id'] for row in first_rows},
            {row['record_id'] for row in second_rows}
        )
        with self.manifest_path.open(
            encoding='utf-8',
            newline=''
        ) as source:
            manifest_columns = set(next(csv.reader(source)))
        self.assertNotIn('text', manifest_columns)

        labels_1 = {
            'record-a': 'extremism_candidate',
            'record-b': 'not_target',
            'record-c': 'terrorism_candidate'
        }
        labels_2 = {
            'record-a': 'not_target',
            'record-b': 'not_target',
            'record-c': 'terrorism_candidate'
        }
        self._fill_batch(self.batch_1_path, 'reviewer-1', labels_1)
        self._fill_batch(self.batch_2_path, 'reviewer-2', labels_2)
        adjudicated = {
            'record-a': 'uncertain',
            'record-b': 'not_target',
            'record-c': 'terrorism_candidate'
        }
        with self.adjudication_path.open(
            'w', encoding='utf-8', newline=''
        ) as output:
            fields = [
                'record_id',
                'adjudicator_id',
                'adjudicator_qualification',
                'adjudicated_label',
                'adjudication_note'
            ]
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for record_id, label in adjudicated.items():
                writer.writerow({
                    'record_id': record_id,
                    'adjudicator_id': 'reviewer-3',
                    'adjudicator_qualification': 'fixture adjudicator',
                    'adjudicated_label': label,
                    'adjudication_note': ''
                })

        merged = merge_blind_annotations(
            self.pool_path,
            self.batch_1_path,
            self.batch_2_path,
            self.adjudication_path,
            self.output_path,
            confirm_approved_taxonomy=True,
            confirm_authorized_data=True
        )

        self.assertEqual(merged['records'], 3)
        self.assertEqual(merged['annotator_disagreements'], 1)
        self.assertEqual(merged['adjudicated_label_counts']['uncertain'], 1)
        self.assertIn('inter_annotator_agreement', merged)

    def test_create_refuses_to_overwrite_candidate_pool(self):
        with self.assertRaisesRegex(ValueError, 'candidate pool'):
            create_blind_batches(
                self.pool_path,
                self.pool_path,
                self.batch_2_path,
                self.manifest_path,
                confirm_approved_taxonomy=True,
                confirm_authorized_data=True
            )


if __name__ == '__main__':
    unittest.main()
