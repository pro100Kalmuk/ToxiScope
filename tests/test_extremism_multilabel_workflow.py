import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.extremism_multilabel_workflow import (
    ADJUDICATION_COLUMNS,
    BATCH_COLUMNS,
    MANIFEST_COLUMNS,
    POOL_COLUMNS,
    create_adjudication_batch,
    create_blind_batches,
    merge_adjudicated_annotations
)
from scripts.validate_extremism_multilabel_annotations import LABEL_CODES


class ExtremismMultilabelWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.pool_path = self.root / 'pool.csv'
        self.first_path = self.root / 'annotator-1.csv'
        self.second_path = self.root / 'annotator-2.csv'
        self.manifest_path = self.root / 'private-manifest.csv'
        self.adjudication_path = self.root / 'adjudication.csv'
        self.output_path = self.root / 'annotations.csv'
        self._write_csv(
            self.pool_path, POOL_COLUMNS, self._pool_rows()
        )

    @staticmethod
    def _write_csv(path, columns, rows):
        with Path(path).open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _labels(positive=False):
        labels = {
            label: (
                'not_applicable'
                if label == 'symbol_promotion'
                else 'negative'
            )
            for label in LABEL_CODES
        }
        if positive:
            labels['violence_call'] = 'positive'
        return json.dumps(labels)

    @classmethod
    def _pool_rows(cls):
        splits = (
            ['train'] * 4
            + ['validation'] * 2
            + ['test'] * 2
        )
        return [{
            'record_id': f'record-{index}',
            'source_group': f'source-{index}',
            'split': split,
            'modality': 'text',
            'text': f'unique sample text {index}',
            'context': 'minimal context',
            'source_provenance': f'approved source reference {index}',
            'reuse_basis': 'documented permission',
            'annotation_protocol_version': 'multilabel-draft-v1',
            'visual_evidence_ref': ''
        } for index, split in enumerate(splits, start=1)]

    def _create_blind_batches(self):
        return create_blind_batches(
            self.pool_path,
            self.first_path,
            self.second_path,
            self.manifest_path,
            confirm_approved_taxonomy=True,
            confirm_authorized_data=True
        )

    def _complete_batch(self, path, annotator_id):
        with path.open('r', encoding='utf-8', newline='') as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            positive = row['record_id'] == 'record-1'
            row['annotator_id'] = annotator_id
            row['annotator_qualification'] = 'expert reviewer'
            row['labels_json'] = self._labels(positive)
            row['spans_json'] = json.dumps(
                [{
                    'label': 'violence_call',
                    'start': 0,
                    'end': 6
                }] if positive else []
            )
            row['rationale_code'] = (
                'explicit-evidence' if positive else 'no-target-evidence'
            )
        self._write_csv(path, BATCH_COLUMNS, rows)

    def _prepare_adjudication(self):
        self._create_blind_batches()
        self._complete_batch(self.first_path, 'reviewer-a')
        self._complete_batch(self.second_path, 'reviewer-b')
        create_adjudication_batch(
            self.pool_path,
            self.first_path,
            self.second_path,
            self.adjudication_path,
            confirm_approved_taxonomy=True,
            confirm_authorized_data=True
        )
        with self.adjudication_path.open(
            'r', encoding='utf-8', newline=''
        ) as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            row['adjudicator_id'] = 'reviewer-c'
            row['adjudicator_qualification'] = 'separate adjudicator'
            row['adjudicated_labels_json'] = row[
                'annotator_1_labels_json'
            ]
            row['adjudicated_spans_json'] = row[
                'annotator_1_spans_json'
            ]
            row['fact_check_status'] = 'not_applicable'
            row['knowledge_status'] = 'not_assessed'
            row['visual_review_status'] = 'not_applicable'
        self._write_csv(
            self.adjudication_path,
            ADJUDICATION_COLUMNS,
            rows
        )

    def test_blind_packets_hide_source_metadata_and_keep_private_manifest(self):
        result = self._create_blind_batches()

        with self.first_path.open(
            'r', encoding='utf-8', newline=''
        ) as source:
            batch_fields = set(csv.DictReader(source).fieldnames or [])
        with self.manifest_path.open(
            'r', encoding='utf-8', newline=''
        ) as source:
            manifest_fields = set(csv.DictReader(source).fieldnames or [])

        self.assertEqual(result['records'], 8)
        self.assertNotIn('source_group', batch_fields)
        self.assertNotIn('source_provenance', batch_fields)
        self.assertIn('source_group', manifest_fields)
        self.assertIn('reuse_basis', manifest_fields)

    def test_requires_taxonomy_and_data_authorization(self):
        with self.assertRaisesRegex(ValueError, 'Supervisor-approved'):
            create_blind_batches(
                self.pool_path,
                self.first_path,
                self.second_path,
                self.manifest_path
            )

    def test_merges_two_blind_reviews_and_adjudication(self):
        self._prepare_adjudication()

        result = merge_adjudicated_annotations(
            self.pool_path,
            self.first_path,
            self.second_path,
            self.adjudication_path,
            self.output_path,
            confirm_approved_taxonomy=True,
            confirm_authorized_data=True
        )

        self.assertEqual(result['status'], 'validated_structure_only')
        self.assertEqual(result['records'], 8)
        self.assertEqual(result['source_groups'], 8)
        self.assertTrue(self.output_path.exists())

    def test_rejects_adjudication_packet_edits_without_writing_output(self):
        self._prepare_adjudication()
        with self.adjudication_path.open(
            'r', encoding='utf-8', newline=''
        ) as source:
            rows = list(csv.DictReader(source))
        rows[0]['text'] = 'altered text'
        self._write_csv(
            self.adjudication_path,
            ADJUDICATION_COLUMNS,
            rows
        )

        with self.assertRaisesRegex(ValueError, 'changed text'):
            merge_adjudicated_annotations(
                self.pool_path,
                self.first_path,
                self.second_path,
                self.adjudication_path,
                self.output_path,
                confirm_approved_taxonomy=True,
                confirm_authorized_data=True
            )

        self.assertFalse(self.output_path.exists())


if __name__ == '__main__':
    unittest.main()
