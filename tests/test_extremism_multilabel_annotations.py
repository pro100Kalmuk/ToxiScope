import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.validate_extremism_multilabel_annotations import (
    LABEL_CODES,
    REQUIRED_COLUMNS,
    validate_multilabel_annotations
)


class ExtremismMultilabelValidationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'annotations.csv'

    def _labels(self, overrides=None):
        labels = {
            label: (
                'not_applicable'
                if label == 'symbol_promotion'
                else 'negative'
            )
            for label in LABEL_CODES
        }
        labels.update(overrides or {})
        return json.dumps(labels)

    def _row(self, index, split, overrides=None, spans=None):
        label_map = json.loads(self._labels(overrides))
        spans_json = json.dumps(spans or [])
        return {
            'record_id': f'record-{index}',
            'source_group': f'source-{index}',
            'split': split,
            'modality': 'text',
            'text': f'unique sample text {index}',
            'context': '',
            'source_provenance': 'source reference',
            'reuse_basis': 'documented permission',
            'annotation_protocol_version': 'multilabel-draft-v1',
            'annotator_1_id': 'reviewer-a',
            'annotator_1_qualification': 'expert reviewer',
            'annotator_1_labels_json': json.dumps(label_map),
            'annotator_1_spans_json': spans_json,
            'annotator_1_rationale_code': 'context-reviewed',
            'annotator_2_id': 'reviewer-b',
            'annotator_2_qualification': 'expert reviewer',
            'annotator_2_labels_json': json.dumps(label_map),
            'annotator_2_spans_json': spans_json,
            'annotator_2_rationale_code': 'context-reviewed',
            'adjudicator_id': 'reviewer-c',
            'adjudicator_qualification': 'adjudicator',
            'adjudicated_labels_json': json.dumps(label_map),
            'adjudicated_spans_json': spans_json,
            'adjudication_note': '',
            'fact_check_status': 'not_applicable',
            'knowledge_status': 'not_assessed',
            'fact_check_evidence_ref': '',
            'knowledge_evidence_ref': '',
            'visual_review_status': 'not_applicable',
            'visual_evidence_ref': ''
        }

    def _valid_rows(self):
        positive = {
            'violence_call': 'positive'
        }
        evidence = [{
            'label': 'violence_call',
            'start': 0,
            'end': 6
        }]
        rows = [
            self._row(
                1, 'train', positive, evidence
            )
        ]
        rows.extend(
            self._row(index, 'train')
            for index in range(2, 5)
        )
        rows.extend(
            self._row(index, 'validation')
            for index in range(5, 7)
        )
        rows.extend(
            self._row(index, 'test')
            for index in range(7, 9)
        )
        return rows

    def _write(self, rows):
        with self.path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(
                output,
                fieldnames=sorted(REQUIRED_COLUMNS)
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_validates_multilabel_records_and_reports_source_splits(self):
        self._write(self._valid_rows())

        report = validate_multilabel_annotations(self.path)

        self.assertEqual(report['status'], 'validated_structure_only')
        self.assertEqual(report['records'], 8)
        self.assertEqual(report['distinct_source_groups'], 8)
        self.assertEqual(
            report['source_groups_by_split'],
            {'test': 2, 'train': 4, 'validation': 2}
        )
        self.assertIn('does not verify', report['disclaimer'])

    def test_refuses_to_treat_empty_template_as_a_dataset(self):
        self._write([])

        with self.assertRaisesRegex(ValueError, 'header only'):
            validate_multilabel_annotations(self.path)

    def test_checked_in_template_matches_validator_schema(self):
        template_path = (
            Path(__file__).resolve().parents[1]
            / 'docs'
            / 'coursework'
            / 'extremism_multilabel_annotation_template.csv'
        )
        with template_path.open(
            'r', encoding='utf-8-sig', newline=''
        ) as source:
            reader = csv.DictReader(source)
            self.assertEqual(set(reader.fieldnames or []), REQUIRED_COLUMNS)
            self.assertEqual(list(reader), [])

    def test_rejects_source_group_leakage_across_splits(self):
        rows = self._valid_rows()
        rows[4]['source_group'] = rows[0]['source_group']
        self._write(rows)

        with self.assertRaisesRegex(ValueError, 'leaks source_group'):
            validate_multilabel_annotations(self.path)

    def test_rejects_positive_labels_without_valid_spans(self):
        rows = self._valid_rows()
        rows[0]['annotator_1_spans_json'] = '[]'
        self._write(rows)

        with self.assertRaisesRegex(ValueError, 'lacks evidence spans'):
            validate_multilabel_annotations(self.path)

    def test_rejects_unverified_symbol_promotion(self):
        rows = self._valid_rows()
        labels = json.loads(rows[0]['annotator_1_labels_json'])
        labels['symbol_promotion'] = 'positive'
        rows[0]['annotator_1_labels_json'] = json.dumps(labels)
        rows[0]['annotator_1_spans_json'] = json.dumps([{
            'label': 'violence_call',
            'start': 0,
            'end': 6
        }, {
            'label': 'symbol_promotion',
            'start': 0,
            'end': 6
        }])
        self._write(rows)

        with self.assertRaisesRegex(
            ValueError, 'cannot mark symbol_promotion positive'
        ):
            validate_multilabel_annotations(self.path)

    def test_accepts_symbol_promotion_with_verified_visual_evidence(self):
        rows = self._valid_rows()
        rows[0]['modality'] = 'ocr_verified'
        rows[0]['visual_review_status'] = 'verified'
        rows[0]['visual_evidence_ref'] = 'approved visual evidence reference'
        for labels_field, spans_field in (
            ('annotator_1_labels_json', 'annotator_1_spans_json'),
            ('annotator_2_labels_json', 'annotator_2_spans_json'),
            ('adjudicated_labels_json', 'adjudicated_spans_json')
        ):
            labels = json.loads(rows[0][labels_field])
            labels['symbol_promotion'] = 'positive'
            rows[0][labels_field] = json.dumps(labels)
            spans = json.loads(rows[0][spans_field])
            spans.append({
                'label': 'symbol_promotion',
                'start': 0,
                'end': 6
            })
            rows[0][spans_field] = json.dumps(spans)
        self._write(rows)

        report = validate_multilabel_annotations(self.path)

        self.assertEqual(report['records'], 8)

    def test_rejects_false_accusation_without_external_evidence(self):
        rows = self._valid_rows()
        for field in (
            'annotator_1_labels_json',
            'annotator_2_labels_json',
            'adjudicated_labels_json'
        ):
            labels = json.loads(rows[0][field])
            labels['official_false_accusation'] = 'positive'
            rows[0][field] = json.dumps(labels)
        for field in (
            'annotator_1_spans_json',
            'annotator_2_spans_json',
            'adjudicated_spans_json'
        ):
            spans = json.loads(rows[0][field])
            spans.append({
                'label': 'official_false_accusation',
                'start': 0,
                'end': 6
            })
            rows[0][field] = json.dumps(spans)
        self._write(rows)

        with self.assertRaisesRegex(ValueError, 'verified falsity'):
            validate_multilabel_annotations(self.path)


if __name__ == '__main__':
    unittest.main()
