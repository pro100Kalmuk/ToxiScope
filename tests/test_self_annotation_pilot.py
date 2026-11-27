import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_self_annotation_pilot import (
    REQUIRED_COLUMNS,
    evaluate_self_annotation_pilot
)


class FakeModel:
    def __init__(self, predictions, name):
        self.predictions = predictions
        self.metadata = {
            'model_name': name,
            'scope': 'test-only',
            'decision_thresholds': {'extremism_candidate': 0.5}
        }

    def predict_batch(self, texts):
        return [
            {'predicted_label': label}
            for label in self.predictions[:len(texts)]
        ]


class SelfAnnotationPilotTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.csv_path = Path(self.directory.name) / 'pilot.csv'
        self.rows = [
            {
                'record_id': 'record-1',
                'source_group': 'channel-a',
                'text': 'sample positive',
                'context': '',
                'source_provenance': 'private source reference',
                'reuse_basis': 'authorized research copy',
                'annotation_protocol_version': 'self-pilot-v1',
                'annotator_id': 'student-1',
                'target_label': 'extremism_candidate',
                'stance': 'supports_or_promotes',
                'rationale_code': 'explicit_support',
                'confidence': 'medium'
            },
            {
                'record_id': 'record-2',
                'source_group': 'channel-b',
                'text': 'sample counter-speech',
                'context': 'minimal context',
                'source_provenance': 'private source reference',
                'reuse_basis': 'authorized research copy',
                'annotation_protocol_version': 'self-pilot-v1',
                'annotator_id': 'student-1',
                'target_label': 'not_target',
                'stance': 'opposes_or_reports',
                'rationale_code': 'condemnation_or_counter_speech',
                'confidence': 'high'
            },
            {
                'record_id': 'record-3',
                'source_group': 'channel-b',
                'text': 'sample uncertain',
                'context': '',
                'source_provenance': 'private source reference',
                'reuse_basis': 'authorized research copy',
                'annotation_protocol_version': 'self-pilot-v1',
                'annotator_id': 'student-1',
                'target_label': 'uncertain',
                'stance': 'uncertain',
                'rationale_code': 'insufficient_context',
                'confidence': 'low'
            }
        ]
        self._write_rows(self.rows)

    def _write_rows(self, rows):
        with self.csv_path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_evaluates_both_candidates_and_excludes_uncertain(self):
        report = evaluate_self_annotation_pilot(
            self.csv_path,
            {
                'benchmark': FakeModel(
                    ['extremism_candidate', 'extremism_candidate',
                     'not_target'],
                    'benchmark fixture'
                ),
                'synthetic': FakeModel(
                    ['extremism_candidate', 'not_target',
                     'extremism_candidate'],
                    'synthetic fixture'
                )
            }
        )

        self.assertEqual(report['records'], 3)
        self.assertEqual(report['evaluated_records'], 2)
        self.assertEqual(report['excluded_uncertain_records'], 1)
        self.assertFalse(report['independent_expert_test'])
        self.assertFalse(report['model_artifacts_modified'])
        self.assertIn(
            'terrorism_candidate is merged',
            report['target_mapping']['limitation']
        )
        self.assertEqual(
            report['models']['benchmark']['metrics']['confusion_matrix'],
            [[0, 1], [0, 1]]
        )
        self.assertEqual(
            report['models']['benchmark']['metrics']['precision'],
            0.5
        )
        self.assertEqual(
            report['models']['synthetic']['predicted_counts_by_stance']
            ['opposes_or_reports']['not_target'],
            1
        )
        rendered = json.dumps(report, ensure_ascii=False)
        self.assertNotIn('sample positive', rendered)
        self.assertNotIn('sample counter-speech', rendered)
        self.assertNotIn('sample uncertain', rendered)

    def test_template_header_matches_validator(self):
        template = (
            Path(__file__).resolve().parents[1]
            / 'docs'
            / 'coursework'
            / 'extremism_self_annotation_pilot_template.csv'
        )
        with template.open('r', encoding='utf-8-sig', newline='') as source:
            header = next(csv.reader(source))
        self.assertEqual(set(header), REQUIRED_COLUMNS)

    def test_rejects_duplicate_normalized_text(self):
        duplicate = dict(self.rows[1])
        duplicate['record_id'] = 'record-4'
        duplicate['text'] = '  SAMPLE   COUNTER-SPEECH '
        rows = [self.rows[1], duplicate]
        self._write_rows(rows)

        with self.assertRaisesRegex(ValueError, 'repeats normalized text'):
            evaluate_self_annotation_pilot(
                self.csv_path,
                {'benchmark': FakeModel(
                    ['not_target', 'not_target'],
                    'benchmark fixture'
                )}
            )

    def test_rejects_unrecognized_target_label(self):
        rows = [dict(self.rows[0])]
        rows[0]['target_label'] = 'maybe'
        self._write_rows(rows)

        with self.assertRaisesRegex(ValueError, 'invalid target_label'):
            evaluate_self_annotation_pilot(
                self.csv_path,
                {'benchmark': FakeModel(
                    ['not_target'],
                    'benchmark fixture'
                )}
            )


if __name__ == '__main__':
    unittest.main()
