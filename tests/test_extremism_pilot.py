import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np

from extremism_pilot import (
    ExtremismPilotModel,
    clear_pilot_model_cache,
    load_pilot_model
)
from scripts.evaluate_extremism_pilot import (
    evaluate,
    read_independent_expert_test
)
from scripts.train_extremism_pilot import cross_validate_pilot


class FakePipeline:
    classes_ = np.array([0, 1])

    def __init__(self, unsafe_score=0.8):
        self.unsafe_score = unsafe_score

    def predict_proba(self, texts):
        return np.array([
            [1 - self.unsafe_score, self.unsafe_score]
            for _ in texts
        ])


class FixedScorePipeline:
    classes_ = np.array([0, 1])

    def fit(self, _texts, _labels):
        return self

    def predict_proba(self, texts):
        return np.array([[0.6, 0.4] for _ in texts])


class ExtremismPilotTests(unittest.TestCase):
    def setUp(self):
        clear_pilot_model_cache()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(clear_pilot_model_cache)

    def _write_model(self):
        model_dir = Path(self.directory.name) / 'model'
        model_dir.mkdir()
        model_path = model_dir / 'model.joblib'
        joblib.dump(FakePipeline(), model_path)
        metadata = {
            'status': 'experimental_pilot',
            'model_name': 'test pilot',
            'training_dataset': {
                'id': 'test benchmark',
                'source_group': 'benchmark'
            },
            'training_text_sha256': [],
            'independent_expert_test': {'status': 'not_run'},
            'validation': {'metrics': {'macro_f1_mean': 0.5}},
            'runtime': {
                'model_sha256': hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest()
            }
        }
        (model_dir / 'metadata.json').write_text(
            json.dumps(metadata),
            encoding='utf-8'
        )
        return model_dir

    def test_pilot_loader_requires_both_artifacts_and_emits_scoped_signal(self):
        self.assertIsNone(load_pilot_model(self.directory.name))

        model_dir = self._write_model()
        model = load_pilot_model(model_dir)

        self.assertEqual(model.predict('sample')['signal'], 'unsafe')
        self.assertEqual(model.predict('sample')['unsafe_score'], 0.8)
        self.assertIn('не является экспертной', model.predict('sample')['disclaimer'])

    def test_pilot_batch_prediction_matches_single_prediction(self):
        model = ExtremismPilotModel(
            FakePipeline(unsafe_score=0.8),
            {'validation': {'metrics': {'macro_f1_mean': 0.5}}}
        )

        predictions = model.predict_batch(['first', 'second'])

        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0], model.predict('first'))
        self.assertEqual(predictions[1], model.predict('second'))
        self.assertEqual(model.predict_batch([]), [])

    def test_pilot_abstains_on_borderline_scores(self):
        metadata = {
            'validation': {'metrics': {'macro_f1_mean': 0.5}}
        }
        cases = (
            (0.34, 'safe'),
            (0.35, 'uncertain'),
            (0.5, 'uncertain'),
            (0.649, 'uncertain'),
            (0.65, 'unsafe')
        )
        for score, expected_signal in cases:
            with self.subTest(score=score):
                model = ExtremismPilotModel(
                    FakePipeline(score),
                    metadata
                )
                self.assertEqual(
                    model.predict('sample')['signal'],
                    expected_signal
                )

    def test_external_test_requires_provenance_and_distinct_annotators(self):
        path = Path(self.directory.name) / 'test.csv'
        fields = [
            'record_id',
            'text',
            'source_group',
            'source_provenance',
            'reuse_basis',
            'annotator_1_id',
            'annotator_1_qualification',
            'annotator_1_label',
            'annotator_2_id',
            'annotator_2_qualification',
            'annotator_2_label',
            'adjudicator_id',
            'adjudicator_qualification',
            'adjudicated_label'
        ]
        with path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerow({
                'record_id': 'record-a',
                'text': 'new independent item',
                'source_group': 'new-source',
                'source_provenance': 'documented source',
                'reuse_basis': 'permission documented',
                'annotator_1_id': 'reviewer-a',
                'annotator_1_qualification': 'expert reviewer',
                'annotator_1_label': 'safe',
                'annotator_2_id': 'reviewer-a',
                'annotator_2_qualification': 'expert reviewer',
                'annotator_2_label': 'safe',
                'adjudicator_id': 'reviewer-c',
                'adjudicator_qualification': 'adjudicator',
                'adjudicated_label': 'safe'
            })

        with self.assertRaisesRegex(ValueError, 'two distinct annotators'):
            read_independent_expert_test(path)

    def test_external_test_rejects_reuse_of_training_source(self):
        model_dir = self._write_model()
        model = load_pilot_model(model_dir)
        path = Path(self.directory.name) / 'test.csv'
        fields = [
            'record_id',
            'text',
            'source_group',
            'source_provenance',
            'reuse_basis',
            'annotator_1_id',
            'annotator_1_qualification',
            'annotator_1_label',
            'annotator_2_id',
            'annotator_2_qualification',
            'annotator_2_label',
            'adjudicator_id',
            'adjudicator_qualification',
            'adjudicated_label'
        ]
        with path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerow({
                'record_id': 'record-a',
                'text': 'new text',
                'source_group': 'benchmark',
                'source_provenance': 'documented source',
                'reuse_basis': 'permission documented',
                'annotator_1_id': 'reviewer-a',
                'annotator_1_qualification': 'expert reviewer',
                'annotator_1_label': 'safe',
                'annotator_2_id': 'reviewer-b',
                'annotator_2_qualification': 'expert reviewer',
                'annotator_2_label': 'safe',
                'adjudicator_id': 'reviewer-c',
                'adjudicator_qualification': 'adjudicator',
                'adjudicated_label': 'safe'
            })

        with self.assertRaisesRegex(ValueError, 'training benchmark source'):
            evaluate(path, model=model)

    def test_external_test_reports_only_aggregated_metrics(self):
        model = SimpleNamespace(
            metadata={
                'model_name': 'test pilot',
                'training_dataset': {
                    'id': 'test benchmark',
                    'source_group': 'benchmark'
                },
                'training_text_sha256': [],
                'validation': {'metrics': {'macro_f1_mean': 0.5}}
            },
            predict=lambda _text: {
                'signal': 'unsafe',
                'unsafe_score': 0.8
            }
        )
        path = Path(self.directory.name) / 'test.csv'
        fields = [
            'record_id',
            'text',
            'source_group',
            'source_provenance',
            'reuse_basis',
            'annotator_1_id',
            'annotator_1_qualification',
            'annotator_1_label',
            'annotator_2_id',
            'annotator_2_qualification',
            'annotator_2_label',
            'adjudicator_id',
            'adjudicator_qualification',
            'adjudicated_label'
        ]
        with path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for record_id, text, source_group, label in (
                ('record-a', 'new external safe item', 'source-a', 'safe'),
                ('record-b', 'new external unsafe item', 'source-b', 'unsafe')
            ):
                writer.writerow({
                    'record_id': record_id,
                    'text': text,
                    'source_group': source_group,
                    'source_provenance': 'documented',
                    'reuse_basis': 'permission documented',
                    'annotator_1_id': 'reviewer-a',
                    'annotator_1_qualification': 'expert reviewer',
                    'annotator_1_label': label,
                    'annotator_2_id': 'reviewer-b',
                    'annotator_2_qualification': 'expert reviewer',
                    'annotator_2_label': label,
                    'adjudicator_id': 'reviewer-c',
                    'adjudicator_qualification': 'adjudicator',
                    'adjudicated_label': label
                })

        report = evaluate(path, model=model)

        self.assertEqual(report['test_records'], 2)
        self.assertEqual(report['distinct_source_groups'], 2)
        self.assertEqual(report['metrics']['selective_accuracy'], 0.5)
        self.assertEqual(report['metrics']['coverage'], 1.0)
        self.assertNotIn('text', report)

    def test_external_error_analysis_excludes_text_content(self):
        model = SimpleNamespace(
            metadata={
                'model_name': 'test pilot',
                'training_dataset': {
                    'id': 'test benchmark',
                    'source_group': 'benchmark'
                },
                'training_text_sha256': [],
                'validation': {'metrics': {'macro_f1_mean': 0.5}}
            },
            predict=lambda _text: {
                'signal': 'uncertain',
                'unsafe_score': 0.5
            }
        )
        path = Path(self.directory.name) / 'test.csv'
        fields = [
            'record_id',
            'text',
            'source_group',
            'source_provenance',
            'reuse_basis',
            'annotator_1_id',
            'annotator_1_qualification',
            'annotator_1_label',
            'annotator_2_id',
            'annotator_2_qualification',
            'annotator_2_label',
            'adjudicator_id',
            'adjudicator_qualification',
            'adjudicated_label'
        ]
        with path.open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for record_id, source_group, label, text in (
                ('record-a', 'source-a', 'safe', 'private safe text'),
                ('record-b', 'source-b', 'unsafe', 'private unsafe text')
            ):
                writer.writerow({
                    'record_id': record_id,
                    'text': text,
                    'source_group': source_group,
                    'source_provenance': 'documented',
                    'reuse_basis': 'permission documented',
                    'annotator_1_id': 'reviewer-a',
                    'annotator_1_qualification': 'expert reviewer',
                    'annotator_1_label': label,
                    'annotator_2_id': 'reviewer-b',
                    'annotator_2_qualification': 'expert reviewer',
                    'annotator_2_label': label,
                    'adjudicator_id': 'reviewer-c',
                    'adjudicator_qualification': 'adjudicator',
                    'adjudicated_label': label
                })

        report = evaluate(path, model=model)

        self.assertEqual(report['metrics']['coverage'], 0.0)
        self.assertEqual(report['metrics']['abstained_count'], 2)
        self.assertEqual(len(report['error_analysis']['cases_without_text']), 2)
        self.assertNotIn('private safe text', json.dumps(report))

    def test_threshold_diagnostics_show_recall_precision_tradeoff(self):
        report = cross_validate_pilot(
            [f'text-{index}' for index in range(8)],
            [0, 1] * 4,
            pipeline_factory=FixedScorePipeline
        )

        low_threshold = report['threshold_diagnostics']['0.35']
        default_threshold = report['threshold_diagnostics']['0.5']
        self.assertEqual(low_threshold['unsafe_recall_mean'], 1.0)
        self.assertEqual(low_threshold['unsafe_precision_mean'], 0.5)
        self.assertEqual(default_threshold['unsafe_recall_mean'], 0.0)
        self.assertEqual(
            report['abstention_band_diagnostics']['0.35-0.65'][
                'coverage_mean'
            ],
            0.0
        )
        self.assertEqual(
            report['abstention_band_diagnostics']['0.35-0.65'][
                'abstention_rate_mean'
            ],
            1.0
        )


if __name__ == '__main__':
    unittest.main()
