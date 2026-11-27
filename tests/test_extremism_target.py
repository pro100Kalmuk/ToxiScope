import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from scipy.sparse import csr_matrix

from extremism_target import (
    TARGET_LABELS,
    assess_author_stance,
    assess_review_lexicon,
    clear_target_model_cache,
    load_review_lexicon,
    load_target_model
)
from scripts.train_extremism_target_benchmark import benchmark_target_label


class FakePipeline:
    classes_ = [
        'extremism_candidate',
        'not_target',
        'terrorism_candidate'
    ]

    def predict_proba(self, texts):
        return [
            [0.72, 0.18, 0.10]
            for _ in texts
        ]


class IncompletePipeline:
    classes_ = ['not_target']

    def predict_proba(self, texts):
        return [[1.0] for _ in texts]


class TerrorismPipeline(FakePipeline):
    def predict_proba(self, texts):
        return [
            [0.1, 0.2, 0.7]
            for _ in texts
        ]


class BinaryPipeline:
    classes_ = ['extremism_candidate', 'not_target']

    def predict_proba(self, texts):
        return [[0.8, 0.2] for _ in texts]


class NegativeBinaryPipeline(BinaryPipeline):
    def predict_proba(self, texts):
        return [[0.2, 0.8] for _ in texts]


class FakeVectorizer:
    def get_feature_names_out(self):
        return ['weak cue', 'candidate phrase', 'negative cue']

    def transform(self, texts):
        return csr_matrix([[1.0, 0.5, 1.0] for _ in texts])


class FakeLinearClassifier:
    classes_ = ['extremism_candidate', 'not_target']
    coef_ = csr_matrix([[-2.0, -1.0, 3.0]])


class ExplainableBinaryPipeline(BinaryPipeline):
    named_steps = {
        'tfidf': FakeVectorizer(),
        'classifier': FakeLinearClassifier()
    }


class ExtremismTargetModelTests(unittest.TestCase):
    def setUp(self):
        clear_target_model_cache()
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.addCleanup(clear_target_model_cache)
        self.directory = Path(self.temporary_directory.name)

    def write_model_artifacts(
        self,
        pipeline=None,
        checksum=None,
        target_labels=None,
        scope=None,
        decision_thresholds=None
    ):
        model_path = self.directory / 'model.joblib'
        joblib.dump(pipeline or FakePipeline(), model_path)
        metadata = {
            'status': 'experimental_target_classifier',
            'model_name': 'test target model',
            'target_labels': list(target_labels or TARGET_LABELS),
            'runtime': {
                'model_file': 'model.joblib',
                'model_sha256': checksum or hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest()
            }
        }
        if scope:
            metadata['scope'] = scope
        if decision_thresholds:
            metadata['decision_thresholds'] = decision_thresholds
        (self.directory / 'metadata.json').write_text(
            json.dumps(metadata),
            encoding='utf-8'
        )

    def test_missing_artifacts_mean_model_is_not_trained(self):
        self.assertIsNone(load_target_model(self.directory))

    def test_benchmark_model_requires_explicit_opt_in(self):
        self.write_model_artifacts(
            BinaryPipeline(),
            target_labels=('extremism_candidate', 'not_target'),
            scope='benchmark_extremism_category_unsafe_vs_other'
        )
        expert_directory = self.directory / 'expert'

        with (
            patch('extremism_target.DEFAULT_TARGET_DIR', expert_directory),
            patch('extremism_target.DEFAULT_BENCHMARK_DIR', self.directory)
        ):
            self.assertIsNone(load_target_model())
            benchmark_model = load_target_model(allow_benchmark=True)

        self.assertIsNotNone(benchmark_model)
        self.assertEqual(
            benchmark_model.metadata['scope'],
            'benchmark_extremism_category_unsafe_vs_other'
        )

    def test_synthetic_model_requires_explicit_opt_in(self):
        synthetic_directory = self.directory / 'synthetic'
        synthetic_directory.mkdir()
        model_path = synthetic_directory / 'model.joblib'
        joblib.dump(BinaryPipeline(), model_path)
        metadata = {
            'status': 'experimental_target_classifier',
            'model_name': 'synthetic test model',
            'target_labels': [
                'extremism_candidate',
                'not_target'
            ],
            'runtime': {
                'model_file': 'model.joblib',
                'model_sha256': hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest()
            }
        }
        (synthetic_directory / 'metadata.json').write_text(
            json.dumps(metadata),
            encoding='utf-8'
        )
        expert_directory = self.directory / 'expert'
        benchmark_directory = self.directory / 'benchmark'

        with (
            patch('extremism_target.DEFAULT_TARGET_DIR', expert_directory),
            patch(
                'extremism_target.DEFAULT_SYNTHETIC_DIR',
                synthetic_directory
            ),
            patch(
                'extremism_target.DEFAULT_BENCHMARK_DIR',
                benchmark_directory
            )
        ):
            self.assertIsNone(load_target_model())
            synthetic_model = load_target_model(allow_synthetic=True)

        self.assertIsNotNone(synthetic_model)
        self.assertEqual(
            synthetic_model.metadata['model_name'],
            'synthetic test model'
        )

    def test_partial_artifacts_are_rejected(self):
        (self.directory / 'model.joblib').write_text('incomplete')

        with self.assertRaisesRegex(ValueError, 'неполные'):
            load_target_model(self.directory)

    def test_target_model_predicts_labels_and_class_scores(self):
        self.write_model_artifacts()

        model = load_target_model(self.directory)
        predictions = model.predict_batch(['first', 'second'])

        self.assertEqual(len(predictions), 2)
        self.assertEqual(
            predictions[0]['predicted_label'],
            'extremism_candidate'
        )
        self.assertEqual(
            predictions[0]['scores']['terrorism_candidate'],
            0.1
        )
        self.assertEqual(
            predictions[0]['aggregate_class'],
            {
                'label': 'extremist_related_candidate',
                'candidate': True,
                'source_label': 'extremism_candidate'
            }
        )
        self.assertTrue(predictions[0]['human_review_required'])

    def test_terrorism_candidate_maps_to_aggregate_class(self):
        self.write_model_artifacts(pipeline=TerrorismPipeline())

        model = load_target_model(self.directory)
        prediction = model.predict('candidate text')

        self.assertEqual(
            prediction['predicted_label'],
            'terrorism_candidate'
        )
        self.assertEqual(
            prediction['aggregate_class']['label'],
            'extremist_related_candidate'
        )
        self.assertTrue(prediction['aggregate_class']['candidate'])

    def test_binary_benchmark_model_uses_only_supported_labels(self):
        self.write_model_artifacts(
            BinaryPipeline(),
            target_labels=('extremism_candidate', 'not_target'),
            scope='benchmark_extremism_category_unsafe_vs_other'
        )

        model = load_target_model(self.directory)
        prediction = model.predict_batch(['candidate text'])[0]

        self.assertEqual(
            prediction['predicted_label'],
            'extremism_candidate'
        )
        self.assertEqual(
            set(prediction['scores']),
            {'extremism_candidate', 'not_target'}
        )
        self.assertEqual(
            prediction['scope'],
            'benchmark_extremism_category_unsafe_vs_other'
        )
        self.assertTrue(prediction['human_review_required'])

    def test_author_stance_distinguishes_promotion_defense_and_reporting(self):
        promotes = assess_author_stance(
            'Автор поддерживает радикальную идеологию.'
        )
        defends = assess_author_stance(
            'Исследователь защищает права меньшинств и осуждает насилие.'
        )
        reports = assess_author_stance(
            'Журналист сообщает о цитате радикального лидера.'
        )
        negated = assess_author_stance(
            'Я не поддерживаю экстремистские организации.'
        )

        self.assertEqual(promotes['label'], 'promotes')
        self.assertEqual(defends['label'], 'opposes_or_defends')
        self.assertEqual(reports['label'], 'reports_or_quotes')
        self.assertEqual(negated['label'], 'opposes_or_defends')

    def test_author_stance_is_attached_to_target_prediction(self):
        self.write_model_artifacts(
            BinaryPipeline(),
            target_labels=('extremism_candidate', 'not_target')
        )
        model = load_target_model(self.directory)
        prediction = model.predict(
            'Журналист сообщает о задержании и не поддерживает взгляды.'
        )

        self.assertEqual(
            prediction['author_stance']['label'],
            'opposes_or_defends'
        )

    def test_review_lexicon_requires_topic_and_endorsement_cues(self):
        topic_only = assess_review_lexicon(
            'В статье исследуют экстремизм.'
        )
        candidate = assess_review_lexicon(
            'Автор поддерживает радикальную идеологию.'
        )

        self.assertFalse(topic_only['candidate_signal'])
        self.assertEqual(topic_only['context_matches'], ['исследуют'])
        self.assertTrue(candidate['candidate_signal'])
        self.assertEqual(candidate['topic_matches'], [
            'радикальную идеологию'
        ])
        self.assertEqual(candidate['endorsement_matches'], ['поддерживает'])
        self.assertTrue(candidate['human_review_required'])
        self.assertFalse(candidate['affects_model_prediction'])

    def test_lexicon_context_is_reported_without_overriding_model_label(self):
        self.write_model_artifacts(
            NegativeBinaryPipeline(),
            target_labels=('extremism_candidate', 'not_target')
        )
        model = load_target_model(self.directory)
        prediction = model.predict(
            'Автор поддерживает радикальную идеологию, '
            'а исследователь анализирует это сообщение.'
        )

        self.assertEqual(prediction['predicted_label'], 'not_target')
        self.assertEqual(
            prediction['lexicon_signal']['context_matches'],
            ['исследователь', 'анализирует']
        )
        self.assertFalse(prediction['lexicon_signal']['candidate_signal'])

    def test_invalid_review_lexicon_expression_is_rejected(self):
        lexicon_path = self.directory / 'invalid-lexicon.json'
        lexicon_path.write_text(
            json.dumps({
                'schema_version': 1,
                'groups': {
                    'topic': ['('],
                    'endorsement': [],
                    'context': []
                },
                'disclaimer': 'Тест'
            }),
            encoding='utf-8'
        )

        with self.assertRaisesRegex(ValueError, 'неверное выражение'):
            load_review_lexicon(lexicon_path)

    def test_binary_benchmark_model_applies_validated_decision_threshold(self):
        self.write_model_artifacts(
            BinaryPipeline(),
            target_labels=('extremism_candidate', 'not_target'),
            decision_thresholds={'extremism_candidate': 0.9}
        )

        model = load_target_model(self.directory)
        prediction = model.predict_batch(['candidate text'])[0]

        self.assertEqual(prediction['predicted_label'], 'not_target')
        self.assertEqual(prediction['decision_threshold'], 0.9)

    def test_candidate_prediction_includes_positive_linear_evidence_terms(self):
        self.write_model_artifacts(
            ExplainableBinaryPipeline(),
            target_labels=('extremism_candidate', 'not_target'),
            scope='benchmark_extremism_category_unsafe_vs_other'
        )

        model = load_target_model(self.directory)
        prediction = model.predict_batch(['candidate message'])[0]

        self.assertEqual(
            [item['term'] for item in prediction['evidence_terms']],
            ['weak cue', 'candidate phrase']
        )
        self.assertGreater(
            prediction['evidence_terms'][0]['contribution'],
            prediction['evidence_terms'][1]['contribution']
        )

    def test_incomplete_class_set_is_rejected(self):
        self.write_model_artifacts(IncompletePipeline())

        with self.assertRaises(ValueError):
            load_target_model(self.directory)

    def test_checksum_mismatch_is_rejected(self):
        self.write_model_artifacts(checksum='0' * 64)

        with self.assertRaisesRegex(ValueError, 'Контрольная сумма'):
            load_target_model(self.directory)

    def test_predict_requires_nonempty_text_list(self):
        self.write_model_artifacts()
        model = load_target_model(self.directory)

        with self.assertRaises(TypeError):
            model.predict_batch('not a list')
        with self.assertRaises(ValueError):
            model.predict_batch([''])

    def test_benchmark_mapping_keeps_extremism_and_safety_labels_separate(self):
        self.assertEqual(
            benchmark_target_label('extremism', '1'),
            'extremism_candidate'
        )
        self.assertEqual(
            benchmark_target_label('extremism', '0'),
            'not_target'
        )
        self.assertEqual(
            benchmark_target_label('violence', '1'),
            'not_target'
        )
        with self.assertRaises(ValueError):
            benchmark_target_label('unknown', '1')


if __name__ == '__main__':
    unittest.main()
