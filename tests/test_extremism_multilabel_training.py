import csv
import json
import tempfile
import unittest
from pathlib import Path

from extremism_multilabel import load_multilabel_model
from scripts.extremism_multilabel_workflow import (
    ANNOTATION_OUTPUT_COLUMNS
)
from scripts.train_extremism_multilabel_model import (
    _metrics,
    train_multilabel_classifier
)
from scripts.validate_extremism_multilabel_annotations import (
    validate_multilabel_annotations
)


TEXT_LABELS = (
    'violence_call',
    'terrorism_support',
    'group_hate_incitement',
    'supremacy_inferiority',
    'rights_obstruction_call'
)


def _annotation_row(source_index, split, example_index, state):
    text = (
        f'{state} message example {source_index} {split} '
        f'variant {example_index}'
    )
    label_states = {
        label: state for label in TEXT_LABELS
    }
    label_states['symbol_promotion'] = 'not_applicable'
    label_states['official_false_accusation'] = 'uncertain'
    spans = [
        {'label': label, 'start': 0, 'end': 1}
        for label in TEXT_LABELS
        if state == 'positive'
    ]
    payload = json.dumps(label_states)
    span_payload = json.dumps(spans)
    return {
        'record_id': f'{split}-{source_index}-{example_index}',
        'source_group': f'{split}-source-{source_index}',
        'split': split,
        'modality': 'text',
        'text': text,
        'context': '',
        'source_provenance': 'authorized research test fixture',
        'reuse_basis': 'test-only',
        'annotation_protocol_version': 'test-v1',
        'annotator_1_id': 'annotator-a',
        'annotator_1_qualification': 'test qualification',
        'annotator_1_labels_json': payload,
        'annotator_1_spans_json': span_payload,
        'annotator_1_rationale_code': 'test-fixture',
        'annotator_2_id': 'annotator-b',
        'annotator_2_qualification': 'test qualification',
        'annotator_2_labels_json': payload,
        'annotator_2_spans_json': span_payload,
        'annotator_2_rationale_code': 'test-fixture',
        'adjudicator_id': 'adjudicator-c',
        'adjudicator_qualification': 'test qualification',
        'adjudicated_labels_json': payload,
        'adjudicated_spans_json': span_payload,
        'adjudication_note': 'test fixture',
        'fact_check_status': 'not_applicable',
        'knowledge_status': 'not_assessed',
        'fact_check_evidence_ref': '',
        'knowledge_evidence_ref': '',
        'visual_review_status': 'not_applicable',
        'visual_evidence_ref': ''
    }


def _write_annotation_fixture(path):
    rows = []
    for split in ('train', 'validation', 'test'):
        for source_index in range(4):
            for example_index, state in enumerate(('positive', 'negative')):
                rows.append(_annotation_row(
                    source_index,
                    split,
                    example_index,
                    state
                ))
    with path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(
            output,
            fieldnames=ANNOTATION_OUTPUT_COLUMNS
        )
        writer.writeheader()
        writer.writerows(rows)


class ExtremismMultilabelTrainingTests(unittest.TestCase):
    def test_metrics_include_imbalance_and_calibration_diagnostics(self):
        metrics = _metrics(
            [1, 1, 0, 0],
            [0.9, 0.8, 0.2, 0.1],
            threshold=0.5
        )

        self.assertEqual(metrics['balanced_accuracy'], 1.0)
        self.assertEqual(metrics['average_precision'], 1.0)
        self.assertEqual(metrics['brier_score'], 0.025)
        self.assertEqual(
            metrics['expected_calibration_error_10_bins'], 0.15
        )
        self.assertEqual(metrics['confusion_matrix'], [[2, 0], [0, 2]])

    def test_single_class_source_slice_marks_rank_metrics_unavailable(self):
        metrics = _metrics([1, 1], [0.7, 0.9], threshold=0.5)

        self.assertIsNone(metrics['balanced_accuracy'])
        self.assertIsNone(metrics['average_precision'])
        self.assertEqual(metrics['positive_records'], 2)

    def test_training_saves_source_held_out_models_and_explicit_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation_path = root / 'annotations.csv'
            output_dir = root / 'model'
            _write_annotation_fixture(annotation_path)

            validation = validate_multilabel_annotations(annotation_path)
            self.assertEqual(validation['records'], 24)

            metadata = train_multilabel_classifier(
                annotation_path,
                output_dir,
                confirm_approved_taxonomy=True,
                confirm_authorized_data=True
            )

            self.assertEqual(set(metadata['trained_labels']), set(TEXT_LABELS))
            self.assertIn('symbol_promotion', metadata['untrained_labels'])
            self.assertIn(
                'official_false_accusation',
                metadata['untrained_labels']
            )
            self.assertFalse(
                metadata['validation']['test_used_for_selection']
            )
            test_evaluation = metadata['source_held_out_test']
            self.assertEqual(
                test_evaluation['summary']['labels_evaluated'],
                len(TEXT_LABELS)
            )
            self.assertIn(
                'expected_calibration_error_10_bins',
                test_evaluation['metrics_by_label'][TEXT_LABELS[0]]
            )
            self.assertEqual(
                len(test_evaluation['metrics_by_source_group'][TEXT_LABELS[0]]),
                4
            )
            self.assertTrue((output_dir / 'model.joblib').is_file())
            self.assertTrue((output_dir / 'metadata.json').is_file())

            model = load_multilabel_model(output_dir)
            prediction = model.predict('positive message sample')
            self.assertLessEqual(
                set(prediction['predicted_labels']),
                set(TEXT_LABELS)
            )
            self.assertEqual(
                prediction['labels']['symbol_promotion']['status'],
                'not_modeled'
            )
            self.assertTrue(prediction['human_review_required'])

    def test_approval_gates_precede_annotation_file_access(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_csv = Path(directory) / 'missing.csv'
            with self.assertRaisesRegex(ValueError, 'Supervisor-approved'):
                train_multilabel_classifier(missing_csv)
            with self.assertRaisesRegex(ValueError, 'Authorized collection'):
                train_multilabel_classifier(
                    missing_csv,
                    confirm_approved_taxonomy=True
                )


if __name__ == '__main__':
    unittest.main()
