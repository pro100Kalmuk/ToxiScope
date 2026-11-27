import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib

from extremism_miws import (
    clear_miws_subtype_model_cache,
    load_miws_subtype_model
)
from scripts.train_extremism_miws_subtypes import (
    read_miws_rows,
    train_miws_subtype_model
)
from extremism_target import MIWS_SUBTYPE_LABELS


class FakePipeline:
    classes_ = list(MIWS_SUBTYPE_LABELS)

    def predict_proba(self, texts):
        return [[0.7, 0.2, 0.1] for _ in texts]

    def predict(self, texts):
        return [self.classes_[0] for _ in texts]


class ExtremismMiwsTests(unittest.TestCase):
    def setUp(self):
        clear_miws_subtype_model_cache()
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.addCleanup(clear_miws_subtype_model_cache)
        self.root = Path(self.temporary_directory.name)

    def _write_csv(self, path, rows):
        with Path(path).open(
            'w', encoding='utf-8', newline=''
        ) as output:
            writer = csv.DictWriter(
                output,
                fieldnames=('tweets', 'Labels')
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_reads_miws_labels_without_exporting_text_into_metadata(self):
        csv_path = self.root / 'miws.csv'
        rows = [
            {'tweets': f'Unique {label} example {index}', 'Labels': label}
            for label in ('Propaganda', 'Radicalization', 'Recruitment')
            for index in range(2)
        ]
        self._write_csv(csv_path, rows)

        parsed, counts = read_miws_rows(csv_path)

        self.assertEqual(len(parsed), 6)
        self.assertEqual(counts['records'], 6)
        self.assertEqual(
            counts['label_counts'],
            {
                'propaganda': 2,
                'radicalization': 2,
                'recruitment': 2
            }
        )

    def test_training_requires_rights_and_subtype_scope_confirmation(self):
        missing_csv = self.root / 'missing.csv'
        with self.assertRaisesRegex(ValueError, 'permission'):
            train_miws_subtype_model(
                missing_csv,
                source_reference='test source',
                reuse_basis='test basis'
            )
        with self.assertRaisesRegex(ValueError, 'subtype suggestions'):
            train_miws_subtype_model(
                missing_csv,
                source_reference='test source',
                reuse_basis='test basis',
                confirm_authorized_data=True
            )

    def test_model_artifacts_are_checksum_verified_and_keep_limitations(self):
        artifact_dir = self.root / 'artifacts'
        artifact_dir.mkdir()
        model_path = artifact_dir / 'model.joblib'
        joblib.dump(FakePipeline(), model_path)
        metadata = {
            'status': 'experimental_miws_subtype_classifier',
            'model_name': 'test MIWS model',
            'subtype_labels': list(MIWS_SUBTYPE_LABELS),
            'runtime': {
                'model_file': 'model.joblib',
                'model_sha256': hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest()
            }
        }
        (artifact_dir / 'metadata.json').write_text(
            json.dumps(metadata),
            encoding='utf-8'
        )

        model = load_miws_subtype_model(artifact_dir)
        prediction = model.predict('sample message')

        self.assertEqual(prediction['predicted_subtype'], 'propaganda')
        self.assertEqual(set(prediction['scores']), set(MIWS_SUBTYPE_LABELS))
        self.assertTrue(prediction['human_review_required'])

    def test_authorized_training_writes_model_without_copying_texts(self):
        csv_path = self.root / 'miws.csv'
        rows = [
            {
                'tweets': f'example text unique {label} number {index}',
                'Labels': label
            }
            for label in ('Propaganda', 'Radicalization', 'Recruitment')
            for index in range(3)
        ]
        self._write_csv(csv_path, rows)
        output_dir = self.root / 'trained'

        metadata = train_miws_subtype_model(
            csv_path,
            output_dir,
            source_reference='test-only fixture',
            reuse_basis='test-only',
            confirm_authorized_data=True,
            confirm_miws_subtype_mapping=True
        )

        self.assertEqual(metadata['training_data']['evaluation'], 'not_performed')
        self.assertFalse(
            metadata['training_data']['authorization_independently_verified']
        )
        self.assertNotIn(
            'example text',
            (output_dir / 'metadata.json').read_text(encoding='utf-8')
        )
        model = load_miws_subtype_model(output_dir)
        self.assertIn(
            model.predict('new candidate message')['predicted_subtype'],
            MIWS_SUBTYPE_LABELS
        )


if __name__ == '__main__':
    unittest.main()
