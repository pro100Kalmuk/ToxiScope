import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from extremism_target import clear_target_model_cache, load_target_model
from scripts.train_synthetic_extremism import (
    TARGET_LABELS,
    generate_synthetic_rows,
    split_by_template,
    train_synthetic_classifier
)


class SyntheticExtremismTrainingTests(unittest.TestCase):
    def setUp(self):
        clear_target_model_cache()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(clear_target_model_cache)
        self.root = Path(self.directory.name)

    def test_generated_examples_have_binary_labels_and_template_groups(self):
        rows = generate_synthetic_rows()

        self.assertGreaterEqual(len(rows), 2000)
        lexicon_rows = [
            row for row in rows
            if row['source_group'].startswith('lexicon_term_')
        ]
        self.assertGreaterEqual(len(lexicon_rows), 1980)
        self.assertEqual(
            {row['label'] for row in rows},
            set(TARGET_LABELS)
        )
        self.assertEqual({row['target'] for row in rows}, {0, 1})
        self.assertTrue(all(
            row['target'] == int(row['label'] == 'extremism_candidate')
            for row in rows
        ))
        self.assertTrue(all('adjudicated_label' not in row for row in rows))
        self.assertEqual(
            len({row['text'].casefold() for row in rows}),
            len(rows)
        )
        self.assertTrue(all(row['synthetic'] == 'true' for row in rows))

    def test_template_split_keeps_template_groups_disjoint(self):
        rows = generate_synthetic_rows()

        splits, groups = split_by_template(rows)

        self.assertTrue(set(groups['train']).isdisjoint(groups['validation']))
        self.assertTrue(set(groups['train']).isdisjoint(groups['test']))
        self.assertTrue(
            set(groups['validation']).isdisjoint(groups['test'])
        )
        for split_rows in splits.values():
            self.assertEqual(
                {row['label'] for row in split_rows},
                set(TARGET_LABELS)
            )

    def test_training_requires_synthetic_scope_confirmation(self):
        with self.assertRaisesRegex(ValueError, 'synthetic phrase-pattern'):
            train_synthetic_classifier(
                dataset_path=self.root / 'phrases.csv',
                output_dir=self.root / 'model'
            )

    def test_training_writes_verified_artifact_and_explicit_limitations(self):
        dataset_path = self.root / 'phrases.csv'
        output_dir = self.root / 'model'

        metadata = train_synthetic_classifier(
            dataset_path=dataset_path,
            output_dir=output_dir,
            confirm_synthetic_data=True
        )

        with dataset_path.open(encoding='utf-8', newline='') as source:
            rows = list(csv.DictReader(source))
        manifest_path = self.root / 'phrases_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertGreaterEqual(len(rows), 2000)
        self.assertEqual(
            manifest['generation']['source_texts_scraped'],
            False
        )
        self.assertTrue(
            metadata['training_data']['source_texts_scraped'] is False
        )
        self.assertTrue(
            metadata['training_data']['expert_adjudication'] is False
        )
        self.assertEqual(
            metadata['source_held_out_test']['metrics']['records'],
            sum(
                row['source_group'] in metadata['split_policy'][
                    'template_groups'
                ]['test']
                for row in rows
            )
        )

        model = load_target_model(artifact_dir=output_dir)
        self.assertEqual(
            model.metadata['scope'],
            'synthetic_phrase_patterns_for_human_review'
        )
        self.assertEqual(
            model.metadata['runtime']['model_sha256'],
            hashlib.sha256(
                (output_dir / 'model.joblib').read_bytes()
            ).hexdigest()
        )
        self.assertTrue(
            model.predict(
                'В публикации одобряется идея радикальной идеологии; '
                'критика этого направления представляется недопустимой.'
            )['human_review_required']
        )


if __name__ == '__main__':
    unittest.main()
