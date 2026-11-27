import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.report_label_support import build_label_support_report


class LabelSupportReportTests(unittest.TestCase):
    def test_counts_unknown_and_source_support_without_treating_unknown_as_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / 'manifest.json'
            dataset_path = root / 'dataset.csv'
            manifest_path.write_text(json.dumps({
                'label_columns': ['toxicity', 'threat'],
                'unknown_label_value': -1
            }), encoding='utf-8')
            with dataset_path.open(
                'w', encoding='utf-8', newline=''
            ) as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=['text', 'source', 'toxicity', 'threat']
                )
                writer.writeheader()
                writer.writerows([
                    {
                        'text': 'one',
                        'source': 'source-a',
                        'toxicity': '1',
                        'threat': '0'
                    },
                    {
                        'text': 'two',
                        'source': 'source-a',
                        'toxicity': '0',
                        'threat': '-1'
                    },
                    {
                        'text': 'three',
                        'source': 'source-b',
                        'toxicity': '-1',
                        'threat': '1'
                    }
                ])

            report = build_label_support_report(
                dataset_path, manifest_path
            )

        self.assertEqual(report['records'], 3)
        self.assertEqual(report['labels']['toxicity']['positive'], 1)
        self.assertEqual(report['labels']['toxicity']['negative'], 1)
        self.assertEqual(report['labels']['toxicity']['unknown'], 1)
        self.assertEqual(
            report['labels']['threat']['by_source']['source-a']['unknown'],
            1
        )
        self.assertEqual(
            report['labels']['threat']['positive_rate_among_known'], 0.5
        )

    def test_invalid_label_value_fails_with_row_and_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / 'manifest.json'
            dataset_path = root / 'dataset.csv'
            manifest_path.write_text(json.dumps({
                'label_columns': ['threat'],
                'unknown_label_value': -1
            }), encoding='utf-8')
            dataset_path.write_text(
                'source,threat\nsource-a,maybe\n', encoding='utf-8'
            )

            with self.assertRaisesRegex(
                ValueError, 'row 2.*threat'
            ):
                build_label_support_report(dataset_path, manifest_path)


if __name__ == '__main__':
    unittest.main()
