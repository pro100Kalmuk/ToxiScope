import csv
import json
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from openpyxl import load_workbook
import torch

from app import ToxicAnalyzerApp
from analyser import Analyser
from expanded_model import ExpandedToxicClassifier
from report_export import ReportExporter, spreadsheet_safe_value
from sentiment_analyzer import SentimentAnalyzer


class AnalysisTests(unittest.TestCase):
    def test_message_display_inserts_chat_as_one_tagged_batch(self):
        app = ToxicAnalyzerApp.__new__(ToxicAnalyzerApp)
        app.text_widget = Mock()
        app.message_positions = {}
        app.confidence_threshold = 0.5
        app.analyser = SimpleNamespace(
            messages=[{'sender': 'Alice', 'text': 'Hello'}],
            preds=['Оскорбление'],
            probas=[np.array([0.1, 0.9])],
            sentiments=[{'sentiment': 'позитивный', 'confidence': 0.95}]
        )

        app._display_messages()

        app.text_widget.insert.assert_called_once()
        insert_args = app.text_widget.insert.call_args.args
        self.assertGreater(len(insert_args), 3)
        tagged_segments = insert_args[1:]
        self.assertEqual(len(tagged_segments) % 2, 0)
        self.assertEqual(tagged_segments[0], "➖" * 50 + "\n")
        self.assertEqual(tagged_segments[1], ("bold",))
        displayed_text = ''.join(tagged_segments[::2])
        self.assertIn("👤 АВТОР: Alice\n💬 ТЕКСТ: Hello\n", displayed_text)
        self.assertIn(("toxic",), tagged_segments)
        self.assertIn(("positive",), tagged_segments)
        self.assertEqual(app.message_positions[0], "1.0 + 0 chars")

    def test_analyser_uses_available_cuda_device_for_both_models(self):
        with (
            patch('analyser.torch.cuda.is_available', return_value=True),
            patch('analyser.ExpandedToxicClassifier') as toxicity_model,
            patch('analyser.SentimentAnalyzer') as sentiment_model
        ):
            analyser = Analyser('model')

        self.assertEqual(analyser.device, torch.device('cuda'))
        self.assertEqual(toxicity_model.call_args.args[1], torch.device('cuda'))
        self.assertEqual(
            sentiment_model.call_args.kwargs['device'],
            torch.device('cuda')
        )

    def test_classifier_uses_rumodernbert_candidate_by_default(self):
        fake_model = Mock()
        fake_model.config.id2label = {0: 'non-toxic', 1: 'insult'}
        fake_model.config.num_labels = 2
        fake_model.config.problem_type = 'multi_label_classification'

        with TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            candidate_path = (
                cache_dir / 'candidates' / 'rumodernbert_small_russian'
            )
            candidate_path.mkdir(parents=True)

            with (
                patch('expanded_model.resolve_model_source') as resolve_source,
                patch('expanded_model.AutoTokenizer.from_pretrained', return_value=Mock()),
                patch('expanded_model.load_sequence_classification_model',
                      return_value=fake_model) as load_model
            ):
                resolve_source.return_value = str(cache_dir / 'cached-model')
                ExpandedToxicClassifier(cache_dir)

        resolve_source.assert_called_once_with(
            str(candidate_path),
            os.path.abspath(cache_dir),
            local_files_only=True
        )
        load_model.assert_called_once_with(
            str(cache_dir / 'cached-model'),
            local_files_only=True
        )

    def test_classifier_prefers_explicit_active_model_over_candidate(self):
        fake_model = Mock()
        fake_model.config.id2label = {0: 'non-toxic', 1: 'insult'}
        fake_model.config.num_labels = 2
        fake_model.config.problem_type = 'multi_label_classification'

        with TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            active_path = cache_dir / 'active_toxicity_model'
            active_path.mkdir()
            (cache_dir / 'candidates' / 'rumodernbert_small_russian').mkdir(
                parents=True
            )

            with (
                patch('expanded_model.resolve_model_source') as resolve_source,
                patch('expanded_model.AutoTokenizer.from_pretrained', return_value=Mock()),
                patch('expanded_model.load_sequence_classification_model',
                      return_value=fake_model)
            ):
                resolve_source.return_value = str(active_path)
                ExpandedToxicClassifier(cache_dir)

        resolve_source.assert_called_once_with(
            str(active_path),
            os.path.abspath(cache_dir),
            local_files_only=True
        )

    def test_classifier_uses_rubert_when_candidate_is_missing(self):
        fake_model = Mock()
        fake_model.config.id2label = {0: 'non-toxic', 1: 'insult'}
        fake_model.config.num_labels = 2
        fake_model.config.problem_type = 'multi_label_classification'

        with TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            with (
                patch('expanded_model.resolve_model_source') as resolve_source,
                patch('expanded_model.AutoTokenizer.from_pretrained', return_value=Mock()),
                patch('expanded_model.load_sequence_classification_model',
                      return_value=fake_model)
            ):
                resolve_source.return_value = str(cache_dir / 'cached-model')
                ExpandedToxicClassifier(cache_dir)

        resolve_source.assert_called_once_with(
            'cointegrated/rubert-tiny-toxicity',
            os.path.abspath(cache_dir),
            local_files_only=True
        )

    def test_analysis_stats_count_processed_non_toxic_messages(self):
        analyser = Analyser.__new__(Analyser)
        analyser.messages = [
            {'text': 'ordinary message'},
            {'text': '   '},
            {'text': 'another ordinary message'}
        ]
        analyser.preds = ['Не токсичность', 'Не токсичность', 'Не токсичность']
        analyser.probas = np.array([
            [0.9, 0.1],
            [0.0, 0.0],
            [0.8, 0.2]
        ])
        analyser.sentiments = []
        analyser.last_analysis_time = None

        analyser._collect_analysis_stats(time.time())

        self.assertEqual(analyser.analysis_stats['total_messages'], 3)
        self.assertEqual(analyser.analysis_stats['processed_messages'], 2)

    def test_classification_uses_one_model_pass(self):
        class FakeClassifier:
            labels = ['Не токсичность', 'Токсичность']

            def __init__(self):
                self.calls = 0

            def text2toxicity_batch(self, texts, batch_size):
                self.calls += 1
                return np.array([[0.2, 0.8], [0.9, 0.1]])

            def text2toxicity_class_batch(self, texts, batch_size):
                raise AssertionError("Predictions should be derived from probabilities")

        analyser = Analyser.__new__(Analyser)
        analyser.model = FakeClassifier()
        analyser.messages = [{'text': 'toxic'}, {'text': 'clean'}]
        analyser.batch_size = 2
        analyser.preds = []
        analyser.probas = []

        self.assertTrue(analyser._classify_messages())
        self.assertEqual(analyser.model.calls, 1)
        self.assertEqual(analyser.preds, ['Токсичность', 'Не токсичность'])

    def test_analysis_length_sorts_model_batches_and_restores_message_order(self):
        long_text = 'this is a much longer message'
        short_text = 'short'

        class FakeClassifier:
            labels = ['Не токсичность', 'Оскорбление']

            def __init__(self):
                self.received_texts = None

            def text2toxicity_batch(self, texts, batch_size):
                self.received_texts = texts
                return np.array([
                    [0.9, 0.1] if text == short_text else [0.1, 0.9]
                    for text in texts
                ])

        analyser = Analyser.__new__(Analyser)
        analyser.model = FakeClassifier()
        analyser.messages = [{'text': long_text}, {'text': short_text}]
        analyser.batch_size = 8
        analyser.preds = []
        analyser.probas = []

        self.assertTrue(analyser._classify_messages())
        self.assertEqual(analyser.model.received_texts, [short_text, long_text])
        self.assertEqual(analyser.preds, ['Оскорбление', 'Не токсичность'])
        np.testing.assert_array_equal(
            analyser.probas,
            np.array([[0.1, 0.9], [0.9, 0.1]])
        )

    def test_sentiment_batch_order_is_restored_after_length_sort(self):
        long_text = 'this is a much longer message'
        short_text = 'short'

        class FakeClassifier:
            labels = ['Не токсичность', 'Оскорбление']

            def text2toxicity_batch(self, texts, batch_size):
                return np.array([[0.9, 0.1] for _ in texts])

        analyser = Analyser.__new__(Analyser)
        analyser.model = FakeClassifier()
        analyser.messages = []
        analyser.preds = []
        analyser.probas = []
        analyser.sentiments = []
        analyser.analysis_stats = {}
        analyser.device = 'cpu'
        analyser.batch_size = 16
        analyser.last_analysis_time = None
        analyser.sentiment_analyzer = Mock()
        analyser.sentiment_analyzer.analyze_batch.return_value = [
            {'sentiment': 'позитивный', 'confidence': 0.9},
            {'sentiment': 'негативный', 'confidence': 0.9}
        ]

        with patch('analyser.parse', return_value=[
            {'text': long_text},
            {'text': short_text}
        ]):
            self.assertTrue(analyser.explore('unused.html'))

        analyser.sentiment_analyzer.analyze_batch.assert_called_once_with(
            [short_text, long_text], 16
        )
        self.assertEqual(
            analyser.sentiments,
            [
                {'sentiment': 'негативный', 'confidence': 0.9},
                {'sentiment': 'позитивный', 'confidence': 0.9}
            ]
        )

    def test_sentiment_analysis_batches_texts(self):
        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)
        analyzer.confidence_threshold = 0.6
        analyzer.pipeline = Mock(return_value=[
            {'label': 'negative', 'score': 0.9},
            {'label': 'positive', 'score': 0.8}
        ])

        results = analyzer.analyze_batch(['first', 'second'], batch_size=2)

        analyzer.pipeline.assert_called_once_with(
            ['first', 'second'],
            batch_size=2,
            truncation=True,
            max_length=512
        )
        self.assertEqual(
            results,
            [
                {'sentiment': 'негативный', 'confidence': 0.9},
                {'sentiment': 'позитивный', 'confidence': 0.8}
            ]
        )

    def test_sentiment_batch_size_must_be_positive(self):
        analyzer = SentimentAnalyzer.__new__(SentimentAnalyzer)
        analyzer.pipeline = Mock()

        with self.assertRaises(ValueError):
            analyzer.analyze_batch(['text'], batch_size=0)

    def test_html_export_escapes_message_content(self):
        app = ToxicAnalyzerApp.__new__(ToxicAnalyzerApp)
        app.analyser = SimpleNamespace(
            messages=[{
                'sender': '<img src=x onerror=alert(1)>',
                'text': '<script>alert("x")</script>',
                'timestamp': '2026-01-01'
            }],
            preds=['Не токсичность'],
            probas=[np.array([0.9, 0.1])],
            sentiments=[{'sentiment': 'нейтральный', 'confidence': 0.9}]
        )
        app.confidence_threshold = 0.5

        with TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / 'report.html'
            ReportExporter(app.analyser, app.confidence_threshold).export_html(
                str(output_path)
            )
            report = output_path.read_text(encoding='utf-8')

        self.assertIn('&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;', report)
        self.assertNotIn('<script>alert("x")</script>', report)
        self.assertIn('&lt;img src=x onerror=alert(1)&gt;', report)

    def test_spreadsheet_values_cannot_start_formulas(self):
        self.assertEqual(
            spreadsheet_safe_value(' =HYPERLINK("https://example.test")'),
            '\' =HYPERLINK("https://example.test")'
        )
        self.assertEqual(spreadsheet_safe_value('ordinary text'), 'ordinary text')

    def test_csv_and_excel_exports_neutralize_formula_cells(self):
        analyser = SimpleNamespace(
            messages=[{
                'sender': 'sender',
                'text': '=HYPERLINK("https://example.test")',
                'timestamp': '2026-01-01'
            }],
            preds=['Токсичность'],
            probas=[np.array([0.1, 0.9])],
            sentiments=[],
            model=SimpleNamespace(labels=['Не токсичность', 'Токсичность'])
        )
        exporter = ReportExporter(analyser, 0.5)

        with TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / 'report.csv'
            xlsx_path = Path(temp_dir) / 'report.xlsx'
            exporter.export_csv(str(csv_path))
            exporter.export_excel(str(xlsx_path))

            with csv_path.open(encoding='utf-8', newline='') as csv_file:
                rows = csv.reader(csv_file)
                next(rows)
                csv_row = next(rows)[1]
            workbook = load_workbook(xlsx_path, read_only=True)
            try:
                xlsx_cell = workbook.active['B2'].value
            finally:
                workbook.close()

        self.assertEqual(csv_row, '\'=HYPERLINK("https://example.test")')
        self.assertEqual(xlsx_cell, '\'=HYPERLINK("https://example.test")')

    def test_json_export_includes_results_and_class_probabilities(self):
        analyser = SimpleNamespace(
            messages=[{'sender': 'sender', 'text': 'message', 'timestamp': ''}],
            preds=['Токсичность'],
            probas=[np.array([0.1, 0.9])],
            sentiments=[{'sentiment': 'негативный', 'confidence': 0.8}],
            model=SimpleNamespace(labels=['Не токсичность', 'Токсичность'])
        )

        with TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / 'report.json'
            ReportExporter(analyser, 0.5).export(str(output_path))
            report = json.loads(output_path.read_text(encoding='utf-8'))

        self.assertEqual(report['messages'][0]['effective'], 'Токсичность')
        self.assertEqual(report['messages'][0]['probs']['Токсичность'], 0.9)
        self.assertEqual(report['messages'][0]['sentiment'], 'негативный')

    def test_analyser_csv_export_neutralizes_message_formulas(self):
        analyser = Analyser.__new__(Analyser)
        analyser.messages = [{
            'sender': 'sender',
            'text': '=1+1',
            'timestamp': ''
        }]
        analyser.preds = ['Токсичность']
        analyser.probas = [np.array([0.1, 0.9])]
        analyser.sentiments = []
        analyser.model = SimpleNamespace(labels=['Не токсичность', 'Токсичность'])

        with TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / 'analysis.csv'
            self.assertTrue(analyser.export_analysis_data(output_path, format='csv'))
            with output_path.open(encoding='utf-8', newline='') as csv_file:
                rows = csv.reader(csv_file)
                next(rows)
                row = next(rows)

        self.assertEqual(row[2], "'=1+1")

    def test_local_toxicity_model_maps_labels_and_classifies(self):
        project_dir = Path(__file__).resolve().parents[1]
        model = ExpandedToxicClassifier(project_dir / 'model')

        probabilities = model.text2toxicity_batch(
            ['Ты полный идиот, твои советы бесполезны'],
            batch_size=1
        )

        self.assertEqual(probabilities.shape, (1, len(model.labels)))
        self.assertTrue(np.isfinite(probabilities).all())
        insult_index = model.labels.index('Оскорбление')
        self.assertGreater(float(probabilities[0, insult_index]), 0.5)


if __name__ == '__main__':
    unittest.main()
