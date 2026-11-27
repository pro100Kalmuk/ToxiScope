from io import BytesIO
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from reportlab.pdfgen import canvas

from parse import ChatParser, parse, parse_with_stats


class ChatParserTests(unittest.TestCase):
    def test_review_csv_is_parsed_as_messages_with_example_metadata(self):
        csv_text = (
            'sample_id,text,example_type,expert_review_suggested\n'
            'synthetic_01,"Автор одобряет радикальную идеологию.",'
            'descriptive_candidate,true\n'
            'synthetic_02,"Журналист сообщает о задержании.",'
            'news_or_research_context,false\n'
            'synthetic_03,"",descriptive_candidate,true\n'
        )
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'example_messages_extremism_review.csv'
            path.write_text(csv_text, encoding='utf-8-sig')
            parser = ChatParser()
            messages = parser.parse_telegram_export(path)

        self.assertEqual(len(messages), 2)
        self.assertEqual(
            messages[0]['text'],
            'Автор одобряет радикальную идеологию.'
        )
        self.assertEqual(messages[0]['metadata']['type'], 'csv_review_examples')
        self.assertEqual(messages[0]['metadata']['sample_id'], 'synthetic_01')
        self.assertEqual(
            messages[0]['metadata']['example_type'],
            'descriptive_candidate'
        )
        self.assertEqual(
            messages[1]['metadata']['example_type'],
            'news_or_research_context'
        )
        self.assertEqual(parser.get_parsing_stats()['rejected'], 1)

    def test_csv_requires_text_column(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'messages.csv'
            path.write_text(
                'sample_id,body\nrow-1,"Нет названия text"\n',
                encoding='utf-8'
            )
            parser = ChatParser()
            messages = parser.parse_telegram_export(path)

        self.assertEqual(messages, [])
        self.assertEqual(
            parser.get_parsing_stats()['issues'][0]['code'],
            'csv_missing_text_column'
        )

    def test_timestamp_preserves_export_date_and_timezone(self):
        parser = ChatParser()

        self.assertEqual(
            parser._parse_timestamp('20.07.2024 22:15:55 UTC+03:00'),
            '2024-07-20T22:15:55+03:00'
        )
        self.assertEqual(
            parser._parse_timestamp('2024-07-20 22:15:00'),
            '2024-07-20T22:15:00'
        )

    def test_text_cleaning_preserves_emoji_and_unicode_punctuation(self):
        parser = ChatParser()

        self.assertEqual(
            parser.clean_text('Привет 👋 — тест\nи пробелы'),
            'Привет 👋 — тест и пробелы'
        )

    def test_duplicate_text_with_distinct_ids_is_preserved(self):
        parser = ChatParser()
        messages = [
            {'sender': 'А', 'text': 'повтор', 'metadata': {'id': 'message1'}},
            {'sender': 'А', 'text': 'повтор', 'metadata': {'id': 'message2'}},
            {'sender': 'А', 'text': 'повтор', 'metadata': {}},
            {'sender': 'А', 'text': 'повтор', 'metadata': {}}
        ]

        self.assertEqual(parser._remove_duplicates(messages), messages)
        self.assertEqual(parser.duplicate_count, 0)

        messages.append(
            {'sender': 'Б', 'text': 'другая копия', 'metadata': {'id': 'message1'}}
        )
        self.assertEqual(len(parser._remove_duplicates(messages)), 4)
        self.assertEqual(parser.duplicate_count, 1)

    def test_html_parsing_keeps_repeated_messages_and_source_timestamp(self):
        html = """<!doctype html><html><body>
        <div class="message default clearfix" id="message1">
          <div class="from_name">А</div>
          <div class="text">Привет 👋</div>
          <div class="pull_right date details" title="20.07.2024 22:15:55 UTC+03:00">22:15</div>
        </div>
        <div class="message default clearfix" id="message2">
          <div class="from_name">А</div>
          <div class="text">Привет 👋</div>
          <div class="pull_right date details" title="20.07.2024 22:16:55 UTC+03:00">22:16</div>
        </div>
        </body></html>"""
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'messages.html'
            path.write_text(html, encoding='utf-8')
            parser = ChatParser()

            messages = parser.parse_telegram_export(path)

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]['text'], 'Привет 👋')
        self.assertEqual(messages[0]['timestamp'], '2024-07-20T22:15:55+03:00')
        self.assertEqual(parser.get_parsing_stats()['total_processed'], 2)

    def test_json_export_counts_rejected_messages(self):
        data = {
            'messages': [
                {
                    'id': 1,
                    'from': 'А',
                    'date': '2024-07-20T22:15:55',
                    'text': ['Привет ', {'type': 'bold', 'text': '👋'}]
                },
                {'id': 2, 'from': 'А', 'text': '   '},
                None
            ]
        }
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'messages.json'
            path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            parser = ChatParser()

            messages = parser.parse_telegram_export(path)

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]['text'], 'Привет 👋')
        self.assertEqual(parser.get_parsing_stats()['total_processed'], 3)
        self.assertEqual(parser.get_parsing_stats()['rejected'], 1)
        self.assertEqual(parser.get_parsing_stats()['errors'], 1)

    def test_bom_json_and_nested_text_entities_are_supported(self):
        data = {
            'messages': [{
                'id': 5,
                'from': 'А',
                'text': [
                    'Привет',
                    {'type': 'bold', 'text': ' 👋'},
                    [{'text': '!' }]
                ]
            }]
        }
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'messages.json'
            path.write_text(
                '\ufeff' + json.dumps(data, ensure_ascii=False),
                encoding='utf-8'
            )

            messages, stats = parse_with_stats(path)

        self.assertEqual(messages[0]['text'], 'Привет 👋!')
        self.assertEqual(stats['files_processed'], 1)
        self.assertEqual(stats['errors'], 0)

    def test_parser_report_analyzes_saved_samples_and_warns_about_missing_rows(self):
        data = {
            'export_time': '2026-11-12T09:00:00',
            'parsing_stats': {'total_messages': 100},
            'messages_metadata': {'total_messages': 100},
            'sample_messages': [{
                'sender': 'Канал',
                'text': 'sample only',
                'original_text': 'sample only',
                'timestamp': '2026-11-12T09:00:00',
                'metadata': {'id': 'post-1'},
                'language': 'english'
            }]
        }
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'parsing_report.json'
            path.write_text(json.dumps(data), encoding='utf-8')

            messages, stats = parse_with_stats(path)

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]['text'], 'sample only')
        self.assertEqual(messages[0]['sender'], 'Канал')
        self.assertEqual(
            messages[0]['metadata']['type'],
            'parsing_report_sample'
        )
        self.assertEqual(
            messages[0]['metadata']['source_report_total_messages'],
            100
        )
        self.assertEqual(stats['total_messages'], 1)
        self.assertEqual(stats['total_processed'], 1)
        self.assertEqual(stats['errors'], 0)
        self.assertEqual(stats['warnings'], 1)
        self.assertEqual(
            stats['issues'][0]['code'],
            'partial_parsing_report'
        )
        self.assertIn('1 примеров из 100', stats['issues'][0]['detail'])
        self.assertIn('все сообщения', stats['issues'][0]['detail'])

    def test_parser_report_without_samples_explains_how_to_continue(self):
        data = {
            'parsing_stats': {'total_messages': 100},
            'messages_metadata': {'total_messages': 100}
        }
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'parsing_report.json'
            path.write_text(json.dumps(data), encoding='utf-8')

            messages, stats = parse_with_stats(path)

        self.assertEqual(messages, [])
        self.assertEqual(stats['errors'], 1)
        self.assertEqual(
            stats['issues'][0]['code'],
            'analysis_report_without_samples'
        )
        self.assertIn('папку экспорта', stats['issues'][0]['detail'])

    def test_txt_is_split_into_model_sized_chunks_without_losing_text(self):
        source_text = ' '.join(f'слово{i}' for i in range(160))
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'document.txt'
            path.write_text(source_text, encoding='utf-8')

            messages, stats = parse_with_stats(path)

        self.assertGreater(len(messages), 1)
        self.assertTrue(all(
            len(message['text']) <= ChatParser.DOCUMENT_CHUNK_CHARACTERS
            for message in messages
        ))
        self.assertEqual(
            ' '.join(message['text'] for message in messages),
            source_text
        )
        self.assertEqual(messages[0]['sender'], 'document')
        self.assertEqual(messages[0]['metadata']['type'], 'document')
        self.assertEqual(messages[0]['metadata']['source_file'], 'document.txt')
        self.assertEqual(stats['files_processed'], 1)
        self.assertEqual(stats['errors'], 0)

    def test_txt_falls_back_to_windows_1251(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'legacy.txt'
            path.write_bytes('Текст документа'.encode('cp1251'))

            messages, stats = parse_with_stats(path)

        self.assertEqual(messages[0]['text'], 'Текст документа')
        self.assertEqual(stats['warnings'], 1)
        self.assertEqual(stats['issues'][0]['code'], 'legacy_text_encoding')

    def test_docx_extracts_paragraphs_and_table_cells(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'document.docx'
            document = Document()
            document.add_paragraph('Текст абзаца документа')
            table = document.add_table(rows=1, cols=2)
            table.cell(0, 0).text = 'Первая ячейка'
            table.cell(0, 1).text = 'Вторая ячейка'
            document.save(path)

            messages, stats = parse_with_stats(path)

        combined_text = ' '.join(message['text'] for message in messages)
        self.assertIn('Текст абзаца документа', combined_text)
        self.assertIn('Первая ячейка', combined_text)
        self.assertIn('Вторая ячейка', combined_text)
        self.assertTrue(all(
            message['metadata']['type'] == 'document'
            for message in messages
        ))
        self.assertEqual(stats['errors'], 0)

    def test_pdf_extracts_text_and_records_page_number(self):
        pdf_bytes = BytesIO()
        pdf = canvas.Canvas(pdf_bytes)
        pdf.drawString(72, 720, 'PDF document text extraction')
        pdf.showPage()
        pdf.save()

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'document.pdf'
            path.write_bytes(pdf_bytes.getvalue())

            messages, stats = parse_with_stats(path)

        self.assertEqual(len(messages), 1)
        self.assertIn('PDF document text extraction', messages[0]['text'])
        self.assertEqual(messages[0]['metadata']['page'], 1)
        self.assertEqual(stats['errors'], 0)

    def test_pdf_without_text_layer_reports_ocr_limitation(self):
        pdf_bytes = BytesIO()
        pdf = canvas.Canvas(pdf_bytes)
        pdf.showPage()
        pdf.save()

        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'scanned.pdf'
            path.write_bytes(pdf_bytes.getvalue())

            messages, stats = parse_with_stats(path)

        self.assertEqual(messages, [])
        self.assertEqual(stats['warnings'], 1)
        self.assertEqual(stats['issues'][0]['code'], 'no_document_text')
        self.assertIn('OCR', stats['issues'][0]['detail'])

    def test_document_folder_processes_txt_docx_and_pdf(self):
        pdf_bytes = BytesIO()
        pdf = canvas.Canvas(pdf_bytes)
        pdf.drawString(72, 720, 'PDF folder content')
        pdf.save()

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / 'notes.txt').write_text('TXT folder content', encoding='utf-8')
            document = Document()
            document.add_paragraph('DOCX folder content')
            document.save(root / 'report.docx')
            (root / 'scan.pdf').write_bytes(pdf_bytes.getvalue())

            messages, stats = parse_with_stats(root)

        combined_text = ' '.join(message['text'] for message in messages)
        self.assertIn('TXT folder content', combined_text)
        self.assertIn('DOCX folder content', combined_text)
        self.assertIn('PDF folder content', combined_text)
        self.assertEqual(stats['files_processed'], 3)
        self.assertEqual(stats['errors'], 0)

    def test_telegram_folder_parses_standard_result_json_export(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / 'telegram-export'
            root.mkdir()
            (root / 'result.json').write_text(
                json.dumps({
                    'messages': [{
                        'id': 42,
                        'from': 'Канал',
                        'text': 'Сообщение из Telegram JSON'
                    }]
                }, ensure_ascii=False),
                encoding='utf-8'
            )

            messages, stats = parse_with_stats(root)

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]['text'], 'Сообщение из Telegram JSON')
        self.assertEqual(stats['files_processed'], 1)
        self.assertEqual(stats['errors'], 0)

    def test_folder_parses_multiple_parsing_report_json_files(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for index in range(4):
                sample_text = f'Сообщение из отчёта {index + 1}'
                report = {
                    'parsing_stats': {'total_messages': 1},
                    'messages_metadata': {'total_messages': 1},
                    'sample_messages': [{
                        'sender': 'Канал',
                        'text': sample_text,
                        'metadata': {'id': f'message-{index + 1}'}
                    }]
                }
                (root / f'parsing_report_20251114_{index}.json').write_text(
                    json.dumps(report, ensure_ascii=False),
                    encoding='utf-8'
                )

            messages, stats = parse_with_stats(root)

        self.assertEqual(len(messages), 4)
        self.assertEqual(
            {message['text'] for message in messages},
            {f'Сообщение из отчёта {index + 1}' for index in range(4)}
        )
        self.assertEqual(stats['files_processed'], 4)
        self.assertEqual(stats['errors'], 0)

    def test_folder_keeps_good_chunks_and_reports_malformed_json(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / 'messages1.json').write_text(
                '{"messages":[{"id":1,"text":"valid message"}]}',
                encoding='utf-8'
            )
            (root / 'messages2.json').write_text(
                '{"messages":[}',
                encoding='utf-8'
            )

            messages, stats = parse_with_stats(root)

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]['text'], 'valid message')
        self.assertEqual(stats['files_processed'], 2)
        self.assertEqual(stats['errors'], 1)
        self.assertEqual(stats['issues'][0]['file'], 'messages2.json')
        self.assertEqual(stats['issues'][0]['code'], 'invalid_json')

    def test_partial_html_and_long_messages_are_not_discarded(self):
        message = 'длинное ' * 1500
        html = (
            '<div class="message default clearfix" id="message1">'
            '<div class="from_name">А</div>'
            f'<div class="text">{message}</div>'
        )
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'messages.html'
            path.write_text(html, encoding='utf-8')
            parsed, stats = parse_with_stats(path)

        self.assertEqual(len(parsed), 1)
        self.assertGreater(len(parsed[0]['text']), 10_000)
        self.assertEqual(stats['errors'], 0)

    def test_legacy_windows_1251_html_is_read_and_reported(self):
        html = (
            '<div class="message default clearfix" id="message1">'
            '<div class="from_name">А</div>'
            '<div class="text">Привет из старого экспорта</div>'
            '</div>'
        )
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'messages.html'
            path.write_bytes(html.encode('cp1251'))
            parsed, stats = parse_with_stats(path)

        self.assertEqual(parsed[0]['text'], 'Привет из старого экспорта')
        self.assertEqual(stats['errors'], 0)
        self.assertEqual(stats['warnings'], 1)
        self.assertEqual(stats['issues'][0]['code'], 'legacy_encoding')
        self.assertEqual(stats['issues'][0]['severity'], 'warning')

    def test_parse_does_not_create_private_report_automatically(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'messages.html'
            messages = ''.join(
                f'<div class="message default clearfix" id="message{i}">'
                f'<div class="from_name">А</div><div class="text">Привет {i}</div>'
                '</div>'
                for i in range(101)
            )
            path.write_text(f'<html><body>{messages}</body></html>', encoding='utf-8')

            self.assertEqual(len(parse(path)), 101)
            self.assertEqual(list(Path(temp_dir).glob('parsing_report_*.json')), [])

    def test_parsing_report_is_anonymized_by_default(self):
        messages = [
            {
                'sender': 'private sender',
                'text': 'private text',
                'language': 'russian',
                'metadata': {'has_media': False, 'has_links': False}
            }
        ]
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'report.json'
            parser = ChatParser()
            parser.message_count = 1
            parser.candidate_count = 1

            self.assertTrue(parser.export_parsing_report(messages, path))
            report = json.loads(path.read_text(encoding='utf-8'))

        self.assertNotIn('sample_messages', report)
        self.assertNotIn('senders', report['messages_metadata'])
        self.assertEqual(report['messages_metadata']['unique_senders'], 1)


if __name__ == '__main__':
    unittest.main()
