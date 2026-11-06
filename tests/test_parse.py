import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from parse import ChatParser, parse


class ChatParserTests(unittest.TestCase):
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
