import csv
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_telegram_self_annotation_pilot import (
    PILOT_COLUMNS,
    prepare_pilot,
    redact_personal_data,
)


class TelegramPilotPreparationTests(unittest.TestCase):
    def test_redacts_links_usernames_and_phone_numbers(self):
        text = 'Связаться @person по +7 (999) 123-45-67: https://example.com'
        redacted = redact_personal_data(text)

        self.assertIn('[ссылка]', redacted)
        self.assertIn('@пользователь', redacted)
        self.assertIn('[телефон]', redacted)
        self.assertNotIn('@person', redacted)
        self.assertNotIn('+7', redacted)

    def test_prepares_deterministic_pilot_template(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            html = root / 'messages.html'
            html.write_text(
                '''
                <div class="message default clearfix">
                  <div class="from_name">Sender Name</div>
                  <div class="text">Это достаточно длинное тестовое сообщение для пилота разметки.</div>
                </div>
                ''',
                encoding='utf-8',
            )
            output = root / 'pilot.csv'

            first = prepare_pilot(root, output, sample_size=300, seed=42)
            second = prepare_pilot(root, output, sample_size=300, seed=42)

            with output.open('r', encoding='utf-8-sig', newline='') as source:
                reader = csv.DictReader(source)
                rows = list(reader)

            self.assertEqual(reader.fieldnames, PILOT_COLUMNS)
            self.assertEqual(first['selected_messages'], 1)
            self.assertEqual(second['selected_messages'], 1)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['source_group'], 'messages.html')
            self.assertEqual(rows[0]['target_label'], 'uncertain')
            self.assertNotIn('Sender Name', rows[0]['text'])


if __name__ == '__main__':
    unittest.main()
