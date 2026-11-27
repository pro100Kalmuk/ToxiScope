import argparse
import csv
import hashlib
import random
import re
import sys
import unicodedata
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from parse import ChatParser


PILOT_COLUMNS = [
    'record_id',
    'source_group',
    'text',
    'context',
    'source_provenance',
    'reuse_basis',
    'annotation_protocol_version',
    'annotator_id',
    'target_label',
    'stance',
    'rationale_code',
    'confidence',
]


def redact_personal_data(text):
    text = re.sub(r'https?://\S+', '[ссылка]', text, flags=re.I)
    text = re.sub(r'(?:t\.me|telegram\.me)/[^\s]+', '[ссылка]', text, flags=re.I)
    text = re.sub(r'(?<![\w])@[\w]+', '@пользователь', text)
    text = re.sub(r'\b[\w.-]+@[\w.-]+\.[A-Za-z]{2,}\b', '[email]', text)
    text = re.sub(
        r'(?<!\d)(?:\+?7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)',
        '[телефон]',
        text,
    )
    return text


def normalized_text(text):
    text = unicodedata.normalize('NFKC', text)
    return re.sub(r'\s+', ' ', text).strip().casefold()


def prepare_pilot(export_folder, output_path, sample_size=300, seed=42):
    parser = ChatParser()
    messages = []
    folder = Path(export_folder)

    html_files = sorted(
        (
            path for path in folder.rglob('*')
            if path.is_file()
            and path.name.lower().startswith('messages')
            and path.suffix.lower() == '.html'
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    if not html_files:
        raise ValueError('В папке экспорта не найдено messages*.html')

    seen = set()
    for html_path in html_files:
        soup = parser.parse_html_file(html_path)
        if soup is None:
            continue
        for message in parser.extract_messages(soup, str(html_path)):
            text = redact_personal_data(message.get('text') or '').strip()
            if len(text) < 20:
                continue
            normalized = normalized_text(text)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            messages.append({
                'text': text[:2000],
                'source_group': html_path.name,
            })

    if not messages:
        raise ValueError('В HTML-экспорте нет уникальных текстовых сообщений')

    random.Random(seed).shuffle(messages)
    selected = messages[:sample_size]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8-sig', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=PILOT_COLUMNS)
        writer.writeheader()
        for index, message in enumerate(selected, start=1):
            digest = hashlib.sha256(
                normalized_text(message['text']).encode('utf-8')
            ).hexdigest()[:16]
            writer.writerow({
                'record_id': f'tg-{digest}',
                'source_group': message['source_group'],
                'text': message['text'],
                'context': '',
                'source_provenance': 'telegram_html_export_rights_pending',
                'reuse_basis': 'coursework_pilot_no_model_scores',
                'annotation_protocol_version': 'target-pilot-v1',
                'annotator_id': 'single_researcher_pending',
                'target_label': 'uncertain',
                'stance': 'uncertain',
                'rationale_code': 'insufficient_context',
                'confidence': 'low',
            })

    return {
        'html_files': len(html_files),
        'candidate_unique_messages': len(messages),
        'selected_messages': len(selected),
        'output': str(output),
        'personalized_fields': 'sender, timestamp and raw links removed',
    }


def main():
    parser = argparse.ArgumentParser(
        description='Prepare a deterministic anonymized Telegram HTML pilot template.'
    )
    parser.add_argument('export_folder', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-size', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error('--sample-size must be at least 1')
    print(prepare_pilot(
        args.export_folder,
        args.output,
        args.sample_size,
        args.seed,
    ))


if __name__ == '__main__':
    main()
