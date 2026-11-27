import os
import re
import unicodedata
import csv
from bs4 import BeautifulSoup
import logging
from datetime import datetime
import json
import zipfile

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

class ChatParser:
    DOCUMENT_EXTENSIONS = {'.pdf', '.docx', '.txt'}
    DOCUMENT_CHUNK_CHARACTERS = 400

    def __init__(self):
        self.supported_formats = [
            'html', 'json', 'csv', 'pdf', 'docx', 'txt'
        ]
        self.candidate_count = 0
        self.message_count = 0
        self.error_count = 0
        self.warning_count = 0
        self.rejected_count = 0
        self.duplicate_count = 0
        self.files_processed = 0
        self.issues = []

    def _record_issue(self, file_path, code, detail, severity='error'):
        if severity == 'warning':
            self.warning_count += 1
        else:
            self.error_count += 1
        if len(self.issues) < 100:
            self.issues.append({
                'file': os.path.basename(os.fspath(file_path)),
                'code': code,
                'detail': detail,
                'severity': severity
            })
        
    def parse_html_file(self, file_path):
        """Parse UTF-8 or legacy Windows Telegram HTML exports."""
        try:
            with open(file_path, 'rb') as file:
                contents = file.read()
            if contents.startswith((b'\xff\xfe', b'\xfe\xff')):
                contents = contents.decode('utf-16')
            else:
                try:
                    contents = contents.decode('utf-8-sig')
                except UnicodeDecodeError:
                    contents = contents.decode('cp1251')
                    self._record_issue(
                        file_path,
                        'legacy_encoding',
                        'Файл прочитан с кодировкой Windows-1251.',
                        severity='warning'
                    )

            if not contents.strip():
                logging.warning(f"Пустой файл: {file_path}")
                self._record_issue(
                    file_path, 'empty_file', 'Файл пуст.'
                )
                return None
                
            soup = BeautifulSoup(contents, "html.parser")
            return soup
        except (OSError, UnicodeError) as error:
            logging.error("Ошибка чтения HTML-файла %s: %s", file_path, error)
            self._record_issue(
                file_path, 'read_error', 'Не удалось прочитать HTML-файл.'
            )
            return None
    
    def extract_messages(self, soup, source_path='unknown.html'):
        """Извлечение сообщений с расширенной логикой"""
        messages = []
        
        if not soup:
            return messages
            
        # Несколько возможных селекторов для разных версий экспорта
        selectors = [
            "div.message.default.clearfix",
            "div.message",
            "div[class*='message']",
            ".body"
        ]
        
        for selector in selectors:
            message_elements = soup.select(selector)
            if message_elements:
                self.candidate_count += len(message_elements)
                logging.info(f"Найден селектор: {selector}, сообщений: {len(message_elements)}")
                break
        else:
            logging.warning("Не найден подходящий селектор для сообщений")
            self._record_issue(
                source_path,
                'no_messages_found',
                'В HTML не найдены распознаваемые элементы сообщений.'
            )
            return messages
        
        for msg in message_elements:
            try:
                message_data = self._parse_single_message(msg)
                if message_data:
                    messages.append(message_data)
            except Exception:
                self._record_issue(
                    source_path,
                    'invalid_message',
                    'Не удалось разобрать элемент HTML-сообщения.'
                )
                logging.exception("Ошибка парсинга элемента сообщения")
                continue
                
        return messages
    
    def _parse_single_message(self, msg_element):
        """Парсинг отдельного сообщения с улучшенной обработкой"""
        # Извлечение отправителя
        sender_selectors = [
            "div.from_name",
            ".from_name", 
            "div[class*='from']",
            "span.from_name",
            "div.body > div:first-child"
        ]
        
        sender = "Неизвестный"
        for selector in sender_selectors:
            sender_elem = msg_element.select_one(selector)
            if sender_elem:
                sender = sender_elem.get_text(strip=True)
                if sender:
                    break
        
        # Извлечение текста сообщения
        text_selectors = [
            "div.text",
            ".text",
            "div.body > div:last-child",
            "div.message_text"
        ]
        
        text = ""
        for selector in text_selectors:
            text_elem = msg_element.select_one(selector)
            if text_elem:
                text = text_elem.get_text(separator=" ", strip=True)
                if text:
                    break
        
        # Извлечение времени сообщения
        time_selectors = [
            "div.date",
            ".date",
            "time",
            "div.pull_right"
        ]
        
        timestamp = None
        for selector in time_selectors:
            time_elem = msg_element.select_one(selector)
            if time_elem:
                time_text = time_elem.get('title') or time_elem.get_text(strip=True)
                timestamp = self._parse_timestamp(time_text)
                if timestamp:
                    break
        
        # Извлечение дополнительных метаданных
        metadata = {
            'has_media': bool(msg_element.select('div.media, img, video, audio')),
            'has_links': bool(msg_element.select('a[href]')),
            'is_forwarded': 'forwarded' in str(msg_element.get('class', [])),
            'is_reply': bool(msg_element.select('div.reply_to')),
            'id': msg_element.get('id') or msg_element.get('data-id'),
            'words_count': len(text.split()),
            'characters_count': len(text)
        }
        
        # Очистка текста
        cleaned_text = self.clean_text(text)
        
        return {
            'sender': sender,
            'text': cleaned_text,
            'original_text': text,  # Сохраняем оригинальный текст
            'timestamp': timestamp,
            'metadata': metadata,
            'language': self.detect_language(cleaned_text)
        }
    
    def _parse_timestamp(self, time_text):
        """Парсинг временной метки с поддержкой разных форматов"""
        if not time_text:
            return None

        normalized = time_text.strip().replace(' UTC', '')
        try:
            parsed = datetime.fromisoformat(normalized.replace('Z', '+00:00'))
            return parsed.isoformat()
        except ValueError:
            pass

        formats = (
            '%d.%m.%Y %H:%M:%S%z',
            '%d.%m.%Y %H:%M%z',
            '%d.%m.%Y %H:%M:%S %z',
            '%d.%m.%Y %H:%M %z',
            '%d.%m.%Y %H:%M:%S',
            '%Y-%m-%dT%H:%M:%S%z',
            '%Y-%m-%dT%H:%M%z',
            '%Y-%m-%dT%H:%M:%S',
            '%Y-%m-%dT%H:%M',
            '%d.%m.%Y %H:%M',
            '%Y-%m-%d %H:%M:%S%z',
            '%Y-%m-%d %H:%M:%S %z',
            '%Y-%m-%d %H:%M%z',
            '%Y-%m-%d %H:%M %z',
            '%Y-%m-%d %H:%M:%S',
            '%Y-%m-%d %H:%M'
        )
        for date_format in formats:
            try:
                return datetime.strptime(normalized, date_format).isoformat()
            except ValueError:
                continue

        time_match = re.search(r'(?<!\d)(\d{1,2}):(\d{2})(?!\d)', normalized)
        if time_match:
            try:
                today = datetime.now()
                parsed = today.replace(
                    hour=int(time_match.group(1)),
                    minute=int(time_match.group(2)),
                    second=0,
                    microsecond=0
                )
                return parsed.isoformat()
            except ValueError:
                pass

        logging.debug(f"Не удалось распарсить время: {time_text}")
        return None

    def parse_telegram_export(self, path):
        """Универсальный парсер для разных форматов экспорта Telegram"""
        messages = []
        self.files_processed = 0
        
        if os.path.isfile(path):
            extension = os.path.splitext(path)[1].lower()
            if extension == '.html':
                self.files_processed += 1
                messages = self._parse_html_export(path)
            elif extension == '.json':
                self.files_processed += 1
                messages = self._parse_json_export(path)
            elif extension == '.csv':
                self.files_processed += 1
                messages = self._parse_csv_messages(path)
            elif extension in self.DOCUMENT_EXTENSIONS:
                self.files_processed += 1
                messages = self._parse_document(path)
            else:
                logging.warning(f"Неподдерживаемый формат файла: {path}")
                self._record_issue(
                    path, 'unsupported_format',
                    'Поддерживаются HTML, Telegram JSON, CSV, PDF, DOCX и TXT.'
                )
        elif os.path.isdir(path):
            messages = self._parse_export_folder(path)
        else:
            logging.error(f"Неверный путь: {path}")
            self._record_issue(
                path, 'path_not_found', 'Файл или папка не найдены.'
            )
            messages = []

        valid_messages = []
        for message in messages:
            if self.validate_message(message):
                valid_messages.append(message)
            else:
                self.rejected_count += 1
        self.message_count += len(valid_messages)
        return valid_messages

    def _parse_csv_messages(self, file_path):
        try:
            with open(file_path, 'r', encoding='utf-8-sig', newline='') as source:
                sample = source.read(4096)
                source.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=',;\t')
                except csv.Error:
                    dialect = csv.excel
                reader = csv.DictReader(source, dialect=dialect)
                if not reader.fieldnames:
                    self._record_issue(
                        file_path,
                        'csv_without_header',
                        'CSV-файл должен содержать заголовок столбца text.'
                    )
                    return []

                normalized_fields = {
                    str(field).strip().lstrip('\ufeff').casefold(): field
                    for field in reader.fieldnames
                    if field is not None
                }
                text_field = normalized_fields.get('text')
                if text_field is None:
                    text_field = next(
                        (
                            field for normalized, field in normalized_fields.items()
                            if normalized in ('message', 'content', 'сообщение')
                        ),
                        None
                    )
                if text_field is None:
                    self._record_issue(
                        file_path,
                        'csv_missing_text_column',
                        'В CSV не найден обязательный столбец text '
                        '(также поддерживаются message, content и сообщение).'
                    )
                    return []

                sender_field = next(
                    (
                        field for normalized, field in normalized_fields.items()
                        if normalized in ('sender', 'author', 'from', 'отправитель')
                    ),
                    None
                )
                messages = []
                for row_number, row in enumerate(reader, start=2):
                    text = str(row.get(text_field) or '').strip()
                    if not text:
                        self.rejected_count += 1
                        continue
                    cleaned_text = self.clean_text(text)
                    if not cleaned_text:
                        self.rejected_count += 1
                        continue

                    sender = (
                        str(row.get(sender_field) or '').strip()
                        if sender_field else ''
                    )
                    metadata = {
                        'type': 'csv_review_examples',
                        'source_file': os.path.basename(os.fspath(file_path)),
                        'row': row_number,
                        'words_count': len(cleaned_text.split()),
                        'characters_count': len(cleaned_text)
                    }
                    for column in (
                        'sample_id',
                        'example_type',
                        'expert_review_suggested',
                        'model_prediction',
                        'extremism_score',
                        'synthetic_model_prediction',
                        'synthetic_model_score',
                        'lexicon_candidate_signal'
                    ):
                        normalized_column = column.casefold()
                        source_column = normalized_fields.get(normalized_column)
                        if source_column is not None:
                            metadata[column] = row.get(source_column)

                    self.candidate_count += 1
                    messages.append({
                        'sender': sender or 'Пример',
                        'text': cleaned_text,
                        'original_text': text,
                        'timestamp': None,
                        'metadata': metadata,
                        'language': self.detect_language(cleaned_text)
                    })
                if not messages:
                    self._record_issue(
                        file_path,
                        'csv_without_messages',
                        'В CSV нет непустых сообщений в столбце text.',
                        severity='warning'
                    )
                return messages
        except UnicodeDecodeError:
            self._record_issue(
                file_path,
                'unsupported_csv_encoding',
                'Не удалось прочитать CSV как UTF-8 с сигнатурой BOM.'
            )
        except (OSError, csv.Error):
            self._record_issue(
                file_path,
                'csv_read_error',
                'Не удалось прочитать CSV-файл.'
            )
        return []
    
    def _parse_html_export(self, file_path):
        """Парсинг HTML экспорта"""
        soup = self.parse_html_file(file_path)
        if soup:
            errors_before = self.error_count
            messages = self.extract_messages(soup, file_path)
            if not messages and self.error_count == errors_before:
                self._record_issue(
                    file_path, 'no_messages_found',
                    'В HTML не найдены распознаваемые сообщения.'
                )
            return messages
        return []
    
    def _parse_json_export(self, file_path):
        """Парсинг JSON экспорта Telegram"""
        try:
            with open(file_path, 'r', encoding='utf-8-sig') as f:
                data = json.load(f)

            messages = []
            if not isinstance(data, dict) or not isinstance(data.get('messages'), list):
                is_parsing_report = (
                    isinstance(data, dict)
                    and 'parsing_stats' in data
                    and 'messages_metadata' in data
                )
                if is_parsing_report:
                    logging.info(
                        "JSON-файл содержит отчет парсинга: %s", file_path
                    )
                    return self._parse_report_samples(data, file_path)
                logging.error(
                    "Некорректная структура JSON экспорта: %s", file_path
                )
                self._record_issue(
                    file_path,
                    'invalid_json_structure',
                    'Ожидался JSON-экспорт чата: объект со списком messages. '
                    'Этот файл не содержит такой структуры.'
                )
                return messages

            source_messages = data['messages']
            self.candidate_count += len(source_messages)
            for msg in source_messages:
                if not isinstance(msg, dict):
                    self._record_issue(
                        file_path,
                        'invalid_message',
                        'Элемент messages не является объектом.'
                    )
                    continue

                text = self._extract_json_text(msg.get('text', ''))

                message_data = {
                    'sender': str(msg.get('from') or 'Неизвестный'),
                    'text': self.clean_text(text),
                    'original_text': text,
                    'timestamp': msg.get('date', ''),
                    'metadata': {
                        'has_media': 'media_type' in msg,
                        'has_links': bool(msg.get('text_entities')),
                        'is_forwarded': 'forwarded_from' in msg,
                        'type': 'json_export',
                        'id': msg.get('id'),
                        'words_count': len(text.split()),
                        'characters_count': len(text)
                    },
                    'language': self.detect_language(text)
                }
                messages.append(message_data)

            logging.info(f"JSON парсинг: обработано {len(messages)} сообщений")
            return messages
        except json.JSONDecodeError as error:
            logging.error(
                "Некорректный JSON-файл %s на строке %d",
                file_path,
                error.lineno
            )
            self._record_issue(
                file_path, 'invalid_json',
                f'Некорректный JSON, строка {error.lineno}.'
            )
            return []
        except (OSError, UnicodeError) as error:
            logging.error("Ошибка чтения JSON-файла %s: %s", file_path, error)
            self._record_issue(
                file_path, 'read_error', 'Не удалось прочитать JSON-файл.'
            )
            return []

    def _parse_report_samples(self, report, file_path):
        samples = report.get('sample_messages')
        if not isinstance(samples, list) or not samples:
            self._record_issue(
                file_path,
                'analysis_report_without_samples',
                'Это отчёт парсинга, в нём нет текстов сообщений. '
                'Для анализа загрузите исходный Telegram JSON/HTML или '
                'папку экспорта.'
            )
            return []

        message_metadata = report.get('messages_metadata')
        message_metadata = (
            message_metadata if isinstance(message_metadata, dict) else {}
        )
        parsing_stats = report.get('parsing_stats')
        parsing_stats = parsing_stats if isinstance(parsing_stats, dict) else {}
        reported_total = message_metadata.get('total_messages')
        if not isinstance(reported_total, int) or isinstance(reported_total, bool):
            reported_total = parsing_stats.get('total_messages')
        if (
            not isinstance(reported_total, int)
            or isinstance(reported_total, bool)
            or reported_total < len(samples)
        ):
            reported_total = len(samples)

        source_filename = os.path.basename(os.fspath(file_path))
        self.candidate_count += len(samples)
        messages = []
        for sample_index, sample in enumerate(samples, start=1):
            if not isinstance(sample, dict):
                self._record_issue(
                    file_path,
                    'invalid_report_sample',
                    'Пример сообщения в отчёте имеет неверный формат.'
                )
                continue
            text = sample.get('text')
            if not isinstance(text, str) or not text.strip():
                self._record_issue(
                    file_path,
                    'empty_report_sample',
                    'Пример сообщения в отчёте не содержит текста.'
                )
                continue

            metadata = sample.get('metadata')
            metadata = dict(metadata) if isinstance(metadata, dict) else {}
            metadata.update({
                'type': 'parsing_report_sample',
                'source_report': source_filename,
                'sample_index': sample_index,
                'source_report_total_messages': reported_total
            })
            original_text = sample.get('original_text')
            messages.append({
                'sender': str(sample.get('sender') or 'Неизвестный'),
                'text': self.clean_text(text),
                'original_text': (
                    original_text if isinstance(original_text, str) else text
                ),
                'timestamp': sample.get('timestamp'),
                'metadata': metadata,
                'language': (
                    sample.get('language')
                    if isinstance(sample.get('language'), str)
                    else self.detect_language(text)
                )
            })

        if len(samples) < reported_total:
            self._record_issue(
                file_path,
                'partial_parsing_report',
                f'Отчёт хранит только {len(samples)} примеров из '
                f'{reported_total} сообщений. Проанализированы только '
                f'сохранённые примеры ({len(messages)} пригодных); загрузите '
                'исходный Telegram JSON/HTML или папку экспорта, чтобы '
                'проанализировать все сообщения.',
                severity='warning'
            )
        return messages

    @classmethod
    def _extract_json_text(cls, value):
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return ''.join(cls._extract_json_text(part) for part in value)
        if isinstance(value, dict):
            return cls._extract_json_text(value.get('text', ''))
        return ''

    def _parse_document(self, file_path):
        extension = os.path.splitext(file_path)[1].lower()
        try:
            if extension == '.txt':
                with open(file_path, 'rb') as source:
                    contents = source.read()
                if contents.startswith((b'\xff\xfe', b'\xfe\xff')):
                    text = contents.decode('utf-16')
                else:
                    try:
                        text = contents.decode('utf-8-sig')
                    except UnicodeDecodeError:
                        text = contents.decode('cp1251')
                        self._record_issue(
                            file_path,
                            'legacy_text_encoding',
                            'TXT прочитан в кодировке Windows-1251.',
                            severity='warning'
                        )
            elif extension == '.pdf':
                reader = PdfReader(file_path)
                if reader.is_encrypted:
                    self._record_issue(
                        file_path, 'encrypted_document',
                        'PDF защищен паролем; снимите защиту и загрузите файл снова.'
                    )
                    return []
                return self._document_messages(
                    file_path,
                    (
                        (page.extract_text() or '', page_number)
                        for page_number, page in enumerate(reader.pages, start=1)
                    )
                )
            else:
                with zipfile.ZipFile(file_path) as archive:
                    expanded_size = sum(item.file_size for item in archive.infolist())
                    if expanded_size > 200 * 1024 * 1024:
                        self._record_issue(
                            file_path, 'document_too_large',
                            'Распакованный размер DOCX превышает ограничение 200 МБ.'
                        )
                        return []
                document = Document(file_path)
                text_blocks = []
                for item in document.iter_inner_content():
                    if isinstance(item, Paragraph):
                        if item.text.strip():
                            text_blocks.append(item.text)
                    elif isinstance(item, Table):
                        for row in item.rows:
                            row_text = '\t'.join(
                                cell.text.strip() for cell in row.cells
                            )
                            if row_text.strip():
                                text_blocks.append(row_text)
                text = '\n'.join(text_blocks)

            if not text.strip():
                self._record_issue(
                    file_path, 'no_document_text',
                    'В документе не найден извлекаемый текст. '
                    'Для сканированного PDF требуется OCR; OCR пока не поддерживается.',
                    severity='warning'
                )
                return []
            return self._document_messages(file_path, [(text, None)])
        except UnicodeDecodeError:
            self._record_issue(
                file_path, 'unsupported_text_encoding',
                'Не удалось прочитать TXT как UTF-8/UTF-16. '
                'Сохраните файл в UTF-8 и повторите загрузку.'
            )
        except Exception as error:
            logging.exception("Ошибка извлечения текста из документа %s", file_path)
            self._record_issue(
                file_path, 'document_read_error',
                f'Не удалось прочитать документ ({type(error).__name__}). '
                'Проверьте, что файл не поврежден и соответствует расширению.'
            )
        return []

    def _document_messages(self, file_path, text_blocks):
        messages = []
        filename = os.path.basename(os.fspath(file_path))
        sender = os.path.splitext(filename)[0] or filename
        chunk_index = 0
        for text, page_number in text_blocks:
            for chunk in self._split_document_text(text):
                chunk_index += 1
                self.candidate_count += 1
                messages.append({
                    'sender': sender,
                    'text': chunk,
                    'original_text': chunk,
                    'timestamp': None,
                    'metadata': {
                        'type': 'document',
                        'source_file': filename,
                        'page': page_number,
                        'chunk': chunk_index,
                        'words_count': len(chunk.split()),
                        'characters_count': len(chunk)
                    },
                    'language': self.detect_language(chunk)
                })
        if not messages:
            self._record_issue(
                file_path, 'no_document_text',
                'В документе не найден извлекаемый текст. '
                'Для сканированного PDF требуется OCR; OCR пока не поддерживается.',
                severity='warning'
            )
        return messages

    def _split_document_text(self, text):
        text = self.clean_text(text)
        chunks = []
        limit = self.DOCUMENT_CHUNK_CHARACTERS
        while len(text) > limit:
            split_at = text.rfind(' ', 0, limit + 1)
            if split_at < limit // 2:
                split_at = limit
            chunk = text[:split_at].strip()
            if chunk:
                chunks.append(chunk)
            text = text[split_at:].strip()
        if text:
            chunks.append(text)
        return chunks

    def _parse_export_folder(self, folder_path):
        """Парсинг папки с экспортом"""
        messages = []
        
        html_files = []
        json_files = []
        csv_files = []
        document_files = []
        
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().startswith('messages') and file.lower().endswith('.html'):
                    html_files.append(os.path.join(root, file))
                elif file.lower().endswith('.json') and (
                    'message' in file.lower()
                    or file.lower() == 'result.json'
                    or file.lower().startswith('parsing_report')
                ):
                    json_files.append(os.path.join(root, file))
                elif os.path.splitext(file)[1].lower() in self.DOCUMENT_EXTENSIONS:
                    document_files.append(os.path.join(root, file))
                elif os.path.splitext(file)[1].lower() == '.csv':
                    csv_files.append(os.path.join(root, file))
        
        def sort_key(filename):
            match = re.search(
                r'messages(\d*)',
                os.path.basename(filename),
                flags=re.IGNORECASE
            )
            if match and match.group(1):
                return (0, int(match.group(1)), filename.casefold())
            return (0, 0, filename.casefold())
        
        html_files.sort(key=sort_key)
        json_files.sort(key=str.casefold)
        csv_files.sort(key=str.casefold)
        document_files.sort(key=str.casefold)
        
        for html_file in html_files:
            self.files_processed += 1
            logging.info(f"Парсинг HTML файла: {html_file}")
            file_messages = self._parse_html_export(html_file)
            messages.extend(file_messages)
            logging.info(f"Добавлено {len(file_messages)} сообщений из {html_file}")
        
        for json_file in json_files:
            self.files_processed += 1
            file_messages = self._parse_json_export(json_file)
            messages.extend(file_messages)
            logging.info(f"Добавлено {len(file_messages)} сообщений из {json_file}")

        for csv_file in csv_files:
            self.files_processed += 1
            file_messages = self._parse_csv_messages(csv_file)
            messages.extend(file_messages)
            logging.info(
                "Добавлено %d строк из CSV %s",
                len(file_messages),
                csv_file
            )

        for document_file in document_files:
            self.files_processed += 1
            file_messages = self._parse_document(document_file)
            messages.extend(file_messages)
            logging.info(
                "Добавлено %d фрагментов из %s",
                len(file_messages),
                document_file
            )

        if not html_files and not json_files and not csv_files and not document_files:
            self._record_issue(
                folder_path, 'no_export_files',
                'В папке не найдены HTML, Telegram JSON, CSV или '
                'документы PDF/DOCX/TXT.'
            )
        
        # Удаляем дубликаты по тексту и отправителю
        messages = self._remove_duplicates(messages)
        
        return messages

    def _remove_duplicates(self, messages):
        """Удаление дублирующихся сообщений"""
        seen = set()
        unique_messages = []
        
        for msg in messages:
            message_id = msg.get('metadata', {}).get('id')
            if message_id is None:
                unique_messages.append(msg)
                continue

            key = str(message_id)
            if key not in seen:
                seen.add(key)
                unique_messages.append(msg)
            else:
                self.duplicate_count += 1

        logging.info("Удалено повторных сообщений по ID: %s", self.duplicate_count)
        return unique_messages

    def clean_text(self, text):
        """Normalize whitespace and control characters without dropping Unicode."""
        if not text:
            return ""
        if not isinstance(text, str):
            text = str(text)
        text = unicodedata.normalize('NFC', text)
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        return re.sub(r'\s+', ' ', text).strip()
    
    def detect_language(self, text):
        """Определение языка сообщения"""
        if not text or not text.strip():
            return 'unknown'
            
        # Простая эвристика для русского/английского
        ru_chars = len(re.findall(r'[а-яА-ЯёЁ]', text))
        en_chars = len(re.findall(r'[a-zA-Z]', text))
        total_chars = len(re.findall(r'[a-zA-Zа-яА-Я]', text))
        
        if total_chars == 0:
            return 'unknown'
            
        ru_ratio = ru_chars / total_chars
        en_ratio = en_chars / total_chars
        
        if ru_ratio > 0.6:
            return 'russian'
        elif en_ratio > 0.6:
            return 'english'
        else:
            return 'mixed'

    def get_parsing_stats(self):
        """Статистика парсинга"""
        success_rate = (
            self.message_count / self.candidate_count * 100
            if self.candidate_count > 0 else 0
        )
        return {
            'total_messages': self.message_count,
            'errors': self.error_count,
            'warnings': self.warning_count,
            'rejected': self.rejected_count,
            'duplicates': self.duplicate_count,
            'files_processed': self.files_processed,
            'issues': list(self.issues),
            'issues_truncated': (
                self.error_count + self.warning_count > len(self.issues)
            ),
            'success_rate': success_rate,
            'total_processed': self.candidate_count
        }
    
    def validate_message(self, message):
        """Валидация сообщения"""
        if not message or not isinstance(message, dict):
            return False
            
        required_fields = ['sender', 'text']
        for field in required_fields:
            if field not in message:
                return False
                
        # Проверяем, что текст не пустой и не слишком длинный
        if not isinstance(message['text'], str) or not message['text'].strip():
            return False
        return True

    def export_parsing_report(self, messages, output_path, include_samples=False):
        """Экспорт отчета о парсинге"""
        try:
            report = {
                'export_time': datetime.now().isoformat(),
                'parsing_stats': self.get_parsing_stats(),
                'messages_metadata': {
                    'total_messages': len(messages),
                    'languages': {},
                    'unique_senders': len({
                        msg.get('sender', 'Неизвестный') for msg in messages
                    }),
                    'with_media': 0,
                    'with_links': 0
                }
            }
            if include_samples:
                report['sample_messages'] = messages[:10]
            
            # Собираем статистику
            for msg in messages:
                # Языки
                lang = msg.get('language', 'unknown')
                report['messages_metadata']['languages'][lang] = report['messages_metadata']['languages'].get(lang, 0) + 1
                
                # Метаданные
                if msg.get('metadata', {}).get('has_media'):
                    report['messages_metadata']['with_media'] += 1
                if msg.get('metadata', {}).get('has_links'):
                    report['messages_metadata']['with_links'] += 1
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
                
            logging.info(f"Отчет о парсинге сохранен: {output_path}")
            return True
            
        except Exception as e:
            logging.error(f"Ошибка при экспорте отчета: {str(e)}")
            return False

def parse_with_stats(path, save_report=False, include_report_samples=False):
    """Parse an export and return its messages together with safe diagnostics."""
    parser = ChatParser()

    try:
        logging.info(f"Начало парсинга: {path}")
        messages = parser.parse_telegram_export(path)
        stats = parser.get_parsing_stats()
        logging.info(f"Парсинг завершен. Сообщений: {stats['total_messages']}, "
                    f"Ошибок: {stats['errors']}, отклонено: {stats['rejected']}, "
                    f"дубликатов: {stats['duplicates']}, "
                    f"успех: {stats['success_rate']:.1f}%")

        if save_report:
            report_dir = path if os.path.isdir(path) else os.path.dirname(path)
            report_path = os.path.join(
                report_dir,
                f"parsing_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            if not parser.export_parsing_report(
                messages, report_path, include_samples=include_report_samples
            ):
                raise OSError(f"Не удалось записать отчет парсинга: {report_path}")

        return messages, stats
    except Exception as e:
        logging.error(f"Критическая ошибка при парсинге: {str(e)}")
        parser._record_issue(
            path, 'parser_error', 'Непредвиденная ошибка при разборе экспорта.'
        )
        return [], parser.get_parsing_stats()


def parse(path, save_report=False, include_report_samples=False):
    """Parse a Telegram export; report generation is opt-in to protect chat privacy."""
    messages, _ = parse_with_stats(
        path,
        save_report=save_report,
        include_report_samples=include_report_samples
    )
    return messages