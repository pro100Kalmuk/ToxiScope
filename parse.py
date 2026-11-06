import os
import re
import unicodedata
from bs4 import BeautifulSoup
import logging
from datetime import datetime
import json

class ChatParser:
    def __init__(self):
        self.supported_formats = ['html', 'json']
        self.candidate_count = 0
        self.message_count = 0
        self.error_count = 0
        self.rejected_count = 0
        self.duplicate_count = 0
        
    def parse_html_file(self, file_path):
        """Парсинг HTML файла с улучшенной обработкой ошибок"""
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                contents = file.read()
                
            if not contents.strip():
                logging.warning(f"Пустой файл: {file_path}")
                return None
                
            soup = BeautifulSoup(contents, "html.parser")
            return soup
            
        except UnicodeDecodeError:
            logging.error(f"Ошибка кодировки в файле: {file_path}")
            for encoding in ['cp1251', 'iso-8859-1', 'mac_cyrillic']:
                try:
                    with open(file_path, "r", encoding=encoding) as file:
                        contents = file.read()
                    return BeautifulSoup(contents, "html.parser")
                except (OSError, UnicodeError):
                    continue
            return None
            
        except Exception as e:
            logging.error(f"Ошибка чтения файла {file_path}: {str(e)}")
            return None
    
    def extract_messages(self, soup):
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
            return messages
        
        for msg in message_elements:
            try:
                message_data = self._parse_single_message(msg)
                if message_data:
                    messages.append(message_data)
            except Exception as e:
                self.error_count += 1
                logging.warning(f"Ошибка парсинга сообщения: {str(e)}")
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
        
        if os.path.isfile(path):
            # Один файл
            extension = os.path.splitext(path)[1].lower()
            if extension == '.html':
                messages = self._parse_html_export(path)
            elif extension == '.json':
                messages = self._parse_json_export(path)
            else:
                logging.warning(f"Неподдерживаемый формат файла: {path}")
        elif os.path.isdir(path):
            # Папка с экспортом
            messages = self._parse_export_folder(path)
        else:
            logging.error(f"Неверный путь: {path}")
            messages = []

        valid_messages = []
        for message in messages:
            if self.validate_message(message):
                valid_messages.append(message)
            else:
                self.rejected_count += 1
        self.message_count += len(valid_messages)
        return valid_messages
    
    def _parse_html_export(self, file_path):
        """Парсинг HTML экспорта"""
        soup = self.parse_html_file(file_path)
        if soup:
            return self.extract_messages(soup)
        return []
    
    def _parse_json_export(self, file_path):
        """Парсинг JSON экспорта Telegram"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            messages = []
            if not isinstance(data, dict) or not isinstance(data.get('messages'), list):
                self.error_count += 1
                logging.error(f"Некорректная структура JSON экспорта: {file_path}")
                return messages

            source_messages = data['messages']
            self.candidate_count += len(source_messages)
            for msg in source_messages:
                if not isinstance(msg, dict):
                    self.error_count += 1
                    continue

                text_content = msg.get('text', '')
                if isinstance(text_content, list):
                    text_parts = []
                    for part in text_content:
                        if isinstance(part, str):
                            text_parts.append(part)
                        elif isinstance(part, dict) and isinstance(part.get('text'), str):
                            text_parts.append(part['text'])
                    text = ' '.join(text_parts)
                elif isinstance(text_content, str):
                    text = text_content
                else:
                    text = ''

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
            
        except Exception as e:
            logging.error(f"Ошибка парсинга JSON {file_path}: {str(e)}")
            return []
    
    def _parse_export_folder(self, folder_path):
        """Парсинг папки с экспортом"""
        messages = []
        
        # Ищем все файлы с сообщениями
        html_files = []
        json_files = []
        
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().startswith('messages') and file.lower().endswith('.html'):
                    html_files.append(os.path.join(root, file))
                elif file.lower().endswith('.json') and 'message' in file.lower():
                    json_files.append(os.path.join(root, file))
        
        # Сортируем файлы по порядку
        def sort_key(filename):
            # Извлекаем номер из messages123.html
            match = re.search(r'messages(\d*)', os.path.basename(filename))
            if match and match.group(1):
                return int(match.group(1))
            return 0
        
        html_files.sort(key=sort_key)
        json_files.sort()  # Сортируем JSON файлы по имени
        
        # Парсим HTML файлы
        for html_file in html_files:
            logging.info(f"Парсинг HTML файла: {html_file}")
            file_messages = self._parse_html_export(html_file)
            messages.extend(file_messages)
            logging.info(f"Добавлено {len(file_messages)} сообщений из {html_file}")
        
        # Если нет HTML, пробуем JSON
        if not messages and json_files:
            logging.info("HTML сообщений не найдено, пробуем JSON...")
            for json_file in json_files:
                file_messages = self._parse_json_export(json_file)
                messages.extend(file_messages)
                logging.info(f"Добавлено {len(file_messages)} сообщений из {json_file}")
        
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
            'rejected': self.rejected_count,
            'duplicates': self.duplicate_count,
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
            
        if len(message['text']) > 10000:
            logging.warning(f"Обнаружено очень длинное сообщение: {len(message['text'])} символов")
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

def parse(path, save_report=False, include_report_samples=False):
    """Parse a Telegram export; report generation is opt-in to protect chat privacy."""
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

        return messages
        
    except Exception as e:
        logging.error(f"Критическая ошибка при парсинге: {str(e)}")
        return []