import logging
import time
import numpy as np
import torch
from datetime import datetime
from expanded_model import ExpandedToxicClassifier   # <-- остаётся без изменений
from report_export import spreadsheet_safe_value
from sentiment_analyzer import SentimentAnalyzer
from parse import parse_with_stats
from toxicity_taxonomy import NON_TOXIC_LABEL

class Analyser:
    def __init__(self, cache_dir, device=None, sentiment_threshold=0.6):
        # Используем расширенный классификатор (поддерживает базовые + новые классы)
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.model = ExpandedToxicClassifier(cache_dir, self.device)
        self.sentiment_analyzer = SentimentAnalyzer(
            cache_dir,
            confidence_threshold=sentiment_threshold,
            device=self.device
        )
        self.messages = []
        self.preds = []
        self.probas = []
        self.classifications = []
        self.sentiments = []
        self.analysis_stats = {}
        self.parsing_stats = {}
        self.batch_size = 8
        self.last_analysis_time = None
        self.sentiment_threshold = sentiment_threshold

    def explore(self, path, batch_size=8):
        start_time = time.time()
        self.batch_size = batch_size
        try:
            self._reset_data()
            logging.info(f"Начало анализа чата из: {path}")
            logging.info(f"Устройство: {self.device}, Размер батча: {batch_size}")
            self.messages, self.parsing_stats = parse_with_stats(path)
            if not self.messages:
                logging.warning("Не найдено сообщений для анализа")
                self._collect_analysis_stats(
                    start_time,
                    error=self._empty_export_error()
                )
                return False
            logging.info(f"Парсинг завершен. Найдено сообщений: {len(self.messages)}")
            classification_success = self._classify_messages()
            if classification_success:
                texts = [msg['text'] for msg in self.messages]
                valid_items = sorted(
                    (
                        (index, text)
                        for index, text in enumerate(texts)
                        if text and text.strip()
                    ),
                    key=lambda item: len(item[1])
                )
                valid_indices = [index for index, _ in valid_items]
                valid_texts = [text for _, text in valid_items]
                if valid_texts:
                    sentiment_results = self.sentiment_analyzer.analyze_batch(valid_texts, batch_size)
                    self.sentiments = [{'sentiment': 'нейтральный', 'confidence': 0.0}] * len(texts)
                    for idx, result in zip(valid_indices, sentiment_results):
                        self.sentiments[idx] = result
                    logging.info(f"Анализ тональности выполнен для {len(valid_texts)} сообщений")
            self._collect_analysis_stats(start_time)
            return classification_success
        except Exception as e:
            logging.error(f"Критическая ошибка при анализе: {str(e)}")
            self._collect_analysis_stats(start_time, error=str(e))
            return False

    def _empty_export_error(self):
        issues = self.parsing_stats.get('issues', [])
        first_error = next(
            (issue for issue in issues if issue.get('severity') != 'warning'),
            None
        )
        first_issue = first_error or next(
            (issue for issue in issues if issue.get('severity') == 'warning'),
            None
        )
        if first_issue:
            filename = first_issue.get('file')
            prefix = f'{filename}: ' if filename else ''
            return (
                'Не найдено пригодных для анализа сообщений. '
                f'{prefix}{first_issue.get("detail", "Проверьте формат файла.")}'
            )
        return (
            'Не найдено пригодных для анализа сообщений. '
            'Проверьте, что файл содержит текст сообщений, а не только '
            'метаданные или вложения.'
        )

    def _reset_data(self):
        self.messages.clear()
        self.preds.clear()
        self.probas = []
        self.classifications = []
        self.sentiments.clear()
        self.analysis_stats.clear()
        self.parsing_stats.clear()

    def _classify_probability_row(self, probabilities):
        classify = getattr(self.model, 'classify_probabilities', None)
        if callable(classify):
            return classify(probabilities)

        prediction = self.model.labels[int(np.argmax(probabilities))]
        return {
            'prediction': prediction,
            'confidence': float(np.max(probabilities)),
            'is_toxic': prediction != NON_TOXIC_LABEL,
            'category_matches': (
                []
                if prediction == NON_TOXIC_LABEL
                else [{
                    'label': prediction,
                    'probability': float(np.max(probabilities)),
                    'threshold': None,
                    'source': 'model',
                    'threshold_status': 'legacy_single_label'
                }]
            )
        }

    def _classify_messages(self):
        try:
            texts = [msg['text'] for msg in self.messages]
            valid_texts = []
            valid_indices = []
            for i, text in enumerate(texts):
                if text and text.strip():
                    valid_texts.append(text)
                    valid_indices.append(i)
            if not valid_texts:
                logging.warning("Все сообщения пустые или содержат только пробелы")
                return False
            valid_items = sorted(
                zip(valid_indices, valid_texts),
                key=lambda item: len(item[1])
            )
            valid_indices = [index for index, _ in valid_items]
            valid_texts = [text for _, text in valid_items]
            logging.info(f"Классификация {len(valid_texts)} валидных сообщений из {len(texts)}")
            
            # Получаем вероятности для ВСЕХ классов (базовые + расширенные)
            self.probas = self.model.text2toxicity_batch(valid_texts, self.batch_size)
            batch_classifications = [
                self._classify_probability_row(probabilities)
                for probabilities in self.probas
            ]
            
            # Инициализируем массивы для всех сообщений (включая пустые)
            self.preds = [NON_TOXIC_LABEL] * len(texts)
            self.classifications = [
                {
                    'prediction': NON_TOXIC_LABEL,
                    'confidence': 0.0,
                    'is_toxic': False,
                    'category_matches': []
                }
                for _ in texts
            ]
            # Количество классов может быть больше 5, используем self.model.labels
            num_classes = len(self.model.labels)
            full_probas = np.zeros((len(texts), num_classes))
            
            for idx, proba, classification in zip(
                valid_indices, self.probas, batch_classifications
            ):
                if idx < len(self.preds):
                    self.preds[idx] = classification['prediction']
                    self.classifications[idx] = classification
                if idx < len(full_probas):
                    full_probas[idx] = proba
            self.probas = full_probas
            
            logging.info("Классификация завершена успешно")
            return True
        except Exception as e:
            logging.error(f"Ошибка при классификации: {str(e)}")
            return False

    def _collect_analysis_stats(self, start_time, error=None):
        end_time = time.time()
        processing_time = end_time - start_time
        self.analysis_stats = {
            'total_messages': len(self.messages),
            'processed_messages': sum(
                1 for message in self.messages
                if str(message.get('text') or '').strip()
            ),
            'processing_time_seconds': round(processing_time, 2),
            'messages_per_second': round(len(self.messages) / processing_time, 2) if processing_time > 0 else 0,
            'analysis_date': datetime.now().isoformat(),
            'error': error,
            'parsing_stats': dict(getattr(self, 'parsing_stats', {}))
        }
        if self.preds:
            class_stats = {}
            classifications = getattr(self, 'classifications', [])
            if len(classifications) == len(self.preds):
                toxic_count = 0
                for index, classification in enumerate(classifications):
                    if not str(
                        self.messages[index].get('text') or ''
                    ).strip():
                        continue
                    for match in classification['category_matches']:
                        label = match['label']
                        class_stats[label] = class_stats.get(label, 0) + 1
                    if classification['is_toxic']:
                        toxic_count += 1
                    else:
                        class_stats[NON_TOXIC_LABEL] = (
                            class_stats.get(NON_TOXIC_LABEL, 0) + 1
                        )
            else:
                toxic_count = 0
                for index, pred in enumerate(self.preds):
                    if not str(
                        self.messages[index].get('text') or ''
                    ).strip():
                        continue
                    class_stats[pred] = class_stats.get(pred, 0) + 1
                    toxic_count += int(pred != NON_TOXIC_LABEL)
            self.analysis_stats['class_distribution'] = class_stats
            self.analysis_stats['toxic_messages'] = toxic_count
            processed_count = self.analysis_stats['processed_messages']
            self.analysis_stats['non_toxic_messages'] = (
                processed_count - toxic_count
            )
            self.analysis_stats['toxicity_percentage'] = round(
                (toxic_count / processed_count) * 100, 2
            ) if processed_count else 0
        if len(self.probas) > 0:
            confidences = [np.max(proba) for proba in self.probas if len(proba) > 0]
            if confidences:
                self.analysis_stats['avg_confidence'] = round(float(np.mean(confidences)), 3)
                self.analysis_stats['max_confidence'] = round(float(np.max(confidences)), 3)
                self.analysis_stats['min_confidence'] = round(float(np.min(confidences)), 3)
        if self.sentiments:
            sentiment_stats = {}
            for s in self.sentiments:
                sentiment_stats[s['sentiment']] = sentiment_stats.get(s['sentiment'], 0) + 1
            self.analysis_stats['sentiment_distribution'] = sentiment_stats
        self.last_analysis_time = datetime.now()
        logging.info(f"Статистика анализа собрана: {self.analysis_stats}")

    def get_messages_by_class(self, class_name, apply_threshold=0.0):
        filtered_messages = []
        for i, (message, pred, proba) in enumerate(zip(self.messages, self.preds, self.probas)):
            classification = (
                self.classifications[i]
                if i < len(getattr(self, 'classifications', []))
                else {}
            )
            matches = classification.get('category_matches', [])
            category_match = next(
                (
                    item for item in matches
                    if item['label'] == class_name
                ),
                None
            )
            category_confidence = (
                category_match['probability']
                if category_match is not None
                else float(np.max(proba))
            )
            if (
                (category_match is not None or pred == class_name)
                and category_confidence >= apply_threshold
            ):
                filtered_messages.append({
                    'message': message,
                    'prediction': pred,
                    'confidence': category_confidence,
                    'category_matches': matches,
                    'all_probabilities': {self.model.labels[j]: float(prob) for j, prob in enumerate(proba)},
                    'index': i
                })
        return filtered_messages

    def get_toxic_messages(self, confidence_threshold=0.0):
        toxic_messages = []
        for i, (message, pred, proba) in enumerate(zip(self.messages, self.preds, self.probas)):
            classification = (
                self.classifications[i]
                if i < len(getattr(self, 'classifications', []))
                else {}
            )
            is_toxic = classification.get(
                'is_toxic', pred != NON_TOXIC_LABEL
            )
            confidence = classification.get(
                'confidence', float(np.max(proba))
            )
            if is_toxic and confidence >= confidence_threshold:
                toxic_messages.append({
                    'message': message,
                    'prediction': pred,
                    'confidence': confidence,
                    'category_matches': classification.get(
                        'category_matches', []
                    ),
                    'all_probabilities': {self.model.labels[j]: float(prob) for j, prob in enumerate(proba)},
                    'index': i
                })
        return toxic_messages

    def get_confidence_stats(self):
        if len(self.probas) == 0:
            return {}
        confidences = [np.max(proba) for proba in self.probas if len(proba) > 0]
        if not confidences:
            return {}
        return {
            'mean': float(np.mean(confidences)),
            'median': float(np.median(confidences)),
            'std': float(np.std(confidences)),
            'max': float(np.max(confidences)),
            'min': float(np.min(confidences)),
            'q25': float(np.percentile(confidences, 25)),
            'q75': float(np.percentile(confidences, 75))
        }

    def get_detailed_report(self):
        report = {
            'analysis_metadata': self.analysis_stats.copy(),
            'model_info': {
                'labels': self.model.labels,
                'device': self.device
            },
            'messages_summary': {
                'total': len(self.messages),
                'with_predictions': len(self.preds),
                'class_breakdown': self.analysis_stats.get('class_distribution', {})
            },
            'confidence_analysis': self.get_confidence_stats(),
            'top_toxic_messages': []
        }
        toxic_messages = self.get_toxic_messages(confidence_threshold=0.7)
        toxic_messages.sort(key=lambda x: x['confidence'], reverse=True)
        report['top_toxic_messages'] = toxic_messages[:10]
        return report

    def filter_by_confidence(self, confidence_threshold=0.5):
        filtered_preds = []
        for pred, proba in zip(self.preds, self.probas):
            if np.max(proba) >= confidence_threshold:
                filtered_preds.append(pred)
            else:
                filtered_preds.append('Не токсичность')
        return filtered_preds

    def get_class_probability_distribution(self):
        if len(self.probas) == 0:
            return {}
        distribution = {label: [] for label in self.model.labels}
        for proba in self.probas:
            for i, label in enumerate(self.model.labels):
                if i < len(proba):
                    distribution[label].append(float(proba[i]))
        stats = {}
        for label, probs in distribution.items():
            if probs:
                stats[label] = {
                    'mean': round(float(np.mean(probs)), 4),
                    'std': round(float(np.std(probs)), 4),
                    'max': round(float(np.max(probs)), 4),
                    'min': round(float(np.min(probs)), 4)
                }
        return stats

    def validate_analysis(self):
        issues = []
        if len(self.messages) != len(self.preds):
            issues.append(f"Несоответствие количества сообщений ({len(self.messages)}) и предсказаний ({len(self.preds)})")
        if len(self.preds) != len(self.probas):
            issues.append(f"Несоответствие количества предсказаний ({len(self.preds)}) и вероятностей ({len(self.probas)})")
        zero_confidence_count = sum(1 for proba in self.probas if np.max(proba) == 0)
        if zero_confidence_count > len(self.probas) * 0.1:
            issues.append(f"Обнаружено много ({zero_confidence_count}) сообщений с нулевой уверенностью")
        if self.preds:
            class_counts = {}
            for pred in self.preds:
                class_counts[pred] = class_counts.get(pred, 0) + 1
            max_class_count = max(class_counts.values())
            if max_class_count / len(self.preds) > 0.95:
                issues.append("Возможна проблема с моделью - один класс доминирует")
        return {'is_valid': len(issues) == 0, 'issues': issues, 'warnings': len(issues)}

    def export_analysis_data(self, filepath, format='json'):
        try:
            import json, csv
            if format.lower() == 'json':
                data = {
                    'analysis_report': self.get_detailed_report(),
                    'messages_with_predictions': []
                }
                for i, (message, pred, proba) in enumerate(zip(self.messages, self.preds, self.probas)):
                    item = {
                        'index': i,
                        'sender': message.get('sender', 'Unknown'),
                        'text': message.get('text', ''),
                        'timestamp': message.get('timestamp', ''),
                        'prediction': pred,
                        'confidence': float(np.max(proba)),
                        'probabilities': {self.model.labels[j]: float(prob) for j, prob in enumerate(proba)}
                    }
                    if i < len(self.sentiments):
                        item['sentiment'] = self.sentiments[i]['sentiment']
                        item['sentiment_confidence'] = self.sentiments[i]['confidence']
                    data['messages_with_predictions'].append(item)
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            elif format.lower() == 'csv':
                with open(filepath, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    headers = ['Index', 'Sender', 'Text', 'Timestamp', 'Prediction', 'Confidence', 'Sentiment', 'SentimentConfidence'] + self.model.labels
                    writer.writerow(headers)
                    for i, (message, pred, proba) in enumerate(zip(self.messages, self.preds, self.probas)):
                        sentiment = self.sentiments[i]['sentiment'] if i < len(self.sentiments) else ''
                        sentiment_conf = self.sentiments[i]['confidence'] if i < len(self.sentiments) else 0
                        row = [i, spreadsheet_safe_value(message.get('sender', 'Unknown')),
                               spreadsheet_safe_value(message.get('text', '')),
                               spreadsheet_safe_value(message.get('timestamp', '')),
                               pred, float(np.max(proba)), sentiment, sentiment_conf] + [float(p) for p in proba]
                        writer.writerow(row)
            logging.info(f"Данные анализа экспортированы в: {filepath}")
            return True
        except Exception as e:
            logging.error(f"Ошибка при экспорте данных: {str(e)}")
            return False

    def get_performance_metrics(self):
        return {
            'processing_time': self.analysis_stats.get('processing_time_seconds', 0),
            'messages_per_second': self.analysis_stats.get('messages_per_second', 0),
            'memory_usage_mb': self._get_memory_usage(),
            'batch_size': self.batch_size,
            'device': self.device
        }

    def _get_memory_usage(self):
        try:
            import psutil
            process = psutil.Process()
            return round(process.memory_info().rss / 1024 / 1024, 2)
        except:
            return 0

    def set_batch_size(self, batch_size):
        self.batch_size = max(1, min(batch_size, 64))
        logging.info(f"Размер батча установлен: {self.batch_size}")

    def clear_analysis(self):
        self._reset_data()
        logging.info("Результаты анализа очищены")

    def set_sentiment_threshold(self, threshold):
        """Установить порог уверенности для анализа тональности."""
        self.sentiment_threshold = max(0.0, min(1.0, threshold))
        self.sentiment_analyzer.set_confidence_threshold(self.sentiment_threshold)
        logging.info(f"Порог уверенности тональности обновлён: {self.sentiment_threshold}")