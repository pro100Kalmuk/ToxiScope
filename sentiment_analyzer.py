import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

from model_cache import resolve_model_source
import logging

logging.basicConfig(level=logging.INFO)

class SentimentAnalyzer:
    def __init__(
        self,
        cache_dir='./sentiment_model',
        confidence_threshold=0.6,
        device=None
    ):
        """
        Анализатор тональности.
        :param cache_dir: директория для кэширования модели
        :param confidence_threshold: порог уверенности (0..1). Если score ниже порога,
                                     результат считается нейтральным.
        """
        self.cache_dir = cache_dir
        self.confidence_threshold = confidence_threshold
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.labels = ['негативный', 'нейтральный', 'позитивный']
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self._load_model()

    def _load_model(self):
        model_name = "seara/rubert-tiny2-russian-sentiment"
        model_path = resolve_model_source(
            model_name, self.cache_dir, local_files_only=True
        )
        try:
            logging.info("Загрузка модели анализа тональности...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path, local_files_only=True
            )
            self.model.to(self.device)
            self.model.eval()
            self.pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device
            )
            logging.info("Модель анализа тональности загружена!")
        except Exception as e:
            logging.error(f"Ошибка загрузки модели тональности: {e}")
            raise RuntimeError(
                f"Не удалось загрузить модель тональности из {model_path}: {e}"
            ) from e

    def analyze_text(self, text):
        """
        Анализ тональности одного текста.
        Возвращает {'sentiment': str, 'confidence': float}
        """
        if not self.pipeline or not text or not text.strip():
            return {'sentiment': 'нейтральный', 'confidence': 0.0}

        try:
            # Обрезаем длинные тексты (модель имеет ограничение)
            truncated = text[:512]
            result = self.pipeline(truncated)[0]
            return self._format_result(text, result)

        except Exception as e:
            logging.error(f"Ошибка анализа тональности: {e}")
            return {'sentiment': 'нейтральный', 'confidence': 0.0}

    def _format_result(self, text, result):
        label_map = {
            'negative': 'негативный',
            'neutral': 'нейтральный',
            'positive': 'позитивный'
        }
        raw_label = result['label']
        confidence = result['score']
        sentiment = label_map.get(raw_label, 'нейтральный')

        if confidence < self.confidence_threshold:
            sentiment = 'нейтральный'

        logging.debug(f"Тональность: {text[:50]}... -> {raw_label} ({confidence:.3f}) -> {sentiment}")
        return {'sentiment': sentiment, 'confidence': confidence}

    def analyze_batch(self, texts, batch_size=16):
        """Анализ тональности пакетами для списка текстов."""
        if batch_size <= 0:
            raise ValueError("batch_size должен быть больше нуля")
        if not self.pipeline:
            return [{'sentiment': 'нейтральный', 'confidence': 0.0} for _ in texts]

        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            truncated_batch = [text[:512] if text else text for text in batch]
            try:
                batch_results = self.pipeline(
                    truncated_batch,
                    batch_size=batch_size,
                    truncation=True,
                    max_length=512
                )
                if len(batch_results) != len(batch):
                    raise ValueError(
                        f"Модель вернула {len(batch_results)} результатов для {len(batch)} текстов"
                    )
                formatted_results = [
                    self._format_result(text or '', result)
                    for text, result in zip(batch, batch_results)
                ]
                results.extend(formatted_results)
            except Exception as e:
                logging.error(f"Ошибка пакетного анализа тональности: {e}")
                results.extend(self.analyze_text(text) for text in batch)
        return results

    def set_confidence_threshold(self, threshold):
        """Изменить порог уверенности."""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
        logging.info(f"Порог уверенности тональности установлен: {self.confidence_threshold}")