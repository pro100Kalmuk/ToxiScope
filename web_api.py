import csv
import hmac
import io
import json
import logging
import os
import pickle
import re
import shutil
import threading
import time
import urllib.error
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import auth as auth_store
from analyser import Analyser
import extremism_miws
import extremism_target
from report_export import spreadsheet_safe_value
import telegram_web_parser
from toxicity_taxonomy import (
    HEURISTIC_CATEGORY_ALIASES,
    NON_TOXIC_LABEL,
    TOXIC_CATEGORY_LABELS
)


APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR / 'web'
MODEL_DIR = APP_DIR / 'model'
UPLOAD_DIR = APP_DIR / 'runtime_uploads'
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_UPLOAD_FILES = 500
MAX_RETAINED_JOBS = 10
MAX_PENDING_JOBS = 3
DEFAULT_PAGE_SIZE = 30
TELEGRAM_WEBHOOK_MAX_BYTES = 64 * 1024
TRAINING_STATUS_PATH = APP_DIR / 'data' / 'training_status.json'
SESSION_COOKIE_NAME = 'toxiscope_session'
AUTH_COOKIE_SECURE = os.environ.get('TOXISCOPE_COOKIE_SECURE', '').lower() == 'true'
AUTH_FAILURE_LIMIT = 8
AUTH_FAILURE_WINDOW_SECONDS = 15 * 60


@asynccontextmanager
async def app_lifespan(_app):
    recover_analysis_queue()
    yield


logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title='ToxiScope — текстовый анализатор',
    version='1.0.0',
    lifespan=app_lifespan
)


@app.middleware('http')
async def revalidate_workspace_assets(request, call_next):
    response = await call_next(request)
    if request.url.path in {'/', '/index.html', '/app.js', '/styles.css'}:
        response.headers['Cache-Control'] = 'no-cache, must-revalidate'
    return response


executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='analysis')
jobs = {}
jobs_lock = threading.Lock()
analyser = None
analyser_lock = threading.Lock()
auth_failures = {}
auth_failures_lock = threading.Lock()


class AuthCredentials(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class PrivacySettings(BaseModel):
    retention_days: Literal[0, 30, 90, 365]


class ReviewEvent(BaseModel):
    source: str = Field(default='demo', min_length=1, max_length=80)
    event_id: str | None = Field(default=None, min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=5000)
    context: str = Field(default='', max_length=2000)

    @field_validator('source', 'text')
    @classmethod
    def strip_required_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError('Поле не должно быть пустым.')
        return value

    @field_validator('context')
    @classmethod
    def strip_context(cls, value):
        return value.strip()

    @field_validator('event_id')
    @classmethod
    def strip_event_id(cls, value):
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError('Идентификатор события не должен быть пустым.')
        return value


class ReviewEventBatch(BaseModel):
    events: list[ReviewEvent] = Field(min_length=1, max_length=50)


class ReviewDecision(BaseModel):
    decision: Literal[
        'needs_expert_review',
        'no_action',
        'uncertain'
    ]
    note: str = Field(default='', max_length=1000)
    annotation_label: Literal[
        'extremism_candidate',
        'terrorism_candidate',
        'not_target',
        'uncertain'
    ] | None = None


class TelegramPublicSourceRequest(BaseModel):
    username: str = Field(min_length=1, max_length=33)

    @field_validator('username')
    @classmethod
    def normalize_public_username(cls, value):
        username = value.strip()
        if username.startswith('@'):
            username = username[1:]
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{4,31}', username):
            raise ValueError(
                'Введите username публичного Telegram-канала без ссылки '
                '(например, public_channel).'
            )
        return username.lower()


class TelegramWebExportRequest(BaseModel):
    username: str = Field(min_length=1, max_length=33)
    limit: int = Field(default=500, ge=1, le=500)

    @field_validator('username')
    @classmethod
    def normalize_public_username(cls, value):
        return telegram_web_parser.normalize_username(value)


def _client_address(request):
    return request.client.host if request.client else 'unknown'


def _is_auth_rate_limited(address):
    now = time.monotonic()
    with auth_failures_lock:
        recent_failures = [
            failed_at for failed_at in auth_failures.get(address, [])
            if now - failed_at < AUTH_FAILURE_WINDOW_SECONDS
        ]
        auth_failures[address] = recent_failures
        return len(recent_failures) >= AUTH_FAILURE_LIMIT


def _record_auth_failure(address):
    now = time.monotonic()
    with auth_failures_lock:
        recent_failures = [
            failed_at for failed_at in auth_failures.get(address, [])
            if now - failed_at < AUTH_FAILURE_WINDOW_SECONDS
        ]
        recent_failures.append(now)
        auth_failures[address] = recent_failures


def _clear_auth_failures(address):
    with auth_failures_lock:
        auth_failures.pop(address, None)


def _set_session_cookie(response, token):
    response.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        max_age=auth_store.SESSION_TTL_SECONDS,
        httponly=True,
        secure=AUTH_COOKIE_SECURE,
        samesite='strict',
        path='/'
    )


def get_current_user(request: Request):
    token = request.cookies.get(SESSION_COOKIE_NAME)
    user = auth_store.get_user_for_session(token)
    if user is None:
        raise HTTPException(
            status_code=401,
            detail='Войдите в аккаунт, чтобы продолжить.'
        )
    return user


def _classification_summary(messages):
    classified_messages = [
        message for message in messages
        if str(message.get('text') or '').strip()
    ]
    distribution = Counter()
    destructive = 0
    for message in classified_messages:
        labels = set(_message_category_labels(message))
        for label in labels:
            distribution[label] += 1
        if _message_is_toxic(message, labels):
            destructive += 1
        else:
            distribution[NON_TOXIC_LABEL] += 1
    classified = len(classified_messages)
    return {
        'class_distribution': dict(distribution),
        'processed_messages': classified,
        'toxic_messages': destructive,
        'non_toxic_messages': classified - destructive,
        'destructive_messages': destructive,
        'category_counts_overlap': True,
        'toxic_category_labels': sorted(TOXIC_CATEGORY_LABELS),
        'destructive_percentage': (
            destructive / classified * 100 if classified else 0.0
        )
    }


def _message_category_labels(message):
    matches = message.get('category_matches')
    if isinstance(matches, list):
        return [
            HEURISTIC_CATEGORY_ALIASES.get(
                match.get('label'), match.get('label')
            )
            for match in matches
            if isinstance(match, dict) and isinstance(match.get('label'), str)
        ]
    prediction = message.get('prediction')
    return (
        [HEURISTIC_CATEGORY_ALIASES.get(prediction, prediction)]
        if isinstance(prediction, str) and prediction != NON_TOXIC_LABEL
        else []
    )


def _message_is_toxic(message, category_labels=None):
    is_toxic = message.get('is_toxic')
    if isinstance(is_toxic, bool):
        return is_toxic
    category_labels = (
        set(category_labels)
        if category_labels is not None
        else set(_message_category_labels(message))
    )
    if 'category_matches' in message:
        return bool(category_labels & TOXIC_CATEGORY_LABELS)
    return message.get('prediction') != NON_TOXIC_LABEL


def _message_has_category(message, category):
    if category == NON_TOXIC_LABEL:
        return not _message_is_toxic(message)
    canonical_category = HEURISTIC_CATEGORY_ALIASES.get(category, category)
    return canonical_category in _message_category_labels(message)


def _analysis_label_sources(model):
    labels = list(model.labels)
    model_labels = set(getattr(model, 'output_labels', labels))
    heuristic_labels = set(getattr(
        model, 'heuristic_labels', getattr(model, 'extended_labels', [])
    ))
    return {
        label: (
            'mixed' if label in model_labels and label in heuristic_labels
            else 'model' if label in model_labels
            else 'derived' if label == NON_TOXIC_LABEL
            else 'heuristic' if label in heuristic_labels
            else 'unknown'
        )
        for label in labels
    }


def _selected_model_name():
    if (MODEL_DIR / 'active_toxicity_model').is_dir():
        return 'active local model'
    if (
        MODEL_DIR / 'candidates'
        / 'rumodernbert_small_expanded_full_resumed_20261109_0742'
    ).is_dir():
        return 'RuModernBERT-small (expanded dataset)'
    if (MODEL_DIR / 'candidates' / 'rumodernbert_small_russian').is_dir():
        return 'RuModernBERT-small'
    return 'RuBERT fallback'


def _get_analyser():
    global analyser
    with analyser_lock:
        if analyser is None:
            analyser = Analyser(str(MODEL_DIR))
        return analyser


def _message_date(timestamp):
    value = str(timestamp or '').strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).date()
    except ValueError:
        pass
    for date_format in (
        '%d.%m.%Y %H:%M:%S',
        '%d.%m.%Y %H:%M',
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%d %H:%M',
        '%d.%m.%Y',
        '%Y-%m-%d'
    ):
        try:
            return datetime.strptime(value, date_format).date()
        except ValueError:
            continue
    return None


def _context_message(message):
    return {
        'sender': message.get('sender', 'Неизвестный'),
        'text': message.get('text', ''),
        'timestamp': message.get('timestamp', '')
    }


def _review_item_payload(item):
    received_at = datetime.fromisoformat(item['received_at'])
    reviewed_at = (
        datetime.fromisoformat(item['reviewed_at'])
        if item.get('reviewed_at') else None
    )
    now = datetime.now(received_at.tzinfo)
    target_classification = _extremism_target_classification(item['text'])
    target_result = target_classification.get('result')
    target_classification['miws_subtypes'] = _miws_subtype_classification(
        item['text'],
        bool(
            target_result
            and extremism_target.is_extremist_related_candidate(
                target_result.get('predicted_label')
            )
        )
    )
    return {
        **item,
        'domain': 'extremism_content',
        'classification': {'status': 'disabled', 'result': None},
        'target_classification': target_classification,
        'review_age_seconds': max(
            0, int((now - received_at).total_seconds())
        ),
        'review_latency_seconds': (
            max(0, int((reviewed_at - received_at).total_seconds()))
            if reviewed_at else None
        )
    }


def _load_extremism_target_model():
    try:
        allow_benchmark = (
            os.environ.get(
                'TOXISCOPE_ENABLE_BENCHMARK_TARGET_MODEL', ''
            ).strip().lower() == 'true'
        )
        allow_synthetic = (
            os.environ.get(
                'TOXISCOPE_ENABLE_SYNTHETIC_TARGET_MODEL', ''
            ).strip().lower() == 'true'
        )
        return extremism_target.load_target_model(
            allow_benchmark=allow_benchmark,
            allow_synthetic=allow_synthetic
        )
    except (
        OSError,
        ValueError,
        ImportError,
        EOFError,
        pickle.UnpicklingError
    ) as error:
        logging.exception('Не удалось загрузить целевую модель экстремизма')
        raise HTTPException(
            status_code=503,
            detail='Целевая модель повреждена или несовместима.'
        ) from error


def _extremism_target_classification(text):
    target_model = _load_extremism_target_model()
    if target_model is None:
        return {
            'status': 'not_trained',
            'result': None,
            'aggregate_label': extremism_target.EXTREMIST_RELATED_LABEL,
            'miws_subtypes': {
                'status': 'not_trained',
                'labels': list(extremism_target.MIWS_SUBTYPE_LABELS)
            }
        }
    result = target_model.predict(text)
    result = {
        **result,
        'aggregate_class': extremism_target.aggregate_target_prediction(
            result['predicted_label']
        )
    }
    return {
        'status': 'target_prediction',
        'model': target_model.metadata['model_name'],
        'result': result,
        'aggregate_label': extremism_target.EXTREMIST_RELATED_LABEL,
        'miws_subtypes': {
            'status': 'not_trained',
            'labels': list(extremism_target.MIWS_SUBTYPE_LABELS)
        }
    }


def _load_miws_subtype_model():
    try:
        return extremism_miws.load_miws_subtype_model()
    except (
        OSError,
        ValueError,
        ImportError,
        EOFError,
        pickle.UnpicklingError
    ) as error:
        logging.exception('Не удалось загрузить MIWS-модель подтипов')
        raise HTTPException(
            status_code=503,
            detail='Экспериментальная модель подтипов недоступна.'
        ) from error


def _miws_subtype_classification(text, is_candidate):
    if not is_candidate:
        return {'status': 'not_applicable', 'result': None}
    subtype_model = _load_miws_subtype_model()
    if subtype_model is None:
        return {
            'status': 'not_trained',
            'result': None,
            'labels': list(extremism_target.MIWS_SUBTYPE_LABELS)
        }
    return {
        'status': 'subtype_prediction',
        'model': subtype_model.metadata['model_name'],
        'result': subtype_model.predict(text)
    }


def _target_validation_metrics(metadata):
    validation = metadata.get('validation', {})
    metrics = validation.get('metrics') or {}
    if metrics:
        return metrics
    selected_candidate = (
        validation.get('candidate')
        or validation.get('selected_candidate')
    )
    return validation.get('candidate_metrics', {}).get(
        selected_candidate,
        {}
    )


def _target_result_matches_class(message, target_class):
    target = message.get('extremism_target') or {}
    result = target.get('result') or {}
    if target_class == 'not_evaluated':
        return (
            target.get('status') != 'target_prediction'
            or not result
        )
    if target_class == extremism_target.EXTREMIST_RELATED_LABEL:
        aggregate = result.get('aggregate_class')
        if isinstance(aggregate, dict) and 'candidate' in aggregate:
            return aggregate['candidate'] is True
        return extremism_target.is_extremist_related_candidate(
            result.get('predicted_label')
        )
    return result.get('predicted_label') == target_class


def _is_valid_target_filter(target_class):
    return (
        target_class in extremism_target.TARGET_FILTER_LABELS
        or target_class == 'not_evaluated'
    )


def _target_evidence_excerpt(text, evidence_terms, max_chars=420):
    if len(text) <= max_chars:
        return text
    folded_text = text.casefold()
    positions = [
        folded_text.find(term['term'].casefold())
        for term in evidence_terms
        if isinstance(term, dict) and isinstance(term.get('term'), str)
    ]
    positions = [position for position in positions if position >= 0]
    start = max(0, min(positions) - 140) if positions else 0
    end = min(len(text), start + max_chars)
    if end == len(text):
        start = max(0, end - max_chars)
    excerpt = text[start:end]
    return f'{"…" if start else ""}{excerpt}{"…" if end < len(text) else ""}'


def _csv_review_target_prediction(message):
    metadata = message.get('metadata')
    if not isinstance(metadata, dict):
        return None
    if metadata.get('type') != 'csv_review_examples':
        return None

    predicted_label = metadata.get('model_prediction')
    if predicted_label not in (
        'extremism_candidate',
        'terrorism_candidate',
        'not_target'
    ):
        return None
    try:
        extremism_score = float(metadata.get('extremism_score'))
    except (TypeError, ValueError):
        extremism_score = None
    if extremism_score is not None and (
        not 0 <= extremism_score <= 1
    ):
        extremism_score = None
    if extremism_score is None:
        return None

    scores = {
        'extremism_candidate': extremism_score,
        'not_target': 1.0 - extremism_score
    }
    try:
        lexicon_signal = extremism_target.assess_review_lexicon(
            message.get('text') or ''
        )
    except (ValueError, OSError, json.JSONDecodeError):
        lexicon_signal = None
    return {
        'predicted_label': predicted_label,
        'aggregate_class': extremism_target.aggregate_target_prediction(
            predicted_label
        ),
        'scores': scores,
        'decision_threshold': 0.1,
        'evidence_terms': [],
        'lexicon_signal': lexicon_signal,
        'author_stance': extremism_target.assess_author_stance(
            message.get('text') or ''
        ),
        'scope': (
            'csv_review_benchmark_reference'
        ),
        'source': 'uploaded_csv_metadata',
        'synthetic_model_prediction': metadata.get(
            'synthetic_model_prediction'
        ),
        'synthetic_model_score': metadata.get('synthetic_model_score'),
        'human_review_required': True,
        'disclaimer': (
            'Значения взяты из синтетического CSV-каталога примеров. '
            'Это справочный benchmark-сигнал для ручной проверки, '
            'а не заново обученная экспертная модель.'
        )
    }


def _classify_analysis_messages_with_target(messages):
    predicted_counts = {label: 0 for label in extremism_target.TARGET_LABELS}
    aggregate_label = extremism_target.EXTREMIST_RELATED_LABEL
    predicted_counts[aggregate_label] = 0
    predicted_counts['not_evaluated'] = 0
    valid_messages = []
    for message in messages:
        text = message.get('text') or ''
        if text.strip():
            valid_messages.append((message, text))
            message['author_stance'] = (
                extremism_target.assess_author_stance(text)
            )
        else:
            message['extremism_target'] = {
                'status': 'not_evaluated',
                'result': None
            }
            predicted_counts['not_evaluated'] += 1

    summary = {
        'status': 'not_trained',
        'model': None,
        'records_evaluated': 0,
        'candidate_count': 0,
        'candidate_examples': [],
        'candidate_examples_truncated': False,
        'predicted_counts': predicted_counts,
        'target_labels': list(extremism_target.TARGET_LABELS),
        'aggregate_label': aggregate_label,
        'miws_subtypes': {
            'status': 'not_trained',
            'labels': list(extremism_target.MIWS_SUBTYPE_LABELS),
            'reason': (
                'Разметка MIWS не является экспертной разметкой '
                '«экстремистский/обычный текст»; подтипы требуют '
                'разрешённого корпуса и отдельной проверки.'
            )
        },
        'source_held_out_test_macro_f1': None,
        'disclaimer': (
            'Целевые метки требуют экспертно размеченных данных. '
            'Предсказание предназначено только для приоритизации ручной '
            'проверки и не является юридической оценкой.'
        )
    }
    try:
        target_model = _load_extremism_target_model()
    except HTTPException as error:
        summary.update({
            'status': 'unavailable',
            'error': error.detail
        })
        for message, _ in valid_messages:
            message['extremism_target'] = {
                'status': 'unavailable',
                'result': None,
                'error': error.detail
            }
        return summary

    if target_model is None:
        csv_reference_messages = [
            message
            for message, _ in valid_messages
            if _csv_review_target_prediction(message) is not None
        ]
        if csv_reference_messages:
            summary.update({
                'status': 'evaluated',
                'model': (
                    'CSV review benchmark reference '
                    '(experiment, not newly trained)'
                ),
                'records_evaluated': len(csv_reference_messages),
                'disclaimer': (
                    'Результаты взяты из справочных столбцов загруженного '
                    'синтетического CSV-каталога. Они не являются оценкой '
                    'обученной на этом файле модели.'
                )
            })
            for message in csv_reference_messages:
                result = _csv_review_target_prediction(message)
                label = result['predicted_label']
                predicted_counts[label] += 1
                aggregate = result['aggregate_class']
                if aggregate['candidate']:
                    predicted_counts[aggregate_label] += 1
                message['extremism_target'] = {
                    'status': 'target_prediction',
                    'model': summary['model'],
                    'result': result,
                    'aggregate_label': aggregate_label
                }
            summary['candidate_count'] = predicted_counts[aggregate_label]
            summary['predicted_counts'] = predicted_counts
            candidates = [
                message
                for message in csv_reference_messages
                if message['extremism_target']['result']['aggregate_class'][
                    'candidate'
                ]
            ]
            summary['candidate_examples'] = [
                {
                    'index': message['index'],
                    'text': _target_evidence_excerpt(
                        message['text'],
                        []
                    ),
                    'result': message['extremism_target']['result']
                }
                for message in candidates[:20]
            ]
            summary['candidate_examples_truncated'] = len(candidates) > 20
            for message, _ in valid_messages:
                if message not in csv_reference_messages:
                    message['extremism_target'] = {
                        'status': 'not_evaluated',
                        'result': None
                    }
            return summary
        else:
            for message, _ in valid_messages:
                message['extremism_target'] = {
                    'status': 'not_trained',
                    'result': None
                }
            return summary

    try:
        predictions = target_model.predict_batch([
            text for _, text in valid_messages
        ])
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        ImportError,
        EOFError,
        pickle.UnpicklingError
    ) as error:
        logging.exception('Не удалось оценить сообщения целевой моделью')
        summary.update({
            'status': 'unavailable',
            'error': 'Не удалось получить целевую классификацию.',
            'error_type': type(error).__name__
        })
        for message, _ in valid_messages:
            message['extremism_target'] = {
                'status': 'unavailable',
                'result': None,
                'error': summary['error']
            }
        return summary

    if len(predictions) != len(valid_messages):
        raise RuntimeError(
            'Целевая модель вернула неверное число предсказаний.'
        )
    subtype_predictions = {}
    subtype_status = 'not_applicable'
    subtype_error = None
    subtype_model = None
    aggregate_positions = [
        position for position, prediction in enumerate(predictions)
        if extremism_target.is_extremist_related_candidate(
            prediction.get('predicted_label')
        )
    ]
    if aggregate_positions:
        try:
            subtype_model = _load_miws_subtype_model()
            if subtype_model is None:
                subtype_status = 'not_trained'
            else:
                subtype_results = subtype_model.predict_batch([
                    valid_messages[position][1]
                    for position in aggregate_positions
                ])
                if len(subtype_results) != len(aggregate_positions):
                    raise RuntimeError(
                        'MIWS-модель вернула неверное число предсказаний.'
                    )
                if any(
                    result.get('predicted_subtype')
                    not in extremism_target.MIWS_SUBTYPE_LABELS
                    for result in subtype_results
                ):
                    raise ValueError(
                        'MIWS-модель вернула неизвестный подтип.'
                    )
                subtype_predictions = dict(zip(
                    aggregate_positions, subtype_results
                ))
                subtype_status = 'evaluated'
        except HTTPException as error:
            subtype_status = 'unavailable'
            subtype_error = error.detail
        except (
            OSError,
            ValueError,
            TypeError,
            RuntimeError,
            ImportError,
            EOFError,
            pickle.UnpicklingError
        ) as error:
            logging.exception('Не удалось оценить MIWS-подтипы')
            subtype_status = 'unavailable'
            subtype_error = 'Не удалось получить классификацию подтипа.'

    subtype_counts = {
        label: 0 for label in extremism_target.MIWS_SUBTYPE_LABELS
    }
    subtype_counts['not_evaluated'] = 0
    candidate_examples = []
    for position, ((message, text), prediction) in enumerate(
        zip(valid_messages, predictions)
    ):
        label = prediction['predicted_label']
        if label not in extremism_target.TARGET_LABELS:
            raise ValueError('Целевая модель вернула неизвестную метку.')
        prediction = {
            **prediction,
            'aggregate_class': extremism_target.aggregate_target_prediction(
                label
            )
        }
        is_aggregate_candidate = prediction['aggregate_class']['candidate']
        subtype_result = subtype_predictions.get(position)
        if subtype_result:
            miws_subtypes = {
                'status': 'subtype_prediction',
                'model': subtype_model.metadata['model_name'],
                'result': subtype_result
            }
            subtype_counts[subtype_result['predicted_subtype']] += 1
        elif is_aggregate_candidate:
            miws_subtypes = {
                'status': subtype_status,
                'labels': list(extremism_target.MIWS_SUBTYPE_LABELS),
                'result': None
            }
            if subtype_error:
                miws_subtypes['error'] = subtype_error
            subtype_counts['not_evaluated'] += 1
        else:
            miws_subtypes = {
                'status': 'not_applicable',
                'result': None
            }
        message['extremism_target'] = {
            'status': 'target_prediction',
            'model': target_model.metadata['model_name'],
            'result': prediction,
            'aggregate_label': aggregate_label,
            'miws_subtypes': miws_subtypes
        }
        predicted_counts[label] += 1
        if is_aggregate_candidate:
            predicted_counts[aggregate_label] += 1
        if (
            is_aggregate_candidate
            and len(candidate_examples) < 8
        ):
            evidence_terms = prediction.get('evidence_terms', [])
            candidate_examples.append({
                'index': int(message.get('index', position)) + 1,
                'sender': message.get('sender', 'Неизвестный'),
                'timestamp': message.get('timestamp', ''),
                'page': message.get('page'),
                'text_excerpt': _target_evidence_excerpt(
                    text,
                    evidence_terms
                ),
                'evidence_terms': evidence_terms
            })

    test_metrics = (
        target_model.metadata.get('source_held_out_test', {})
        .get('metrics') or {}
    )
    extremism_metrics = test_metrics.get(
        'classification_report', {}
    ).get('extremism_candidate', {})
    validation_metrics = _target_validation_metrics(target_model.metadata)
    summary.update({
        'status': 'evaluated',
        'model': target_model.metadata['model_name'],
        'records_evaluated': len(valid_messages),
        'candidate_count': predicted_counts[aggregate_label],
        'candidate_examples': candidate_examples,
        'candidate_examples_truncated': (
            predicted_counts[aggregate_label]
            > len(candidate_examples)
        ),
        'target_labels': list(
            target_model.metadata['target_labels']
        ),
        'source_held_out_test_macro_f1': test_metrics.get('macro_f1'),
        'source_held_out_test_extremism_f1': extremism_metrics.get(
            'f1-score'
        ),
        'benchmark_validation_macro_f1': validation_metrics.get(
            'macro_f1_mean'
        ),
        'decision_threshold': target_model.metadata.get(
            'decision_thresholds', {}
        ).get('extremism_candidate'),
        'validation_independent': target_model.metadata.get(
            'validation', {}
        ).get('independent', False),
        'scope': target_model.metadata.get('scope'),
        'aggregate_class': {
            'label': extremism_target.EXTREMIST_RELATED_LABEL,
            'source_labels': sorted(
                extremism_target.EXTREMIST_RELATED_SOURCE_LABELS
            )
        },
        'miws_subtypes': {
            'status': subtype_status,
            'labels': list(extremism_target.MIWS_SUBTYPE_LABELS),
            'predicted_counts': subtype_counts,
            'model': (
                subtype_model.metadata['model_name']
                if subtype_model is not None else None
            ),
            'error': subtype_error,
            'reason': (
                'Модель подтипов обучается отдельно на MIWS и при наличии '
                'артефакта применяется только к агрегированным кандидатам. '
                'Подтипы остаются слабыми сигналами и требуют ручной проверки.'
            )
        },
        'disclaimer': target_model.metadata.get(
            'disclaimer',
            summary['disclaimer']
        )
    })
    return summary


def _telegram_configuration():
    secret = os.environ.get(
        'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET', ''
    ).strip()
    bot_token = os.environ.get('TELEGRAM_BOT_TOKEN', '').strip()
    owner_username = os.environ.get(
        'TOXISCOPE_TELEGRAM_OWNER_USERNAME', ''
    ).strip()
    raw_channel_ids = os.environ.get(
        'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS', ''
    ).strip()
    if not (secret or bot_token) or not owner_username or not raw_channel_ids:
        return None, 'not_configured'
    if secret and not re.fullmatch(r'[A-Za-z0-9_-]{1,256}', secret):
        return None, 'invalid_configuration'

    channel_ids = set()
    try:
        for value in raw_channel_ids.split(','):
            channel_id = int(value.strip())
            if channel_id >= 0:
                raise ValueError
            channel_ids.add(channel_id)
    except ValueError:
        return None, 'invalid_configuration'
    if not channel_ids:
        return None, 'invalid_configuration'

    owner = auth_store.get_user_by_username(owner_username)
    if owner is None:
        return None, 'owner_not_found'
    return {
        'owner': owner,
        'channel_ids': channel_ids,
        'mode': 'webhook' if secret else 'polling'
    }, 'ready'


def _trim_jobs(user_id=None):
    with jobs_lock:
        while len(jobs) > MAX_RETAINED_JOBS:
            removable_id = next((
                job_id for job_id, job in jobs.items()
                if job['status'] not in {'queued', 'running'}
                and job.get('owner_id') == user_id
            ), None)
            if removable_id is None:
                removable_id = next((
                    job_id for job_id, job in jobs.items()
                    if job['status'] not in {'queued', 'running'}
                ), None)
            if removable_id is None:
                return
            del jobs[removable_id]


def _purge_expired_user_analyses(user_id):
    expired_ids = auth_store.prune_expired_analyses(user_id)
    if expired_ids:
        with jobs_lock:
            for analysis_id in expired_ids:
                job = jobs.get(analysis_id)
                if job and job.get('owner_id') == user_id:
                    jobs.pop(analysis_id, None)
    return expired_ids


def _remove_upload_path(path):
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _run_analysis(job_id, file_path):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            _remove_upload_path(file_path)
            return
        job['status'] = 'running'
        job['started_at'] = datetime.now().astimezone().isoformat()
        owner_id = job.get('owner_id')
        started_at = job['started_at']
    auth_store.update_analysis_job(
        job_id, 'running', started_at=started_at
    )

    try:
        current_analyser = _get_analyser()
        success = current_analyser.explore(str(file_path))
        if not success:
            detail = current_analyser.analysis_stats.get('error')
            raise RuntimeError(detail or 'Не удалось обработать файл экспорта')

        model = current_analyser.model
        model_labels = list(model.labels)
        label_sources = _analysis_label_sources(model)
        messages = []
        for index, message in enumerate(current_analyser.messages):
            probabilities = current_analyser.probas[index]
            classification = current_analyser.classifications[index]
            messages.append({
                'index': index,
                'sender': message.get('sender') or 'Неизвестный',
                'text': message.get('text') or '',
                'timestamp': message.get('timestamp') or '',
                'page': message.get('page'),
                'prediction': classification['prediction'],
                'confidence': classification['confidence'],
                'is_toxic': classification['is_toxic'],
                'category_matches': classification['category_matches'],
                'probabilities': {
                    label: float(probability)
                    for label, probability in zip(model_labels, probabilities)
                },
                'sentiment': (
                    current_analyser.sentiments[index].get('sentiment', '')
                    if index < len(current_analyser.sentiments) else ''
                )
            })
        extremism_target_summary = (
            _classify_analysis_messages_with_target(messages)
        )

        with jobs_lock:
            stats = dict(current_analyser.analysis_stats)
            stats.update(_classification_summary(messages))
            if job_id in jobs:
                completed_job = {
                    **jobs[job_id],
                    'status': 'completed',
                    'completed_at': datetime.now().isoformat(),
                    'stats': stats,
                    'labels': model_labels,
                    'label_sources': label_sources,
                    'category_thresholds': getattr(
                        model, 'category_thresholds', {}
                    ),
                    'category_threshold_metadata': getattr(
                        model, 'category_threshold_metadata', {}
                    ),
                    'category_threshold_calibration': getattr(
                        model, 'category_threshold_calibration', {}
                    ),
                    'extremism_target': extremism_target_summary,
                    'messages': messages,
                    'model': _selected_model_name()
                }
                auth_store.save_analysis(completed_job)
                jobs[job_id].update({
                    key: value for key, value in completed_job.items()
                    if key != 'owner_id'
                })
        if owner_id is not None:
            _purge_expired_user_analyses(owner_id)
    except Exception as error:
        logging.exception("Ошибка фонового анализа %s", job_id)
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id].update({
                    'status': 'failed',
                    'completed_at': datetime.now().astimezone().isoformat(),
                    'error': str(error)
                })
        auth_store.update_analysis_job(
            job_id,
            'failed',
            started_at=started_at,
            completed_at=datetime.now().astimezone().isoformat(),
            error=str(error)
        )
    finally:
        try:
            _remove_upload_path(file_path)
        except OSError:
            logging.exception("Не удалось удалить временную загрузку %s", file_path)
        with jobs_lock:
            owner_id = jobs.get(job_id, {}).get('owner_id')
        _trim_jobs(owner_id)


def recover_analysis_queue():
    recovered_jobs, abandoned_uploads = auth_store.recover_analysis_jobs()
    for job in abandoned_uploads:
        try:
            _remove_upload_path(job['file_path'])
        except OSError:
            logging.exception(
                'Не удалось удалить незавершённую загрузку %s',
                job['file_path']
            )
    for job in recovered_jobs:
        file_path = Path(job['file_path'])
        if not file_path.exists() or not (
            file_path.is_file() or file_path.is_dir()
        ):
            auth_store.update_analysis_job(
                job['id'],
                'failed',
                completed_at=datetime.now().astimezone().isoformat(),
                error='Файл задачи отсутствует после перезапуска приложения.'
            )
            continue
        runtime_job = {
            key: job[key]
            for key in ('id', 'owner_id', 'filename', 'status', 'created_at')
        }
        with jobs_lock:
            jobs[job['id']] = runtime_job
        executor.submit(_run_analysis, job['id'], file_path)


@app.post('/api/auth/register', status_code=201)
def register(credentials: AuthCredentials, response: Response):
    try:
        user = auth_store.create_user(credentials.username, credentials.password)
    except auth_store.DuplicateUsernameError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    token = auth_store.create_session(user['id'])
    _set_session_cookie(response, token)
    return {'user': user}


@app.post('/api/auth/login')
def login(
    credentials: AuthCredentials,
    request: Request,
    response: Response
):
    address = _client_address(request)
    if _is_auth_rate_limited(address):
        raise HTTPException(
            status_code=429,
            detail='Слишком много неудачных попыток. Попробуйте позже.'
        )

    user = auth_store.authenticate_user(
        credentials.username, credentials.password
    )
    if user is None:
        _record_auth_failure(address)
        raise HTTPException(
            status_code=401,
            detail='Неверное имя пользователя или пароль.'
        )

    _clear_auth_failures(address)
    token = auth_store.create_session(user['id'])
    _set_session_cookie(response, token)
    return {'user': user}


@app.get('/api/auth/me')
def current_user(user=Depends(get_current_user)):
    return {'user': user}


@app.post('/api/auth/logout')
def logout(request: Request, response: Response):
    auth_store.revoke_session(request.cookies.get(SESSION_COOKIE_NAME))
    response.delete_cookie(
        SESSION_COOKIE_NAME,
        secure=AUTH_COOKIE_SECURE,
        httponly=True,
        samesite='strict',
        path='/'
    )
    return {'status': 'logged_out'}


@app.get('/api/auth/users')
def get_users(user=Depends(get_current_user)):
    if user['role'] != 'admin':
        raise HTTPException(
            status_code=403,
            detail='Управление аккаунтами доступно только администратору.'
        )
    return {'users': auth_store.list_users()}


@app.delete('/api/auth/users/{user_id}')
def remove_user(user_id: int, user=Depends(get_current_user)):
    if user['role'] != 'admin':
        raise HTTPException(
            status_code=403,
            detail='Удалять аккаунты может только администратор.'
        )
    if user_id == user['id']:
        raise HTTPException(
            status_code=409,
            detail='Администратор не может удалить собственный аккаунт.'
        )

    with jobs_lock:
        persisted_analyses = auth_store.count_analyses(user_id)
        stored_jobs = auth_store.list_analysis_jobs(user_id)
        if not auth_store.delete_user(user_id):
            raise HTTPException(
                status_code=404,
                detail='Пользователь не найден или это аккаунт администратора.'
            )
        removed_jobs = [
            job_id for job_id, job in jobs.items()
            if job.get('owner_id') == user_id
        ]
        for job_id in removed_jobs:
            jobs.pop(job_id, None)
    for stored_job in stored_jobs:
        try:
            _remove_upload_path(stored_job['file_path'])
        except OSError:
            logging.exception(
                'Не удалось удалить файл задачи удалённого пользователя: %s',
                stored_job['file_path']
            )

    return {
        'status': 'deleted',
        'removed_analyses': max(persisted_analyses, len(removed_jobs))
    }


@app.get('/api/health')
def health():
    return {
        'status': 'ok',
        'model': _selected_model_name(),
        'max_upload_bytes': MAX_UPLOAD_BYTES
    }


@app.get('/api/extremism/status')
def extremism_classifier_status(user=Depends(get_current_user)):
    target_model = _load_extremism_target_model()
    miws_subtype_model = _load_miws_subtype_model()
    target_classifier = {
        'status': 'active' if target_model is not None else 'not_trained',
        'model': (
            target_model.metadata['model_name']
            if target_model is not None else None
        ),
        'labels': (
            list(target_model.metadata.get(
                'target_labels',
                extremism_target.TARGET_LABELS
            ))
            if target_model is not None
            else list(extremism_target.TARGET_LABELS)
        ),
        'scope': (
            target_model.metadata.get('scope')
            if target_model is not None else None
        ),
        'evaluation_kind': (
            target_model.metadata.get('evaluation_kind')
            if target_model is not None else None
        ),
        'experimental': target_model is not None,
        'validation_independent': (
            target_model.metadata.get('validation', {}).get(
                'independent',
                False
            )
            if target_model is not None else False
        ),
        'benchmark_validation_macro_f1': (
            _target_validation_metrics(target_model.metadata).get(
                'macro_f1_mean'
            )
            if target_model is not None else None
        ),
        'extremism_decision_threshold': (
            target_model.metadata.get('decision_thresholds', {}).get(
                'extremism_candidate'
            )
            if target_model is not None else None
        ),
        'source_held_out_test_macro_f1': (
            (
                target_model.metadata.get('source_held_out_test', {})
                .get('metrics') or {}
            ).get('macro_f1')
            if target_model is not None else None
        ),
        'source_held_out_test_extremism_metrics': (
            (
                (
                    target_model.metadata.get('source_held_out_test', {})
                    .get('metrics') or {}
                ).get('classification_report') or {}
            ).get('extremism_candidate')
            if target_model is not None else None
        ),
        'aggregate_class': {
            'label': extremism_target.EXTREMIST_RELATED_LABEL,
            'source_labels': sorted(
                extremism_target.EXTREMIST_RELATED_SOURCE_LABELS
            )
        },
        'miws_subtypes': {
            'status': (
                'active' if miws_subtype_model is not None else 'not_trained'
            ),
            'model': (
                miws_subtype_model.metadata['model_name']
                if miws_subtype_model is not None else None
            ),
            'labels': list(extremism_target.MIWS_SUBTYPE_LABELS),
            'reason': (
                'Модель подтипов обучается отдельно на MIWS и при наличии '
                'артефакта применяется только к агрегированным кандидатам. '
                'Подтипы остаются слабыми сигналами и требуют ручной проверки.'
            )
        }
    }
    safety_pilot = {
        'status': 'disabled',
        'model': None,
        'internal_macro_f1': None,
        'internal_validation_independent': False,
        'independent_expert_test': 'not_run'
    }
    status = (
        'target_classifier_active'
        if target_model is not None else
        'not_configured'
    )
    return {
        'domain': 'extremism_content',
        'status': status,
        'model': (
            target_model.metadata['model_name']
            if target_model is not None else None
        ),
        'reuses_toxicity_model': False,
        'automatic_actions': False,
        'internal_macro_f1': None,
        'internal_validation_independent': False,
        'independent_expert_test': 'not_run',
        'target_classifier': target_classifier,
        'safety_pilot': safety_pilot,
        'disclaimer': (
            'Целевые предсказания являются экспериментальными сигналами '
            'и требуют ручной проверки; они не являются юридической оценкой.'
        )
    }


@app.get('/api/telegram/status')
def telegram_status(user=Depends(get_current_user)):
    configuration, status = _telegram_configuration()
    api_id = os.environ.get('TOXISCOPE_TELEGRAM_API_ID', '').strip()
    api_hash = os.environ.get('TOXISCOPE_TELEGRAM_API_HASH', '').strip()
    public_parser_configured = (
        api_id.isdecimal()
        and len(api_id) <= 10
        and int(api_id) > 0
        and re.fullmatch(r'[A-Fa-f0-9]{32}', api_hash) is not None
    )
    return {
        'enabled': configuration is not None,
        'status': status,
        'mode': configuration['mode'] if configuration else None,
        'source': 'Telegram Bot API',
        'accepted_updates': ['channel_post'],
        'allowed_channel_count': (
            len(configuration['channel_ids']) if configuration else 0
        ),
        'public_parser_configured': public_parser_configured,
        'public_source_count': len(
            auth_store.list_telegram_public_sources(user['id'])
        )
    }


@app.post('/api/telegram/public-export')
def export_public_telegram_html(
    request: TelegramWebExportRequest,
    _user=Depends(get_current_user)
):
    try:
        posts = telegram_web_parser.collect_posts(
            request.username,
            limit=request.limit
        )
    except urllib.error.HTTPError as error:
        status_code = 429 if error.code == 429 else 502
        raise HTTPException(
            status_code=status_code,
            detail=(
                'Telegram не предоставил публичную страницу '
                f'(HTTP {error.code}). Попробуйте позже.'
            )
        ) from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise HTTPException(
            status_code=502,
            detail=(
                'Не удалось получить публичную страницу Telegram. '
                'Проверьте подключение к интернету и попробуйте позже.'
            )
        ) from error

    if not posts:
        raise HTTPException(
            status_code=404,
            detail=(
                'На публичной странице не найдено текстовых публикаций.'
            )
        )

    content = telegram_web_parser.render_html(
        request.username,
        posts
    )
    filename = f'telegram_{request.username}.html'
    return Response(
        content=content,
        media_type='text/html',
        headers={
            'X-Telegram-Post-Count': str(len(posts))
        }
    )


@app.get('/api/telegram/sources')
def list_telegram_public_sources(user=Depends(get_current_user)):
    return {
        'sources': auth_store.list_telegram_public_sources(user['id'])
    }


@app.post('/api/telegram/sources', status_code=201)
def add_telegram_public_source(
    source: TelegramPublicSourceRequest,
    user=Depends(get_current_user)
):
    saved_source = auth_store.add_telegram_public_source(
        user['id'], source.username
    )
    if saved_source is None:
        raise HTTPException(
            status_code=409,
            detail='Этот публичный канал уже добавлен.'
        )
    return {'source': saved_source}


@app.delete('/api/telegram/sources/{source_id}')
def remove_telegram_public_source(
    source_id: int,
    user=Depends(get_current_user)
):
    if not auth_store.remove_telegram_public_source(source_id, user['id']):
        raise HTTPException(
            status_code=404,
            detail='Источник не найден.'
        )
    return {'status': 'deleted'}


@app.post('/api/telegram/webhook')
async def receive_telegram_update(request: Request):
    configured_secret = os.environ.get(
        'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET', ''
    ).strip()
    if not configured_secret:
        raise HTTPException(
            status_code=503,
            detail='Интеграция Telegram не настроена.'
        )
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,256}', configured_secret):
        raise HTTPException(
            status_code=503,
            detail='Секрет webhook настроен в неверном формате.'
        )
    supplied_secret = request.headers.get(
        'X-Telegram-Bot-Api-Secret-Token', ''
    )
    if (
        not supplied_secret.isascii()
        or not hmac.compare_digest(supplied_secret, configured_secret)
    ):
        raise HTTPException(status_code=401, detail='Неверный секрет webhook.')

    configuration, status = _telegram_configuration()
    if configuration is None or configuration['mode'] != 'webhook':
        raise HTTPException(
            status_code=503,
            detail=f'Интеграция Telegram не готова: {status}.'
        )

    content_length = request.headers.get('content-length')
    if content_length:
        try:
            declared_size = int(content_length)
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail='Неверный размер тела webhook.'
            ) from error
        if declared_size < 0 or declared_size > TELEGRAM_WEBHOOK_MAX_BYTES:
            raise HTTPException(
                status_code=413,
                detail='Тело webhook превышает допустимый размер.'
            )

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > TELEGRAM_WEBHOOK_MAX_BYTES:
            raise HTTPException(
                status_code=413,
                detail='Тело webhook превышает допустимый размер.'
            )
        body.extend(chunk)
    try:
        update = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise HTTPException(
            status_code=400,
            detail='Webhook содержит некорректный JSON.'
        ) from error
    if not isinstance(update, dict):
        raise HTTPException(
            status_code=400,
            detail='Webhook должен содержать объект Telegram Update.'
        )

    message = update.get('channel_post')
    if not isinstance(message, dict):
        return {'status': 'ignored', 'reason': 'unsupported_update'}
    chat = message.get('chat')
    if not isinstance(chat, dict) or chat.get('type') != 'channel':
        return {'status': 'ignored', 'reason': 'unsupported_chat'}
    channel_id = chat.get('id')
    message_id = message.get('message_id')
    if (
        not isinstance(channel_id, int) or isinstance(channel_id, bool)
        or channel_id not in configuration['channel_ids']
    ):
        return {'status': 'ignored', 'reason': 'channel_not_allowed'}
    if not isinstance(message_id, int) or isinstance(message_id, bool):
        return {'status': 'ignored', 'reason': 'invalid_message_id'}

    text = message.get('text') or message.get('caption')
    if not isinstance(text, str) or not text.strip():
        return {'status': 'ignored', 'reason': 'no_text'}
    text = text.strip()
    if len(text) > 5000:
        logging.warning(
            'Telegram channel post skipped because it exceeds the text limit '
            '(channel_id=%s, message_id=%s)',
            channel_id,
            message_id
        )
        return {'status': 'ignored', 'reason': 'message_too_long'}

    context_parts = [f'Telegram channel ID: {channel_id}']
    title = chat.get('title')
    if isinstance(title, str) and title.strip():
        context_parts.append(f'Канал: {title.strip()[:500]}')
    published = message.get('date')
    if isinstance(published, int) and not isinstance(published, bool):
        try:
            published_at = datetime.fromtimestamp(
                published, tz=timezone.utc
            ).isoformat()
            context_parts.append(f'Опубликовано: {published_at}')
        except (OverflowError, OSError, ValueError):
            logging.warning(
                'Telegram channel post has an invalid timestamp '
                '(channel_id=%s, message_id=%s)',
                channel_id,
                message_id
            )

    created, _ = auth_store.create_review_items(
        configuration['owner']['id'],
        [{
            'source': f'telegram:{channel_id}',
            'event_id': str(message_id),
            'text': text,
            'context': '; '.join(context_parts)
        }]
    )
    return {'status': 'accepted', 'created': created}


@app.get('/api/training/status')
def training_status(user=Depends(get_current_user)):
    if not TRAINING_STATUS_PATH.is_file():
        return {
            'status': 'unknown',
            'message': 'Этот запуск обучения не публикует сведения о прогрессе.'
        }
    try:
        status = json.loads(TRAINING_STATUS_PATH.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        logging.exception('Не удалось прочитать состояние обучения')
        raise HTTPException(
            status_code=503,
            detail='Не удалось прочитать файл состояния обучения.'
        ) from error
    if not isinstance(status, dict):
        raise HTTPException(
            status_code=503,
            detail='Файл состояния обучения содержит неверный формат.'
        )
    updated_at = status.get('updated_at')
    if updated_at:
        try:
            updated_time = datetime.fromisoformat(updated_at)
            status['age_seconds'] = max(
                0,
                int((datetime.now(updated_time.tzinfo) - updated_time).total_seconds())
            )
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=503,
                detail='В файле состояния обучения указана неверная дата.'
            )
    return status


@app.get('/api/privacy/settings')
def get_privacy_settings(user=Depends(get_current_user)):
    _purge_expired_user_analyses(user['id'])
    return {'retention_days': auth_store.get_retention_days(user['id'])}


@app.put('/api/privacy/settings')
def update_privacy_settings(
    settings: PrivacySettings,
    user=Depends(get_current_user)
):
    try:
        expired_ids = auth_store.set_retention_days(
            user['id'], settings.retention_days
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    with jobs_lock:
        for analysis_id in expired_ids:
            job = jobs.get(analysis_id)
            if job and job.get('owner_id') == user['id']:
                jobs.pop(analysis_id, None)
    return {
        'retention_days': settings.retention_days,
        'removed_analyses': len(expired_ids)
    }


@app.delete('/api/privacy/analyses')
def delete_all_user_analyses(user=Depends(get_current_user)):
    with jobs_lock:
        stored_jobs = auth_store.list_analysis_jobs(user['id'])
        if any(
            job['status'] in {'uploading', 'queued', 'running'}
            for job in stored_jobs
        ) or any(
            job.get('owner_id') == user['id']
            and job.get('status') in {'queued', 'running'}
            for job in jobs.values()
        ):
            raise HTTPException(
                status_code=409,
                detail='Дождитесь завершения анализа перед очисткой истории.'
            )
        removed_ids = set(auth_store.delete_all_analyses(user['id']))
        deleted_jobs = auth_store.delete_all_analysis_jobs(user['id'])
        removed_ids.update(job['id'] for job in deleted_jobs)
        for analysis_id, job in list(jobs.items()):
            if (
                job.get('owner_id') == user['id']
                and job.get('status') not in {'queued', 'running'}
            ):
                removed_ids.add(analysis_id)
                jobs.pop(analysis_id, None)
    for job in deleted_jobs:
        try:
            _remove_upload_path(job['file_path'])
        except OSError:
            logging.exception(
                'Не удалось удалить файл задачи при очистке истории: %s',
                job['file_path']
            )
    return {'status': 'deleted', 'removed_analyses': len(removed_ids)}


@app.post('/api/review/events', status_code=201)
def ingest_review_events(
    batch: ReviewEventBatch,
    user=Depends(get_current_user)
):
    created, items = auth_store.create_review_items(
        user['id'],
        [event.model_dump() for event in batch.events]
    )
    return {
        'created': created,
        'items': [_review_item_payload(item) for item in items],
        'note': (
            'Все сообщения требуют проверки человеком. Если пилотная '
            'модель установлена, её экспериментальный сигнал не является '
            'экспертной или юридической оценкой.'
        )
    }


@app.get('/api/review/items')
def get_review_items(
    status: Literal['pending', 'reviewed'] | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=100),
    user=Depends(get_current_user)
):
    total, items = auth_store.list_review_items(
        user['id'],
        status=status,
        limit=page_size,
        offset=(page - 1) * page_size
    )
    return {
        'items': [_review_item_payload(item) for item in items],
        'page': page,
        'page_size': page_size,
        'total': total,
        'total_pages': max(1, (total + page_size - 1) // page_size)
    }


@app.get('/api/review/annotations/export')
def export_review_annotations(user=Depends(get_current_user)):
    annotations = auth_store.list_review_annotations(user['id'])
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow([
        'record_id',
        'source_group',
        'text',
        'context',
        'annotation_label',
        'annotation_note',
        'reviewed_at'
    ])
    for annotation in annotations:
        writer.writerow([
            annotation['record_id'],
            annotation['source_group'],
            spreadsheet_safe_value(annotation['text']),
            spreadsheet_safe_value(annotation['context']),
            annotation['annotation_label'],
            spreadsheet_safe_value(annotation['annotation_note']),
            spreadsheet_safe_value(annotation['reviewed_at'])
        ])
    body = '\ufeff' + output.getvalue()
    return StreamingResponse(
        iter([body]),
        media_type='text/csv; charset=utf-8',
        headers={
            'Content-Disposition':
                'attachment; filename="toxiscope-review-annotations.csv"'
        }
    )


@app.get('/api/review/items/{item_id}')
def get_review_item(item_id: str, user=Depends(get_current_user)):
    item = auth_store.get_review_item(item_id, user['id'])
    if item is None:
        raise HTTPException(status_code=404, detail='Запись не найдена')
    return {'item': _review_item_payload(item)}


@app.patch('/api/review/items/{item_id}')
def review_item(
    item_id: str,
    review: ReviewDecision,
    user=Depends(get_current_user)
):
    item = auth_store.update_review_item(
        item_id,
        user['id'],
        review.decision,
        review.note.strip(),
        review.annotation_label
    )
    if item is None:
        raise HTTPException(status_code=404, detail='Запись не найдена')
    return {'item': _review_item_payload(item)}


@app.delete('/api/review/items')
def clear_review_queue(user=Depends(get_current_user)):
    return {
        'status': 'deleted',
        'removed_items': auth_store.delete_all_review_items(user['id'])
    }


@app.post('/api/analyses', status_code=202)
async def create_analysis(
    file: UploadFile | None = File(None),
    files: list[UploadFile] | None = File(None),
    user=Depends(get_current_user)
):
    uploads = [file] if file is not None else (files or [])
    if not uploads:
        raise HTTPException(
            status_code=422,
            detail='Выберите файл или папку с файлами для анализа.'
        )
    if len(uploads) > MAX_UPLOAD_FILES:
        for upload in uploads:
            await upload.close()
        raise HTTPException(
            status_code=413,
            detail=f'За один раз можно загрузить не более {MAX_UPLOAD_FILES} файлов.'
        )

    supported_extensions = {
        '.html', '.json', '.csv', '.pdf', '.docx', '.txt'
    }
    accepted_uploads = []
    for upload in uploads:
        filename = upload.filename or ''
        suffix = Path(PureWindowsPath(filename).name).suffix.lower()
        if suffix in supported_extensions:
            accepted_uploads.append(upload)
        elif file is not None:
            await upload.close()
            raise HTTPException(
                status_code=415,
                detail=(
                    'Поддерживаются Telegram HTML/JSON, CSV и документы '
                    'PDF, DOCX, TXT.'
                )
            )
        else:
            await upload.close()

    if not accepted_uploads:
        raise HTTPException(
            status_code=415,
            detail=(
                'В выбранных файлах не найдено Telegram HTML/JSON или '
                'CSV-документов и PDF, DOCX, TXT.'
            )
        )

    job_id = uuid.uuid4().hex
    is_batch = file is None
    upload_dir = UPLOAD_DIR / job_id
    if is_batch:
        file_path = upload_dir
        folder_name = next((
            PurePosixPath(upload.filename.replace('\\', '/')).parts[0]
            for upload in accepted_uploads
            if upload.filename and len(
                PurePosixPath(upload.filename.replace('\\', '/')).parts
            ) > 1
        ), '')
        original_name = (
            f'{folder_name} ({len(accepted_uploads)} файлов)'
            if folder_name else f'Набор файлов ({len(accepted_uploads)})'
        )
    else:
        original_name = PureWindowsPath(
            accepted_uploads[0].filename or ''
        ).name
        file_path = UPLOAD_DIR / f'{job_id}{Path(original_name).suffix.lower()}'
    job = {
        'id': job_id,
        'owner_id': user['id'],
        'filename': original_name,
        'file_path': str(file_path),
        'status': 'uploading',
        'created_at': datetime.now().astimezone().isoformat()
    }
    size = 0
    reserved = False
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        if not auth_store.reserve_analysis_job(job, MAX_PENDING_JOBS):
            raise HTTPException(
                status_code=429,
                detail='Очередь анализа заполнена. Дождитесь завершения текущих задач.'
            )
        reserved = True
        with jobs_lock:
            jobs[job_id] = {
                key: value for key, value in job.items()
                if key != 'file_path'
            }
        if is_batch:
            upload_dir.mkdir()
        for upload in accepted_uploads:
            if is_batch:
                raw_name = (upload.filename or '').replace('\\', '/')
                relative_path = PurePosixPath(raw_name)
                if (
                    not raw_name
                    or relative_path.is_absolute()
                    or PureWindowsPath(raw_name).drive
                    or any(part in {'', '..'} for part in relative_path.parts)
                ):
                    raise HTTPException(
                        status_code=400,
                        detail='В имени одного из загруженных файлов указан неверный путь.'
                    )
                destination_path = upload_dir.joinpath(*relative_path.parts)
                destination_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                destination_path = file_path
            if destination_path.exists():
                raise HTTPException(
                    status_code=400,
                    detail='В наборе повторяется путь к файлу.'
                )
            with destination_path.open('wb') as destination:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail='Общий размер выбранных файлов превышает лимит 50 МБ.'
                        )
                    destination.write(chunk)
        auth_store.update_analysis_job(job_id, 'queued')
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]['status'] = 'queued'
    except Exception:
        if file_path.exists():
            _remove_upload_path(file_path)
        with jobs_lock:
            jobs.pop(job_id, None)
        if reserved:
            auth_store.delete_analysis_job(job_id, user['id'])
        raise
    finally:
        for upload in uploads:
            await upload.close()

    executor.submit(_run_analysis, job_id, file_path)
    _trim_jobs(user['id'])
    return {'id': job_id, 'status': 'queued'}


@app.get('/api/analyses')
def list_analyses(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    user=Depends(get_current_user)
):
    _purge_expired_user_analyses(user['id'])
    total, analyses = auth_store.list_analyses(
        user['id'],
        limit=page_size,
        offset=(page - 1) * page_size
    )
    return {
        'analyses': analyses,
        'page': page,
        'page_size': page_size,
        'total': total,
        'total_pages': max(1, (total + page_size - 1) // page_size)
    }


@app.delete('/api/analyses/{job_id}')
def delete_analysis(job_id: str, user=Depends(get_current_user)):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is not None and job.get('owner_id') != user['id']:
            raise HTTPException(status_code=404, detail='Задача не найдена')
        if job is not None and job['status'] in {'queued', 'running'}:
            raise HTTPException(
                status_code=409,
                detail='Нельзя удалить анализ, который ещё выполняется.'
            )
        stored_job = auth_store.get_analysis_job(job_id, user['id'])
        if stored_job and stored_job['status'] in {
            'uploading', 'queued', 'running'
        }:
            raise HTTPException(
                status_code=409,
                detail='Нельзя удалить анализ, который ещё выполняется.'
            )
        deleted_job = auth_store.delete_analysis_job(job_id, user['id'])
        if deleted_job:
            _remove_upload_path(deleted_job['file_path'])
        deleted = bool(deleted_job) or auth_store.delete_analysis(
            job_id, user['id']
        )
        if job is not None:
            jobs.pop(job_id, None)
            deleted = True
    if not deleted:
        raise HTTPException(status_code=404, detail='Задача не найдена')
    return {'status': 'deleted'}


@app.get('/api/analyses/{job_id}')
def get_analysis(
    job_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=100),
    query: str = Query('', max_length=200),
    category: str = Query('', max_length=100),
    target_class: str = Query('', max_length=50),
    destructive_only: bool = Query(False),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    sender: str = Query('', max_length=200),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    sort: str = Query('original', pattern='^(original|confidence_desc|confidence_asc)$'),
    user=Depends(get_current_user)
):
    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status_code=422,
            detail='Начальная дата не может быть позже конечной даты'
        )
    if target_class and not _is_valid_target_filter(target_class):
        raise HTTPException(
            status_code=422,
            detail='Неизвестная метка целевого классификатора.'
        )
    _purge_expired_user_analyses(user['id'])
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            job = auth_store.get_analysis_job(job_id, user['id'])
            if job is not None:
                job.pop('file_path', None)
        if job is None:
            job = auth_store.get_analysis(job_id, user['id'])
        if job is None or job.get('owner_id') != user['id']:
            raise HTTPException(status_code=404, detail='Задача не найдена')
        response = {
            key: value for key, value in job.items()
            if key not in {'messages', 'owner_id'}
        }
        messages = list(job.get('messages', []))
        labels = list(job.get('labels', []))

    if response['status'] != 'completed':
        return response

    current_target = response.get('extremism_target') or {}
    has_csv_review_messages = any(
        isinstance(message.get('metadata'), dict)
        and message['metadata'].get('type') == 'csv_review_examples'
        for message in messages
    )
    if (
        has_csv_review_messages
        and current_target.get('status') in (
            None,
            'not_trained',
            'not_evaluated',
            'unavailable'
        )
    ):
        messages = [dict(message) for message in messages]
        target_summary = _classify_analysis_messages_with_target(messages)
        response['extremism_target'] = target_summary
        updated_job = {
            **job,
            'messages': messages,
            'extremism_target': target_summary
        }
        auth_store.save_analysis(updated_job)
        with jobs_lock:
            if job_id in jobs and jobs[job_id].get('owner_id') == user['id']:
                jobs[job_id].update({
                    'messages': messages,
                    'extremism_target': target_summary
                })

    if category:
        category_names = [
            name.strip() for name in category.split(',')
            if name.strip()
        ]
        messages = [
            row for row in messages
            if any(
                _message_has_category(row, category_name)
                for category_name in category_names
            )
        ]
    if destructive_only:
        messages = [
            row for row in messages
            if _message_is_toxic(row)
        ]
    if target_class:
        messages = [
            row for row in messages
            if _target_result_matches_class(row, target_class)
        ]
    if sender:
        messages = [row for row in messages if row['sender'] == sender]
    if date_from or date_to:
        filtered_by_date = []
        for row in messages:
            message_date = _message_date(row.get('timestamp'))
            if message_date is None:
                continue
            if date_from and message_date < date_from:
                continue
            if date_to and message_date > date_to:
                continue
            filtered_by_date.append(row)
        messages = filtered_by_date
    messages = [
        row for row in messages
        if row['confidence'] >= min_confidence
    ]
    normalized_query = query.casefold().strip()
    if normalized_query:
        messages = [
            row for row in messages
            if normalized_query in row['text'].casefold()
            or normalized_query in row['sender'].casefold()
        ]

    if sort == 'confidence_desc':
        messages.sort(
            key=lambda row: float(row.get('confidence') or 0),
            reverse=True
        )
    elif sort == 'confidence_asc':
        messages.sort(
            key=lambda row: float(row.get('confidence') or 0)
        )

    total = len(messages)
    all_messages = job.get('messages', [])
    positions = {row['index']: index for index, row in enumerate(all_messages)}
    offset = (page - 1) * page_size
    page_messages = [
        dict(message) for message in messages[offset:offset + page_size]
    ]
    for message in page_messages:
        position = positions.get(message['index'])
        if position is None:
            message['context'] = {'previous': None, 'next': None}
            continue
        message['context'] = {
            'previous': (
                _context_message(all_messages[position - 1])
                if position > 0 else None
            ),
            'next': (
                _context_message(all_messages[position + 1])
                if position + 1 < len(all_messages) else None
            )
        }
    response.update({
        'labels': labels,
        'available_senders': sorted({
            row['sender'] for row in all_messages
        }, key=str.casefold),
        'total_filtered': total,
        'page': page,
        'page_size': page_size,
        'min_confidence': min_confidence,
        'total_pages': max(1, (total + page_size - 1) // page_size),
        'messages': page_messages
    })
    return response


@app.post('/api/analyses/{job_id}/target-classification')
def reclassify_analysis_target(job_id: str, user=Depends(get_current_user)):
    _purge_expired_user_analyses(user['id'])
    with jobs_lock:
        job = jobs.get(job_id)
        if job is not None and job.get('owner_id') != user['id']:
            job = None
        if job is not None:
            job = dict(job)
    if job is None:
        job = auth_store.get_analysis(job_id, user['id'])
    if job is None or job.get('owner_id') != user['id']:
        raise HTTPException(status_code=404, detail='Задача не найдена')
    if job.get('status') != 'completed':
        raise HTTPException(
            status_code=409,
            detail='Нельзя повторить целевой анализ до завершения основной задачи.'
        )

    messages = [dict(message) for message in job.get('messages', [])]
    target_summary = _classify_analysis_messages_with_target(messages)
    updated_job = {
        **job,
        'messages': messages,
        'extremism_target': target_summary
    }
    auth_store.save_analysis(updated_job)
    with jobs_lock:
        if job_id in jobs and jobs[job_id].get('owner_id') == user['id']:
            jobs[job_id].update({
                'messages': messages,
                'extremism_target': target_summary
            })
    return {'extremism_target': target_summary}


@app.get('/api/analyses/{job_id}/export')
def export_analysis(
    job_id: str,
    format: str = Query('csv', pattern='^(csv|json)$'),
    query: str = Query('', max_length=200),
    category: str = Query('', max_length=100),
    target_class: str = Query('', max_length=50),
    destructive_only: bool = Query(False),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    sender: str = Query('', max_length=200),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    sort: str = Query('original', pattern='^(original|confidence_desc|confidence_asc)$'),
    user=Depends(get_current_user)
):
    _purge_expired_user_analyses(user['id'])
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None or job.get('owner_id') != user['id']:
            raise HTTPException(status_code=404, detail='Задача не найдена')
        if job['status'] != 'completed':
            raise HTTPException(status_code=409, detail='Анализ ещё не завершён')
        export_data = {
            'filename': job['filename'],
            'model': job['model'],
            'stats': job['stats'],
            'labels': job['labels'],
            'label_sources': job.get('label_sources', {}),
            'category_thresholds': job.get('category_thresholds', {}),
            'category_threshold_metadata': job.get(
                'category_threshold_metadata', {}
            ),
            'category_threshold_calibration': job.get(
                'category_threshold_calibration', {}
            ),
            'extremism_target': job.get('extremism_target'),
            'extremism_pilot': job.get('extremism_pilot'),
            'messages': list(job['messages'])
        }

    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status_code=422,
            detail='Начальная дата не может быть позже конечной даты'
        )
    if target_class and not _is_valid_target_filter(target_class):
        raise HTTPException(
            status_code=422,
            detail='Неизвестная метка целевого классификатора.'
        )
    messages = export_data['messages']
    if category:
        category_names = [
            name.strip() for name in category.split(',')
            if name.strip()
        ]
        messages = [
            row for row in messages
            if any(
                _message_has_category(row, category_name)
                for category_name in category_names
            )
        ]
    if destructive_only:
        messages = [
            row for row in messages
            if _message_is_toxic(row)
        ]
    if target_class:
        messages = [
            row for row in messages
            if _target_result_matches_class(row, target_class)
        ]
    if sender:
        messages = [
            row for row in messages
            if row['sender'] == sender
        ]
    if date_from or date_to:
        messages = [
            row for row in messages
            if _message_date(row.get('timestamp')) is not None
            and (
                date_from is None
                or _message_date(row.get('timestamp')) >= date_from
            )
            and (
                date_to is None
                or _message_date(row.get('timestamp')) <= date_to
            )
        ]
    messages = [
        row for row in messages
        if row['confidence'] >= min_confidence
    ]
    normalized_query = query.casefold().strip()
    if normalized_query:
        messages = [
            row for row in messages
            if normalized_query in row['text'].casefold()
            or normalized_query in row['sender'].casefold()
        ]
    if sort == 'confidence_desc':
        messages.sort(
            key=lambda row: float(row.get('confidence') or 0),
            reverse=True
        )
    elif sort == 'confidence_asc':
        messages.sort(
            key=lambda row: float(row.get('confidence') or 0)
        )
    export_data['messages'] = messages

    safe_filename = Path(export_data['filename']).stem or 'analysis'
    if format == 'json':
        body = json.dumps(export_data, ensure_ascii=False, indent=2)
        media_type = 'application/json; charset=utf-8'
        filename = f'{safe_filename}-analysis.json'
    else:
        output = io.StringIO(newline='')
        writer = csv.writer(output)
        writer.writerow([
            'Index', 'Sender', 'Text', 'Timestamp', 'Prediction',
            'Is toxic', 'Matched categories', 'Confidence', 'Sentiment',
            'Target extremism label', 'Extremist-related class',
            'Target extremism scores', 'Target evidence terms',
            *export_data['labels']
        ])
        for message in export_data['messages']:
            target_result = (
                message.get('extremism_target', {}).get('result') or {}
            )
            aggregate_class = target_result.get('aggregate_class')
            if not isinstance(aggregate_class, dict):
                predicted_label = target_result.get('predicted_label')
                aggregate_class = (
                    extremism_target.aggregate_target_prediction(
                        predicted_label
                    )
                    if predicted_label in extremism_target.TARGET_LABELS
                    else None
                )
            writer.writerow([
                message['index'],
                spreadsheet_safe_value(message['sender']),
                spreadsheet_safe_value(message['text']),
                spreadsheet_safe_value(message['timestamp']),
                message['prediction'],
                message.get('is_toxic', ''),
                json.dumps(
                    message.get('category_matches', []),
                    ensure_ascii=False
                ),
                message['confidence'],
                message['sentiment'],
                target_result.get('predicted_label', ''),
                (
                    aggregate_class.get('label', '')
                    if aggregate_class else ''
                ),
                json.dumps(
                    target_result.get('scores', {}),
                    ensure_ascii=False
                ),
                json.dumps(
                    target_result.get('evidence_terms', []),
                    ensure_ascii=False
                ),
                *(message['probabilities'].get(label, 0)
                  for label in export_data['labels'])
            ])
        body = '\ufeff' + output.getvalue()
        media_type = 'text/csv; charset=utf-8'
        filename = f'{safe_filename}-analysis.csv'

    return StreamingResponse(
        iter([body]),
        media_type=media_type,
        headers={'Content-Disposition': f'attachment; filename="{filename}"'}
    )


if WEB_DIR.is_dir():
    app.mount('/', StaticFiles(directory=WEB_DIR, html=True), name='web')
