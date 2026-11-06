import csv
import io
import logging
import os
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import auth as auth_store
from analyser import Analyser
from report_export import spreadsheet_safe_value


APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR / 'web'
MODEL_DIR = APP_DIR / 'model'
UPLOAD_DIR = APP_DIR / 'runtime_uploads'
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_RETAINED_JOBS = 10
MAX_PENDING_JOBS = 3
DEFAULT_PAGE_SIZE = 30
SESSION_COOKIE_NAME = 'toxiscope_session'
AUTH_COOKIE_SECURE = os.environ.get('TOXISCOPE_COOKIE_SECURE', '').lower() == 'true'
AUTH_FAILURE_LIMIT = 8
AUTH_FAILURE_WINDOW_SECONDS = 15 * 60

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title='ToxiScope — Telegram Conversation Analyzer',
    version='1.0.0'
)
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
    predictions = [
        message['prediction']
        for message in messages
        if str(message.get('text') or '').strip()
    ]
    distribution = dict(Counter(predictions))
    destructive = sum(
        prediction != 'Не токсичность' for prediction in predictions
    )
    classified = len(predictions)
    return {
        'class_distribution': distribution,
        'processed_messages': classified,
        'toxic_messages': destructive,
        'non_toxic_messages': classified - destructive,
        'destructive_messages': destructive,
        'destructive_percentage': (
            destructive / classified * 100 if classified else 0.0
        )
    }


def _selected_model_name():
    if (MODEL_DIR / 'active_toxicity_model').is_dir():
        return 'active local model'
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


def _run_analysis(job_id, file_path):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            file_path.unlink(missing_ok=True)
            return
        job['status'] = 'running'
        job['started_at'] = datetime.now().isoformat()

    try:
        current_analyser = _get_analyser()
        success = current_analyser.explore(str(file_path))
        if not success:
            detail = current_analyser.analysis_stats.get('error')
            raise RuntimeError(detail or 'Не удалось обработать файл экспорта')

        model_labels = list(current_analyser.model.labels)
        messages = []
        for index, message in enumerate(current_analyser.messages):
            probabilities = current_analyser.probas[index]
            messages.append({
                'index': index,
                'sender': message.get('sender') or 'Неизвестный',
                'text': message.get('text') or '',
                'timestamp': message.get('timestamp') or '',
                'prediction': current_analyser.preds[index],
                'confidence': float(np.max(probabilities)),
                'probabilities': {
                    label: float(probability)
                    for label, probability in zip(model_labels, probabilities)
                },
                'sentiment': (
                    current_analyser.sentiments[index].get('sentiment', '')
                    if index < len(current_analyser.sentiments) else ''
                )
            })

        with jobs_lock:
            stats = dict(current_analyser.analysis_stats)
            stats.update(_classification_summary(messages))
            if job_id in jobs:
                jobs[job_id].update({
                    'status': 'completed',
                    'completed_at': datetime.now().isoformat(),
                    'stats': stats,
                    'labels': model_labels,
                    'messages': messages,
                    'model': _selected_model_name()
                })
    except Exception as error:
        logging.exception("Ошибка фонового анализа %s", job_id)
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id].update({
                    'status': 'failed',
                    'completed_at': datetime.now().isoformat(),
                    'error': str(error)
                })
    finally:
        try:
            file_path.unlink(missing_ok=True)
        except OSError:
            logging.exception("Не удалось удалить временный файл %s", file_path)
        with jobs_lock:
            owner_id = jobs.get(job_id, {}).get('owner_id')
        _trim_jobs(owner_id)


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

    return {'status': 'deleted', 'removed_analyses': len(removed_jobs)}


@app.get('/api/health')
def health():
    return {
        'status': 'ok',
        'model': _selected_model_name(),
        'max_upload_bytes': MAX_UPLOAD_BYTES
    }


@app.post('/api/analyses', status_code=202)
async def create_analysis(
    file: UploadFile = File(...),
    user=Depends(get_current_user)
):
    original_name = Path(file.filename or '').name
    suffix = Path(original_name).suffix.lower()
    if suffix not in {'.html', '.json'}:
        await file.close()
        raise HTTPException(
            status_code=415,
            detail='Поддерживаются только файлы Telegram-экспорта .html и .json'
        )

    job_id = uuid.uuid4().hex
    with jobs_lock:
        pending_count = sum(
            job['status'] in {'queued', 'running'} for job in jobs.values()
        )
        if pending_count >= MAX_PENDING_JOBS:
            await file.close()
            raise HTTPException(
                status_code=429,
                detail='Очередь анализа заполнена. Дождитесь завершения текущих задач.'
            )
        jobs[job_id] = {
            'id': job_id,
            'owner_id': user['id'],
            'filename': original_name,
            'status': 'queued',
            'created_at': datetime.now().isoformat()
        }

    file_path = UPLOAD_DIR / f'{job_id}{suffix}'
    size = 0
    try:
        UPLOAD_DIR.mkdir(exist_ok=True)
        with file_path.open('wb') as destination:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail='Файл превышает лимит 50 МБ'
                    )
                destination.write(chunk)
    except Exception:
        file_path.unlink(missing_ok=True)
        with jobs_lock:
            jobs.pop(job_id, None)
        raise
    finally:
        await file.close()

    executor.submit(_run_analysis, job_id, file_path)
    _trim_jobs(user['id'])
    return {'id': job_id, 'status': 'queued'}


@app.get('/api/analyses/{job_id}')
def get_analysis(
    job_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=100),
    query: str = Query('', max_length=200),
    category: str = Query('', max_length=100),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    sender: str = Query('', max_length=200),
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    user=Depends(get_current_user)
):
    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status_code=422,
            detail='Начальная дата не может быть позже конечной даты'
        )
    with jobs_lock:
        job = jobs.get(job_id)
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

    if category:
        messages = [row for row in messages if row['prediction'] == category]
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


@app.get('/api/analyses/{job_id}/export')
def export_analysis(
    job_id: str,
    format: str = Query('csv', pattern='^(csv|json)$'),
    user=Depends(get_current_user)
):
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
            'messages': job['messages']
        }

    safe_filename = Path(export_data['filename']).stem or 'analysis'
    if format == 'json':
        import json

        body = json.dumps(export_data, ensure_ascii=False, indent=2)
        media_type = 'application/json; charset=utf-8'
        filename = f'{safe_filename}-analysis.json'
    else:
        output = io.StringIO(newline='')
        writer = csv.writer(output)
        writer.writerow([
            'Index', 'Sender', 'Text', 'Timestamp', 'Prediction',
            'Confidence', 'Sentiment', *export_data['labels']
        ])
        for message in export_data['messages']:
            writer.writerow([
                message['index'],
                spreadsheet_safe_value(message['sender']),
                spreadsheet_safe_value(message['text']),
                spreadsheet_safe_value(message['timestamp']),
                message['prediction'],
                message['confidence'],
                message['sentiment'],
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
