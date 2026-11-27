from contextlib import contextmanager
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
AUTH_DB_PATH = Path(
    os.environ.get(
        'TOXISCOPE_AUTH_DB_PATH',
        str(APP_DIR / 'data' / 'toxiscope_auth.sqlite3')
    )
)
PASSWORD_HASH_ITERATIONS = 600_000
SESSION_TTL_SECONDS = 14 * 24 * 60 * 60
USERNAME_PATTERN = re.compile(r'^[A-Za-z0-9_-]{3,32}$')
_DUMMY_SALT = bytes.fromhex('d8c6f22a9e3f2d18364ad1927e77b9a1')


class DuplicateUsernameError(ValueError):
    pass


@contextmanager
def _connect():
    connection = sqlite3.connect(AUTH_DB_PATH, timeout=30)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys = ON')
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_auth_db():
    AUTH_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _connect() as connection:
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at INTEGER NOT NULL
            )
            '''
        )
        columns = {
            column['name']
            for column in connection.execute('PRAGMA table_info(users)')
        }
        if 'role' not in columns:
            connection.execute(
                "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'"
            )
        admin_exists = connection.execute(
            "SELECT 1 FROM users WHERE role = 'admin' LIMIT 1"
        ).fetchone()
        if not admin_exists:
            connection.execute(
                '''
                UPDATE users
                SET role = 'admin'
                WHERE id = (SELECT id FROM users ORDER BY id LIMIT 1)
                '''
            )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            )
            '''
        )
        connection.execute(
            'CREATE INDEX IF NOT EXISTS sessions_expires_at ON sessions(expires_at)'
        )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS analysis_history (
                id TEXT PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                model TEXT NOT NULL,
                created_at TEXT NOT NULL,
                completed_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
            '''
        )
        connection.execute(
            '''
            CREATE INDEX IF NOT EXISTS analysis_history_owner_created
            ON analysis_history(owner_id, created_at DESC)
            '''
        )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS analysis_jobs (
                id TEXT PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (status IN ('uploading', 'queued', 'running', 'failed')),
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                error TEXT
            )
            '''
        )
        connection.execute(
            '''
            CREATE INDEX IF NOT EXISTS analysis_jobs_status_created
            ON analysis_jobs(status, created_at)
            '''
        )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS user_settings (
                user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                retention_days INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL
            )
            '''
        )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS review_items (
                id TEXT PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                source TEXT NOT NULL,
                event_id TEXT,
                text TEXT NOT NULL,
                context TEXT NOT NULL DEFAULT '',
                received_at TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (review_status IN ('pending', 'reviewed')),
                decision TEXT,
                note TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT,
                UNIQUE(owner_id, source, event_id)
            )
            '''
        )
        review_columns = {
            column['name']
            for column in connection.execute('PRAGMA table_info(review_items)')
        }
        if 'annotation_label' not in review_columns:
            connection.execute(
                'ALTER TABLE review_items ADD COLUMN annotation_label TEXT'
            )
        connection.execute(
            '''
            CREATE INDEX IF NOT EXISTS review_items_owner_status_received
            ON review_items(owner_id, review_status, received_at DESC)
            '''
        )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS review_source_aliases (
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                source TEXT NOT NULL,
                alias TEXT NOT NULL,
                PRIMARY KEY(owner_id, source),
                UNIQUE(owner_id, alias)
            )
            '''
        )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS telegram_public_sources (
                id INTEGER PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                username TEXT NOT NULL COLLATE NOCASE,
                last_message_id INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(owner_id, username)
            )
            '''
        )
        connection.execute(
            '''
            CREATE TABLE IF NOT EXISTS telegram_public_comment_cursors (
                source_id INTEGER NOT NULL
                    REFERENCES telegram_public_sources(id) ON DELETE CASCADE,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                post_id INTEGER NOT NULL,
                last_comment_id INTEGER NOT NULL DEFAULT 0,
                last_reply_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY(source_id, post_id)
            )
            '''
        )


def create_user(username, password):
    username = username.strip()
    if not USERNAME_PATTERN.fullmatch(username):
        raise ValueError(
            'Имя пользователя должно содержать 3–32 латинских буквы, '
            'цифры, дефис или подчёркивание.'
        )
    if not 12 <= len(password) <= 128:
        raise ValueError('Пароль должен содержать от 12 до 128 символов.')

    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt,
        PASSWORD_HASH_ITERATIONS
    )
    try:
        with _connect() as connection:
            connection.execute('BEGIN IMMEDIATE')
            role = (
                'admin'
                if connection.execute('SELECT 1 FROM users LIMIT 1').fetchone() is None
                else 'user'
            )
            cursor = connection.execute(
                '''
                INSERT INTO users (
                    username, password_salt, password_hash, role, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                ''',
                (username, salt, password_hash, role, int(time.time()))
            )
            return {
                'id': cursor.lastrowid,
                'username': username,
                'role': role
            }
    except sqlite3.IntegrityError as error:
        if 'users.username' in str(error):
            raise DuplicateUsernameError('Это имя пользователя уже занято.') from error
        raise


def authenticate_user(username, password):
    with _connect() as connection:
        user = connection.execute(
            'SELECT id, username, password_salt, password_hash, role FROM users '
            'WHERE username = ? COLLATE NOCASE',
            (username.strip(),)
        ).fetchone()

    salt = user['password_salt'] if user else _DUMMY_SALT
    expected_hash = user['password_hash'] if user else bytes(32)
    actual_hash = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt,
        PASSWORD_HASH_ITERATIONS
    )
    if user is None or not hmac.compare_digest(actual_hash, expected_hash):
        return None
    return {
        'id': user['id'],
        'username': user['username'],
        'role': user['role']
    }


def create_session(user_id):
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with _connect() as connection:
        connection.execute(
            'DELETE FROM sessions WHERE expires_at <= ?',
            (now,)
        )
        connection.execute(
            'INSERT INTO sessions (token_hash, user_id, expires_at, created_at) '
            'VALUES (?, ?, ?, ?)',
            (
                hashlib.sha256(token.encode('ascii')).hexdigest(),
                user_id,
                now + SESSION_TTL_SECONDS,
                now
            )
        )
    return token


def get_user_for_session(token):
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode('utf-8')).hexdigest()
    with _connect() as connection:
        user = connection.execute(
            '''
            SELECT users.id, users.username, users.role
            FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.token_hash = ? AND sessions.expires_at > ?
            ''',
            (token_hash, int(time.time()))
        ).fetchone()
    if user is None:
        return None
    return {
        'id': user['id'],
        'username': user['username'],
        'role': user['role']
    }


def list_users():
    with _connect() as connection:
        rows = connection.execute(
            'SELECT id, username, role, created_at FROM users ORDER BY id'
        ).fetchall()
    return [dict(row) for row in rows]


def get_user_by_username(username):
    with _connect() as connection:
        row = connection.execute(
            'SELECT id, username, role FROM users WHERE username = ? COLLATE NOCASE',
            (username.strip(),)
        ).fetchone()
    return dict(row) if row else None


def delete_user(user_id):
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM users WHERE id = ? AND role != 'admin'",
            (user_id,)
        )
        return cursor.rowcount == 1


def reserve_analysis_job(job, max_pending):
    with _connect() as connection:
        connection.execute('BEGIN IMMEDIATE')
        pending_count = connection.execute(
            '''
            SELECT COUNT(*) FROM analysis_jobs
            WHERE status IN ('uploading', 'queued', 'running')
            '''
        ).fetchone()[0]
        if pending_count >= max_pending:
            return False
        connection.execute(
            '''
            INSERT INTO analysis_jobs (
                id, owner_id, filename, file_path, status, created_at
            )
            VALUES (?, ?, ?, ?, 'uploading', ?)
            ''',
            (
                job['id'],
                job['owner_id'],
                job['filename'],
                job['file_path'],
                job['created_at']
            )
        )
    return True


def update_analysis_job(
    job_id,
    status,
    started_at=None,
    completed_at=None,
    error=None
):
    if status not in {'uploading', 'queued', 'running', 'failed'}:
        raise ValueError('Недопустимый статус задачи анализа.')
    with _connect() as connection:
        cursor = connection.execute(
            '''
            UPDATE analysis_jobs
            SET status = ?, started_at = ?, completed_at = ?, error = ?
            WHERE id = ?
            ''',
            (status, started_at, completed_at, error, job_id)
        )
        return cursor.rowcount == 1


def get_analysis_job(job_id, user_id):
    with _connect() as connection:
        row = connection.execute(
            '''
            SELECT id, owner_id, filename, file_path, status, created_at,
                   started_at, completed_at, error
            FROM analysis_jobs
            WHERE id = ? AND owner_id = ?
            ''',
            (job_id, user_id)
        ).fetchone()
    return dict(row) if row else None


def list_analysis_jobs(user_id=None):
    query = '''
        SELECT id, owner_id, filename, file_path, status, created_at,
               started_at, completed_at, error
        FROM analysis_jobs
    '''
    parameters = ()
    if user_id is not None:
        query += ' WHERE owner_id = ?'
        parameters = (user_id,)
    query += ' ORDER BY created_at, id'
    with _connect() as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [dict(row) for row in rows]


def recover_analysis_jobs():
    recovered = []
    abandoned_uploads = []
    now = datetime.now().astimezone().isoformat()
    with _connect() as connection:
        connection.execute('BEGIN IMMEDIATE')
        rows = connection.execute(
            '''
            SELECT id, owner_id, filename, file_path, status, created_at
            FROM analysis_jobs
            WHERE status IN ('uploading', 'queued', 'running')
            ORDER BY created_at, id
            '''
        ).fetchall()
        for row in rows:
            job = dict(row)
            completed = connection.execute(
                'SELECT 1 FROM analysis_history WHERE id = ?',
                (job['id'],)
            ).fetchone()
            if completed:
                connection.execute(
                    'DELETE FROM analysis_jobs WHERE id = ?', (job['id'],)
                )
            elif job['status'] == 'uploading':
                connection.execute(
                    '''
                    UPDATE analysis_jobs
                    SET status = 'failed', completed_at = ?,
                        error = ?
                    WHERE id = ?
                    ''',
                    (
                        now,
                        'Приложение было перезапущено во время загрузки файла.',
                        job['id']
                    )
                )
                abandoned_uploads.append(job)
            else:
                connection.execute(
                    '''
                    UPDATE analysis_jobs
                    SET status = 'queued', started_at = NULL, completed_at = NULL,
                        error = NULL
                    WHERE id = ?
                    ''',
                    (job['id'],)
                )
                job['status'] = 'queued'
                job['started_at'] = None
                recovered.append(job)
    return recovered, abandoned_uploads


def delete_analysis_job(job_id, user_id):
    with _connect() as connection:
        row = connection.execute(
            '''
            SELECT file_path FROM analysis_jobs
            WHERE id = ? AND owner_id = ?
            ''',
            (job_id, user_id)
        ).fetchone()
        if row is None:
            return None
        connection.execute(
            'DELETE FROM analysis_jobs WHERE id = ? AND owner_id = ?',
            (job_id, user_id)
        )
    return dict(row)


def delete_all_analysis_jobs(user_id):
    with _connect() as connection:
        rows = connection.execute(
            'SELECT id, file_path FROM analysis_jobs WHERE owner_id = ?',
            (user_id,)
        ).fetchall()
        connection.execute(
            'DELETE FROM analysis_jobs WHERE owner_id = ?', (user_id,)
        )
    return [dict(row) for row in rows]


def save_analysis(job):
    payload = json.dumps(
        {
            'stats': job['stats'],
            'labels': job['labels'],
            'label_sources': job.get('label_sources', {}),
            'extremism_target': job.get('extremism_target'),
            **(
                {'extremism_pilot': job['extremism_pilot']}
                if 'extremism_pilot' in job else {}
            ),
            'messages': job['messages']
        },
        ensure_ascii=False,
        allow_nan=False
    )
    with _connect() as connection:
        connection.execute(
            '''
            INSERT INTO analysis_history (
                id, owner_id, filename, model, created_at, completed_at, payload
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                owner_id = excluded.owner_id,
                filename = excluded.filename,
                model = excluded.model,
                created_at = excluded.created_at,
                completed_at = excluded.completed_at,
                payload = excluded.payload
            ''',
            (
                job['id'],
                job['owner_id'],
                job['filename'],
                job['model'],
                job['created_at'],
                job['completed_at'],
                payload
            )
        )
        connection.execute(
            'DELETE FROM analysis_jobs WHERE id = ?', (job['id'],)
        )


def list_analyses(user_id, limit=20, offset=0):
    with _connect() as connection:
        total = connection.execute(
            'SELECT COUNT(*) FROM analysis_history WHERE owner_id = ?',
            (user_id,)
        ).fetchone()[0]
        rows = connection.execute(
            '''
            SELECT id, filename, model, created_at, completed_at, payload
            FROM analysis_history
            WHERE owner_id = ?
            ORDER BY completed_at DESC, id DESC
            LIMIT ? OFFSET ?
            ''',
            (user_id, limit, offset)
        ).fetchall()
    analyses = []
    for row in rows:
        payload = json.loads(row['payload'])
        analyses.append({
            'id': row['id'],
            'filename': row['filename'],
            'model': row['model'],
            'created_at': row['created_at'],
            'completed_at': row['completed_at'],
            'stats': payload['stats'],
            'extremism_target': payload.get('extremism_target'),
            'status': 'completed'
        })
    return total, analyses


def get_analysis(analysis_id, user_id):
    with _connect() as connection:
        row = connection.execute(
            '''
            SELECT id, owner_id, filename, model, created_at, completed_at, payload
            FROM analysis_history
            WHERE id = ? AND owner_id = ?
            ''',
            (analysis_id, user_id)
        ).fetchone()
    if row is None:
        return None
    payload = json.loads(row['payload'])
    return {
        'id': row['id'],
        'owner_id': row['owner_id'],
        'filename': row['filename'],
        'model': row['model'],
        'created_at': row['created_at'],
        'completed_at': row['completed_at'],
        'status': 'completed',
        **payload
    }


def delete_analysis(analysis_id, user_id):
    with _connect() as connection:
        cursor = connection.execute(
            'DELETE FROM analysis_history WHERE id = ? AND owner_id = ?',
            (analysis_id, user_id)
        )
        return cursor.rowcount == 1


def count_analyses(user_id):
    with _connect() as connection:
        return connection.execute(
            'SELECT COUNT(*) FROM analysis_history WHERE owner_id = ?',
            (user_id,)
        ).fetchone()[0]


def get_retention_days(user_id):
    with _connect() as connection:
        row = connection.execute(
            'SELECT retention_days FROM user_settings WHERE user_id = ?',
            (user_id,)
        ).fetchone()
    return row['retention_days'] if row else 0


def _delete_expired_analyses(connection, user_id, retention_days):
    if retention_days <= 0:
        return []
    cutoff = (
        datetime.now() - timedelta(days=retention_days)
    ).isoformat()
    rows = connection.execute(
        '''
        SELECT id FROM analysis_history
        WHERE owner_id = ? AND completed_at < ?
        ''',
        (user_id, cutoff)
    ).fetchall()
    analysis_ids = [row['id'] for row in rows]
    connection.execute(
        '''
        DELETE FROM analysis_history
        WHERE owner_id = ? AND completed_at < ?
        ''',
        (user_id, cutoff)
    )
    return analysis_ids


def prune_expired_analyses(user_id):
    with _connect() as connection:
        row = connection.execute(
            'SELECT retention_days FROM user_settings WHERE user_id = ?',
            (user_id,)
        ).fetchone()
        return _delete_expired_analyses(
            connection,
            user_id,
            row['retention_days'] if row else 0
        )


def set_retention_days(user_id, retention_days):
    if retention_days not in {0, 30, 90, 365}:
        raise ValueError('Недопустимый срок хранения результатов.')
    with _connect() as connection:
        connection.execute(
            '''
            INSERT INTO user_settings (user_id, retention_days, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                retention_days = excluded.retention_days,
                updated_at = excluded.updated_at
            ''',
            (user_id, retention_days, int(time.time()))
        )
        return _delete_expired_analyses(
            connection, user_id, retention_days
        )


def delete_all_analyses(user_id):
    with _connect() as connection:
        rows = connection.execute(
            'SELECT id FROM analysis_history WHERE owner_id = ?',
            (user_id,)
        ).fetchall()
        connection.execute(
            'DELETE FROM analysis_history WHERE owner_id = ?',
            (user_id,)
        )
    return [row['id'] for row in rows]


def create_review_items(user_id, events):
    created = 0
    items = []
    with _connect() as connection:
        for event in events:
            item_id = uuid.uuid4().hex
            received_at = datetime.now().astimezone().isoformat()
            cursor = connection.execute(
                '''
                INSERT INTO review_items (
                    id, owner_id, source, event_id, text, context, received_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(owner_id, source, event_id) DO NOTHING
                ''',
                (
                    item_id,
                    user_id,
                    event['source'],
                    event.get('event_id'),
                    event['text'],
                    event.get('context', ''),
                    received_at
                )
            )
            if cursor.rowcount:
                created += 1
                row = connection.execute(
                    'SELECT * FROM review_items WHERE id = ?',
                    (item_id,)
                ).fetchone()
            else:
                row = connection.execute(
                    '''
                    SELECT * FROM review_items
                    WHERE owner_id = ? AND source = ? AND event_id = ?
                    ''',
                    (user_id, event['source'], event['event_id'])
                ).fetchone()
            items.append(dict(row))
    return created, items


def add_telegram_public_source(user_id, username):
    created_at = datetime.now().astimezone().isoformat()
    with _connect() as connection:
        cursor = connection.execute(
            '''
            INSERT INTO telegram_public_sources (
                owner_id, username, last_message_id, created_at
            )
            VALUES (?, ?, NULL, ?)
            ON CONFLICT(owner_id, username) DO NOTHING
            ''',
            (user_id, username, created_at)
        )
        if cursor.rowcount != 1:
            return None
        row = connection.execute(
            '''
            SELECT id, owner_id, username, last_message_id, created_at
            FROM telegram_public_sources
            WHERE id = ?
            ''',
            (cursor.lastrowid,)
        ).fetchone()
    return dict(row)


def list_telegram_public_sources(user_id=None):
    query = '''
        SELECT id, owner_id, username, last_message_id, created_at
        FROM telegram_public_sources
    '''
    parameters = ()
    if user_id is not None:
        query += ' WHERE owner_id = ?'
        parameters = (user_id,)
    query += ' ORDER BY username COLLATE NOCASE, id'
    with _connect() as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [dict(row) for row in rows]


def remove_telegram_public_source(source_id, user_id):
    with _connect() as connection:
        cursor = connection.execute(
            '''
            DELETE FROM telegram_public_sources
            WHERE id = ? AND owner_id = ?
            ''',
            (source_id, user_id)
        )
        return cursor.rowcount == 1


def update_telegram_public_source_cursor(source_id, user_id, message_id):
    if (
        not isinstance(message_id, int)
        or isinstance(message_id, bool)
        or message_id <= 0
    ):
        raise ValueError('Telegram message ID должен быть целым числом.')
    with _connect() as connection:
        cursor = connection.execute(
            '''
            UPDATE telegram_public_sources
            SET last_message_id = ?
            WHERE id = ? AND owner_id = ?
              AND (last_message_id IS NULL OR last_message_id < ?)
            ''',
            (message_id, source_id, user_id, message_id)
        )
        return cursor.rowcount == 1


def get_telegram_public_comment_cursor(source_id, user_id, post_id):
    with _connect() as connection:
        row = connection.execute(
            '''
            SELECT last_comment_id, last_reply_count
            FROM telegram_public_comment_cursors
            WHERE source_id = ? AND owner_id = ? AND post_id = ?
            ''',
            (source_id, user_id, post_id)
        ).fetchone()
    return dict(row) if row else {
        'last_comment_id': 0,
        'last_reply_count': 0
    }


def update_telegram_public_comment_cursor(
    source_id,
    user_id,
    post_id,
    last_comment_id,
    last_reply_count
):
    values = (post_id, last_comment_id, last_reply_count)
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in values
    ):
        raise ValueError(
            'Telegram post/comment IDs and reply count must be non-negative integers.'
        )
    updated_at = datetime.now().astimezone().isoformat()
    with _connect() as connection:
        cursor = connection.execute(
            '''
            INSERT INTO telegram_public_comment_cursors (
                source_id, owner_id, post_id, last_comment_id,
                last_reply_count, updated_at
            )
            SELECT id, owner_id, ?, ?, ?, ?
            FROM telegram_public_sources
            WHERE id = ? AND owner_id = ?
            ON CONFLICT(source_id, post_id) DO UPDATE SET
                last_comment_id = MAX(
                    telegram_public_comment_cursors.last_comment_id,
                    excluded.last_comment_id
                ),
                last_reply_count = excluded.last_reply_count,
                updated_at = excluded.updated_at
            ''',
            (
                post_id,
                last_comment_id,
                last_reply_count,
                updated_at,
                source_id,
                user_id
            )
        )
        return cursor.rowcount == 1


def list_review_items(user_id, status=None, limit=50, offset=0):
    where_clause = 'owner_id = ?'
    parameters = [user_id]
    if status:
        where_clause += ' AND review_status = ?'
        parameters.append(status)
    with _connect() as connection:
        total = connection.execute(
            f'SELECT COUNT(*) FROM review_items WHERE {where_clause}',
            parameters
        ).fetchone()[0]
        rows = connection.execute(
            f'''
            SELECT * FROM review_items
            WHERE {where_clause}
            ORDER BY received_at DESC, id DESC
            LIMIT ? OFFSET ?
            ''',
            [*parameters, limit, offset]
        ).fetchall()
    return total, [dict(row) for row in rows]


def get_review_item(item_id, user_id):
    with _connect() as connection:
        row = connection.execute(
            'SELECT * FROM review_items WHERE id = ? AND owner_id = ?',
            (item_id, user_id)
        ).fetchone()
    return dict(row) if row else None


def update_review_item(
    item_id, user_id, decision, note, annotation_label=None
):
    reviewed_at = datetime.now().astimezone().isoformat()
    with _connect() as connection:
        existing = connection.execute(
            'SELECT source FROM review_items WHERE id = ? AND owner_id = ?',
            (item_id, user_id)
        ).fetchone()
        if existing is None:
            return None
        if annotation_label is not None:
            connection.execute(
                '''
                INSERT OR IGNORE INTO review_source_aliases
                    (owner_id, source, alias)
                VALUES (?, ?, ?)
                ''',
                (user_id, existing['source'], f'source-{uuid.uuid4().hex[:12]}')
            )
        cursor = connection.execute(
            '''
            UPDATE review_items
            SET review_status = 'reviewed', decision = ?, note = ?,
                reviewed_at = ?, annotation_label = ?
            WHERE id = ? AND owner_id = ?
            ''',
            (
                decision,
                note,
                reviewed_at,
                annotation_label,
                item_id,
                user_id
            )
        )
        if cursor.rowcount != 1:
            return None
        row = connection.execute(
            'SELECT * FROM review_items WHERE id = ? AND owner_id = ?',
            (item_id, user_id)
        ).fetchone()
    return dict(row)


def list_review_annotations(user_id):
    with _connect() as connection:
        rows = connection.execute(
            '''
            SELECT
                review_items.id AS record_id,
                review_source_aliases.alias AS source_group,
                review_items.text,
                review_items.context,
                review_items.annotation_label,
                review_items.note AS annotation_note,
                review_items.reviewed_at
            FROM review_items
            JOIN review_source_aliases
                ON review_source_aliases.owner_id = review_items.owner_id
                AND review_source_aliases.source = review_items.source
            WHERE review_items.owner_id = ?
                AND review_items.review_status = 'reviewed'
                AND review_items.annotation_label IS NOT NULL
            ORDER BY review_items.reviewed_at, review_items.id
            ''',
            (user_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def delete_all_review_items(user_id):
    with _connect() as connection:
        cursor = connection.execute(
            'DELETE FROM review_items WHERE owner_id = ?',
            (user_id,)
        )
        connection.execute(
            'DELETE FROM review_source_aliases WHERE owner_id = ?',
            (user_id,)
        )
        return cursor.rowcount


def revoke_session(token):
    if not token:
        return
    token_hash = hashlib.sha256(token.encode('utf-8')).hexdigest()
    with _connect() as connection:
        connection.execute(
            'DELETE FROM sessions WHERE token_hash = ?',
            (token_hash,)
        )


initialize_auth_db()
