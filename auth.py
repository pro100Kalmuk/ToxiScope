from contextlib import contextmanager
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
AUTH_DB_PATH = APP_DIR / 'data' / 'toxiscope_auth.sqlite3'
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


def delete_user(user_id):
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM users WHERE id = ? AND role != 'admin'",
            (user_id,)
        )
        return cursor.rowcount == 1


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
