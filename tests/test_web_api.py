import csv
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import auth as auth_store
import web_api


class WebApiTests(unittest.TestCase):
    def setUp(self):
        self.auth_directory = tempfile.TemporaryDirectory()
        auth_db_patcher = patch.object(
            auth_store,
            'AUTH_DB_PATH',
            Path(self.auth_directory.name) / 'auth.sqlite3'
        )
        auth_db_patcher.start()
        self.addCleanup(auth_db_patcher.stop)
        self.addCleanup(self.auth_directory.cleanup)
        auth_store.initialize_auth_db()
        with web_api.auth_failures_lock:
            web_api.auth_failures.clear()
        self.client = TestClient(web_api.app)
        self.addCleanup(self.client.close)
        response = self.client.post(
            '/api/auth/register',
            json={'username': 'primary-user', 'password': 'long-test-password'}
        )
        self.assertEqual(response.status_code, 201)
        self.user = response.json()['user']
        self.assertEqual(self.user['role'], 'admin')

    def test_health_reports_local_primary_model(self):
        with patch.object(web_api, '_selected_model_name', return_value='RuModernBERT-small'):
            response = self.client.get('/api/health')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['model'], 'RuModernBERT-small')

    def test_analysis_endpoints_require_a_valid_account_session(self):
        client = TestClient(web_api.app)

        self.assertEqual(client.get('/api/analyses/not-a-job').status_code, 401)
        self.assertEqual(
            client.post(
                '/api/analyses',
                files={'file': ('chat.html', b'<html></html>', 'text/html')}
            ).status_code,
            401
        )

        logout = self.client.post('/api/auth/logout')
        self.assertEqual(logout.status_code, 200)
        self.assertEqual(
            self.client.get('/api/auth/me').status_code,
            401
        )
        login = self.client.post(
            '/api/auth/login',
            json={'username': 'PRIMARY-USER', 'password': 'long-test-password'}
        )
        self.assertEqual(login.status_code, 200)
        self.assertIn('httponly', login.headers['set-cookie'].lower())
        self.assertIn('samesite=strict', login.headers['set-cookie'].lower())
        self.assertEqual(self.client.get('/api/auth/me').status_code, 200)

    def test_duplicate_accounts_and_weak_passwords_are_rejected(self):
        duplicate = self.client.post(
            '/api/auth/register',
            json={'username': 'PRIMARY-USER', 'password': 'another-test-password'}
        )
        weak_password = self.client.post(
            '/api/auth/register',
            json={'username': 'second-user', 'password': 'short'}
        )

        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(weak_password.status_code, 422)

    def test_existing_auth_database_assigns_admin_to_oldest_account(self):
        legacy_path = Path(self.auth_directory.name) / 'legacy.sqlite3'
        legacy_connection = sqlite3.connect(legacy_path)
        legacy_connection.execute(
            '''
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at INTEGER NOT NULL
            )
            '''
        )
        legacy_connection.execute(
            'INSERT INTO users VALUES (1, ?, ?, ?, ?)',
            ('legacy-user', b'salt', b'hash', 1)
        )
        legacy_connection.commit()
        legacy_connection.close()
        with patch.object(auth_store, 'AUTH_DB_PATH', legacy_path):
            auth_store.initialize_auth_db()
            users = auth_store.list_users()

        self.assertEqual(users[0]['username'], 'legacy-user')
        self.assertEqual(users[0]['role'], 'admin')

    def test_admin_can_remove_user_and_their_analysis_data(self):
        other_client = TestClient(web_api.app)
        self.addCleanup(other_client.close)
        registration = other_client.post(
            '/api/auth/register',
            json={'username': 'secondary-user', 'password': 'another-long-password'}
        )
        self.assertEqual(registration.status_code, 201)
        secondary_user = registration.json()['user']
        self.assertEqual(secondary_user['role'], 'user')
        job_id = 'removed-user-analysis'
        with web_api.jobs_lock:
            web_api.jobs[job_id] = {
                'id': job_id,
                'owner_id': secondary_user['id'],
                'status': 'completed',
                'messages': []
            }

        users = self.client.get('/api/auth/users')
        deletion = self.client.delete(
            f"/api/auth/users/{secondary_user['id']}"
        )
        current_session = other_client.get('/api/auth/me')
        with web_api.jobs_lock:
            job_remains = job_id in web_api.jobs

        self.assertEqual(users.status_code, 200)
        self.assertEqual(
            {item['role'] for item in users.json()['users']},
            {'admin', 'user'}
        )
        self.assertEqual(deletion.status_code, 200)
        self.assertEqual(deletion.json()['removed_analyses'], 1)
        self.assertEqual(current_session.status_code, 401)
        self.assertFalse(job_remains)

    def test_regular_user_cannot_manage_or_delete_accounts(self):
        user_client = TestClient(web_api.app)
        self.addCleanup(user_client.close)
        registration = user_client.post(
            '/api/auth/register',
            json={'username': 'regular-user', 'password': 'another-long-password'}
        )
        self.assertEqual(registration.status_code, 201)
        user_id = registration.json()['user']['id']

        self.assertEqual(user_client.get('/api/auth/users').status_code, 403)
        self.assertEqual(
            user_client.delete(f'/api/auth/users/{self.user["id"]}').status_code,
            403
        )
        self.assertEqual(
            self.client.delete(f'/api/auth/users/{user_id}').status_code,
            200
        )
        self.assertEqual(
            self.client.delete(f'/api/auth/users/{self.user["id"]}').status_code,
            409
        )

    def test_users_cannot_read_or_export_another_users_analysis(self):
        job_id = 'private-analysis'
        with web_api.jobs_lock:
            web_api.jobs[job_id] = {
                'id': job_id,
                'owner_id': self.user['id'],
                'filename': 'private.html',
                'status': 'completed',
                'model': 'RuModernBERT-small',
                'stats': {},
                'labels': [],
                'messages': []
            }
        other_client = TestClient(web_api.app)
        self.addCleanup(other_client.close)
        registration = other_client.post(
            '/api/auth/register',
            json={'username': 'other-user', 'password': 'another-long-password'}
        )
        self.assertEqual(registration.status_code, 201)

        try:
            self.assertEqual(
                other_client.get(f'/api/analyses/{job_id}').status_code,
                404
            )
            self.assertEqual(
                other_client.get(f'/api/analyses/{job_id}/export').status_code,
                404
            )
            self.assertEqual(
                self.client.get(f'/api/analyses/{job_id}').status_code,
                200
            )
        finally:
            with web_api.jobs_lock:
                web_api.jobs.pop(job_id, None)

    def test_destructive_summary_is_a_share_of_nonempty_classifications(self):
        summary = web_api._classification_summary([
            {'text': 'оскорбление', 'prediction': 'Оскорбление'},
            {'text': 'обычное сообщение', 'prediction': 'Не токсичность'},
            {'text': '', 'prediction': 'Не токсичность'}
        ])

        self.assertEqual(summary['processed_messages'], 2)
        self.assertEqual(summary['destructive_messages'], 1)
        self.assertEqual(summary['destructive_percentage'], 50)
        self.assertEqual(summary['class_distribution'], {
            'Оскорбление': 1,
            'Не токсичность': 1
        })

    def test_upload_rejects_unsupported_file_extension(self):
        response = self.client.post(
            '/api/analyses',
            files={'file': ('chat.txt', b'not supported', 'text/plain')}
        )

        self.assertEqual(response.status_code, 415)

    def test_upload_queues_html_file_and_status_is_readable(self):
        with tempfile.TemporaryDirectory() as upload_dir:
            self._assert_html_upload_queued(upload_dir)

    def _assert_html_upload_queued(self, upload_dir):
        with (
            patch.object(web_api.executor, 'submit') as submit,
            patch.object(web_api, 'UPLOAD_DIR', Path(upload_dir))
        ):
            response = self.client.post(
                '/api/analyses',
                files={'file': ('chat.html', b'<html></html>', 'text/html')}
            )
            job_id = response.json()['id']
            status = self.client.get(f'/api/analyses/{job_id}')
            stored_path = web_api.UPLOAD_DIR / f'{job_id}.html'
            stored_path.unlink(missing_ok=True)
            with web_api.jobs_lock:
                web_api.jobs.pop(job_id, None)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(status.json()['status'], 'queued')
        submit.assert_called_once()

    def test_results_can_be_filtered_and_exported_without_spreadsheet_formula(self):
        job_id = 'test-web-analysis'
        message = {
            'index': 0,
            'sender': 'Alice',
            'text': '=1+1',
            'timestamp': '',
            'prediction': 'Оскорбление',
            'confidence': 0.91,
            'probabilities': {'Не токсичность': 0.09, 'Оскорбление': 0.91},
            'sentiment': 'негативный'
        }
        lower_confidence_message = {
            **message,
            'index': 1,
            'sender': 'Bob',
            'text': 'Проверочное сообщение',
            'prediction': 'Не токсичность',
            'confidence': 0.6,
            'probabilities': {'Не токсичность': 0.6, 'Оскорбление': 0.4}
        }
        with web_api.jobs_lock:
            web_api.jobs[job_id] = {
                'id': job_id,
                'owner_id': self.user['id'],
                'filename': 'chat.html',
                'status': 'completed',
                'model': 'RuModernBERT-small',
                'stats': {'total_messages': 1},
                'labels': ['Не токсичность', 'Оскорбление'],
                'messages': [message, lower_confidence_message]
            }

        try:
            results = self.client.get(
                f'/api/analyses/{job_id}',
                params={
                    'category': 'Оскорбление',
                    'query': 'alice',
                    'min_confidence': 0.75
                }
            )
            export = self.client.get(
                f'/api/analyses/{job_id}/export',
                params={'format': 'csv'}
            )
        finally:
            with web_api.jobs_lock:
                web_api.jobs.pop(job_id, None)

        self.assertEqual(results.status_code, 200)
        self.assertEqual(results.json()['total_filtered'], 1)
        self.assertEqual(results.json()['messages'][0]['prediction'], 'Оскорбление')
        self.assertEqual(export.status_code, 200)
        csv_rows = list(csv.reader(io.StringIO(export.text.lstrip('\ufeff'))))
        self.assertEqual(csv_rows[1][2], "'=1+1")

    def test_results_support_sender_and_date_filters_with_unfiltered_context(self):
        job_id = 'test-context-filters'
        messages = [
            {
                'index': 0, 'sender': 'Alice', 'text': 'Earlier',
                'timestamp': '2026-03-01T10:00:00', 'prediction': 'Не токсичность',
                'confidence': 0.9
            },
            {
                'index': 1, 'sender': 'Bob', 'text': 'Selected',
                'timestamp': '2026-03-02T10:00:00', 'prediction': 'Оскорбление',
                'confidence': 0.95
            },
            {
                'index': 2, 'sender': 'Alice', 'text': 'Later',
                'timestamp': '2026-03-03T10:00:00', 'prediction': 'Не токсичность',
                'confidence': 0.9
            }
        ]
        with web_api.jobs_lock:
            web_api.jobs[job_id] = {
                'id': job_id,
                'owner_id': self.user['id'],
                'filename': 'chat.html',
                'status': 'completed',
                'model': 'RuModernBERT-small',
                'stats': {},
                'labels': [],
                'messages': messages
            }

        try:
            response = self.client.get(
                f'/api/analyses/{job_id}',
                params={
                    'sender': 'Bob',
                    'date_from': '2026-03-02',
                    'date_to': '2026-03-02'
                }
            )
            json_export = self.client.get(
                f'/api/analyses/{job_id}/export',
                params={'format': 'json'}
            )
        finally:
            with web_api.jobs_lock:
                web_api.jobs.pop(job_id, None)

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result['total_filtered'], 1)
        self.assertEqual(result['available_senders'], ['Alice', 'Bob'])
        self.assertEqual(result['messages'][0]['text'], 'Selected')
        self.assertEqual(result['messages'][0]['context']['previous']['text'], 'Earlier')
        self.assertEqual(result['messages'][0]['context']['next']['text'], 'Later')
        exported_messages = json_export.json()['messages']
        self.assertNotIn('context', exported_messages[1])

    def test_date_range_must_be_ordered(self):
        response = self.client.get(
            '/api/analyses/unknown',
            params={'date_from': '2026-03-03', 'date_to': '2026-03-01'}
        )

        self.assertEqual(response.status_code, 422)

    def test_confidence_threshold_is_bounded(self):
        response = self.client.get(
            '/api/analyses/unknown',
            params={'min_confidence': 1.1}
        )

        self.assertEqual(response.status_code, 422)

    def test_frontend_uses_toxiscope_brand_and_exposes_message_controls(self):
        html_path = web_api.WEB_DIR / 'index.html'
        script_path = web_api.WEB_DIR / 'app.js'
        html = html_path.read_text(encoding='utf-8')
        script = script_path.read_text(encoding='utf-8')

        self.assertIn('<title>ToxiScope — Telegram Conversation Analyzer</title>', html)
        self.assertIn('id="confidence-filter"', html)
        self.assertIn('id="sender-filter"', html)
        self.assertIn('id="date-from-filter"', html)
        self.assertIn('id="date-to-filter"', html)
        self.assertIn('aria-label="Основная навигация"', html)
        self.assertIn('id="app-shell"', html)
        self.assertIn('id="auth-form"', html)
        self.assertIn('id="password-visibility-toggle"', html)
        self.assertIn('id="remembered-accounts"', html)
        self.assertIn('id="admin-users-section"', html)
        self.assertIn('id="destructive-chart"', html)
        self.assertIn('id="destructive-percentage"', html)
        for label in ('Обзор', 'Новый анализ', 'Результаты', 'Модель'):
            self.assertIn(f'aria-label="{label}" title="{label}"', html)
            self.assertIn(f'<span class="nav-label">{label}</span>', html)
        for section in ('overview', 'new-analysis', 'results-section', 'model-section'):
            self.assertIn(f'data-section="{section}"', html)
        self.assertIn('id="model-section-name"', html)
        self.assertIn('message-details-toggle', script)


if __name__ == '__main__':
    unittest.main()
