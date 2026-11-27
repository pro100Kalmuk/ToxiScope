import csv
import io
import json
import sqlite3
import tempfile
import unittest
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import auth as auth_store
import telegram_web_parser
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

    def test_target_summary_aggregates_extremism_and_terrorism_candidates(self):
        labels = ('extremism_candidate', 'terrorism_candidate')
        target_model = SimpleNamespace(
            metadata={
                'model_name': 'test target classifier',
                'target_labels': [
                    'extremism_candidate',
                    'terrorism_candidate',
                    'not_target'
                ],
                'validation': {'independent': False},
                'source_held_out_test': {'metrics': None},
                'disclaimer': 'Human review required.'
            },
            predict_batch=lambda texts: [
                {'predicted_label': label, 'evidence_terms': []}
                for label in labels
            ]
        )
        messages = [
            {'index': 0, 'text': 'first sample'},
            {'index': 1, 'text': 'second sample'}
        ]
        subtype_model = SimpleNamespace(
            metadata={'model_name': 'test MIWS subtype model'},
            predict_batch=lambda texts: [
                {
                    'predicted_subtype': label,
                    'scores': {
                        'propaganda': 0.8,
                        'radicalization': 0.1,
                        'recruitment': 0.1
                    }
                }
                for label in ('propaganda', 'recruitment')
            ]
        )

        with patch.object(
            web_api,
            '_load_extremism_target_model',
            return_value=target_model
        ), patch.object(
            web_api,
            '_load_miws_subtype_model',
            return_value=subtype_model
        ):
            summary = web_api._classify_analysis_messages_with_target(messages)

        self.assertEqual(summary['candidate_count'], 2)
        self.assertEqual(
            summary['predicted_counts']['extremist_related_candidate'],
            2
        )
        self.assertEqual(
            summary['predicted_counts']['extremism_candidate'],
            1
        )
        self.assertEqual(
            summary['predicted_counts']['terrorism_candidate'],
            1
        )
        self.assertEqual(len(summary['candidate_examples']), 2)
        self.assertEqual(summary['miws_subtypes']['status'], 'evaluated')
        self.assertEqual(
            summary['miws_subtypes']['predicted_counts']['propaganda'],
            1
        )
        self.assertEqual(
            summary['miws_subtypes']['predicted_counts']['recruitment'],
            1
        )
        self.assertEqual(
            messages[0]['extremism_target']['miws_subtypes']['result'][
                'predicted_subtype'
            ],
            'propaganda'
        )

    def test_csv_review_metadata_is_used_when_target_model_is_not_trained(self):
        messages = [
            {
                'index': 0,
                'text': 'Автор одобряет радикальную идеологию.',
                'metadata': {
                    'type': 'csv_review_examples',
                    'model_prediction': 'extremism_candidate',
                    'extremism_score': '0.842036',
                    'synthetic_model_prediction': 'extremism_candidate',
                    'synthetic_model_score': '0.842036'
                }
            },
            {
                'index': 1,
                'text': 'Журналист сообщает о задержании.',
                'metadata': {
                    'type': 'csv_review_examples',
                    'model_prediction': 'not_target',
                    'extremism_score': '0.498605',
                    'synthetic_model_prediction': 'not_target',
                    'synthetic_model_score': '0.498605'
                }
            }
        ]

        with patch.object(
            web_api,
            '_load_extremism_target_model',
            return_value=None
        ):
            summary = web_api._classify_analysis_messages_with_target(messages)

        self.assertEqual(summary['status'], 'evaluated')
        self.assertEqual(summary['records_evaluated'], 2)
        self.assertEqual(summary['candidate_count'], 1)
        self.assertEqual(
            summary['predicted_counts']['extremism_candidate'],
            1
        )
        self.assertEqual(
            messages[0]['extremism_target']['status'],
            'target_prediction'
        )
        self.assertEqual(
            messages[0]['extremism_target']['result']['source'],
            'uploaded_csv_metadata'
        )
        self.assertEqual(
            messages[1]['extremism_target']['result']['lexicon_signal']
            ['candidate_signal'],
            False
        )

    def test_analysis_label_sources_distinguish_model_rules_and_derived_labels(self):
        model = SimpleNamespace(
            labels=[
                'Не токсичность',
                'Токсичность',
                'Призыв к насилию',
                'Другая категория'
            ],
            output_labels=['Токсичность'],
            extended_labels=['Призыв к насилию']
        )

        self.assertEqual(web_api._analysis_label_sources(model), {
            'Не токсичность': 'derived',
            'Токсичность': 'model',
            'Призыв к насилию': 'heuristic',
            'Другая категория': 'unknown'
        })

    def test_analysis_label_sources_mark_model_and_rule_overlap(self):
        model = SimpleNamespace(
            labels=['Дискриминация по признаку'],
            output_labels=['Дискриминация по признаку'],
            heuristic_labels=['Дискриминация по признаку']
        )

        self.assertEqual(
            web_api._analysis_label_sources(model),
            {'Дискриминация по признаку': 'mixed'}
        )

    def test_selected_model_name_reports_expanded_candidate(self):
        with tempfile.TemporaryDirectory() as model_dir:
            expanded_model_path = (
                Path(model_dir) / 'candidates'
                / 'rumodernbert_small_expanded_full_resumed_20261109_0742'
            )
            expanded_model_path.mkdir(parents=True)

            with patch.object(web_api, 'MODEL_DIR', Path(model_dir)):
                model_name = web_api._selected_model_name()

        self.assertEqual(model_name, 'RuModernBERT-small (expanded dataset)')

    def test_training_status_is_available_only_to_authenticated_users(self):
        with tempfile.TemporaryDirectory() as status_dir:
            status_path = Path(status_dir) / 'training_status.json'
            status_path.write_text(json.dumps({
                'status': 'running',
                'phase': 'training',
                'global_step': 250,
                'total_steps': 1000,
                'updated_at': '2026-03-01T10:00:00'
            }), encoding='utf-8')
            with patch.object(web_api, 'TRAINING_STATUS_PATH', status_path):
                response = self.client.get('/api/training/status')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['status'], 'running')
        self.assertEqual(response.json()['global_step'], 250)
        self.assertGreaterEqual(response.json()['age_seconds'], 0)

    def test_analysis_endpoints_require_a_valid_account_session(self):
        client = TestClient(web_api.app)

        self.assertEqual(client.get('/api/analyses/not-a-job').status_code, 401)
        self.assertEqual(client.get('/api/extremism/status').status_code, 401)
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
        auth_store.save_analysis({
            'id': job_id,
            'owner_id': secondary_user['id'],
            'filename': 'chat.html',
            'model': 'RuModernBERT-small',
            'created_at': '2026-03-01T10:00:00',
            'completed_at': '2026-03-01T10:01:00',
            'stats': {'processed_messages': 1},
            'labels': [],
            'messages': []
        })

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
        self.assertEqual(auth_store.count_analyses(secondary_user['id']), 0)

    def test_analysis_history_survives_memory_clear_and_can_be_reopened_deleted(self):
        analysis = {
            'id': 'persisted-analysis',
            'owner_id': self.user['id'],
            'filename': 'chat.html',
            'model': 'RuModernBERT-small',
            'created_at': '2026-03-01T10:00:00',
            'completed_at': '2026-03-01T10:01:00',
            'stats': {
                'processed_messages': 1,
                'destructive_percentage': 100
            },
            'labels': ['Не токсичность', 'Оскорбление'],
            'messages': [{
                'index': 0,
                'sender': 'Alice',
                'text': 'Проверочное сообщение',
                'timestamp': '2026-03-01T10:00:00',
                'prediction': 'Оскорбление',
                'confidence': 0.9,
                'probabilities': {'Оскорбление': 0.9},
                'sentiment': 'негативный'
            }]
        }
        auth_store.save_analysis(analysis)
        with web_api.jobs_lock:
            web_api.jobs.clear()

        history = self.client.get('/api/analyses')
        reopened = self.client.get('/api/analyses/persisted-analysis')
        deleted = self.client.delete('/api/analyses/persisted-analysis')
        missing = self.client.get('/api/analyses/persisted-analysis')

        self.assertEqual(history.status_code, 200)
        self.assertEqual(history.json()['total'], 1)
        self.assertEqual(history.json()['analyses'][0]['filename'], 'chat.html')
        self.assertEqual(reopened.status_code, 200)
        self.assertEqual(
            reopened.json()['messages'][0]['text'],
            'Проверочное сообщение'
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(missing.status_code, 404)

    def test_retention_settings_are_private_and_prune_expired_analyses(self):
        secondary_client = TestClient(web_api.app)
        self.addCleanup(secondary_client.close)
        secondary = secondary_client.post(
            '/api/auth/register',
            json={'username': 'retention-user', 'password': 'another-long-password'}
        ).json()['user']
        self.assertEqual(
            self.client.get('/api/privacy/settings').json()['retention_days'],
            0
        )

        old_date = (datetime.now() - timedelta(days=45)).isoformat()
        current_date = datetime.now().isoformat()
        for analysis_id, owner_id, completed_at in [
            ('retention-old', self.user['id'], old_date),
            ('retention-current', self.user['id'], current_date),
            ('retention-other-old', secondary['id'], old_date)
        ]:
            auth_store.save_analysis({
                'id': analysis_id,
                'owner_id': owner_id,
                'filename': f'{analysis_id}.html',
                'model': 'test',
                'created_at': completed_at,
                'completed_at': completed_at,
                'stats': {},
                'labels': [],
                'messages': []
            })

        updated = self.client.put(
            '/api/privacy/settings',
            json={'retention_days': 30}
        )
        history = self.client.get('/api/analyses')

        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()['removed_analyses'], 1)
        self.assertEqual(history.json()['total'], 1)
        self.assertEqual(
            self.client.get('/api/privacy/settings').json()['retention_days'],
            30
        )
        self.assertEqual(auth_store.count_analyses(secondary['id']), 1)
        self.assertEqual(
            self.client.put(
                '/api/privacy/settings',
                json={'retention_days': 45}
            ).status_code,
            422
        )

    def test_bulk_analysis_deletion_is_owner_scoped_and_blocks_running_jobs(self):
        secondary_client = TestClient(web_api.app)
        self.addCleanup(secondary_client.close)
        secondary = secondary_client.post(
            '/api/auth/register',
            json={'username': 'bulk-delete-user', 'password': 'another-long-password'}
        ).json()['user']
        for analysis_id, owner_id in [
            ('bulk-delete-persisted', self.user['id']),
            ('bulk-delete-other', secondary['id'])
        ]:
            auth_store.save_analysis({
                'id': analysis_id,
                'owner_id': owner_id,
                'filename': 'chat.html',
                'model': 'test',
                'created_at': datetime.now().isoformat(),
                'completed_at': datetime.now().isoformat(),
                'stats': {},
                'labels': [],
                'messages': []
            })
        with web_api.jobs_lock:
            web_api.jobs['bulk-delete-memory'] = {
                'id': 'bulk-delete-memory',
                'owner_id': self.user['id'],
                'status': 'completed'
            }
            web_api.jobs['bulk-delete-other-memory'] = {
                'id': 'bulk-delete-other-memory',
                'owner_id': secondary['id'],
                'status': 'completed'
            }
        self.addCleanup(web_api.jobs.pop, 'bulk-delete-memory', None)
        self.addCleanup(web_api.jobs.pop, 'bulk-delete-other-memory', None)

        deleted = self.client.delete('/api/privacy/analyses')

        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()['removed_analyses'], 2)
        self.assertEqual(auth_store.count_analyses(self.user['id']), 0)
        self.assertEqual(auth_store.count_analyses(secondary['id']), 1)
        with web_api.jobs_lock:
            self.assertNotIn('bulk-delete-memory', web_api.jobs)
            self.assertIn('bulk-delete-other-memory', web_api.jobs)

        with web_api.jobs_lock:
            web_api.jobs['bulk-delete-running'] = {
                'id': 'bulk-delete-running',
                'owner_id': self.user['id'],
                'status': 'running'
            }
        self.addCleanup(web_api.jobs.pop, 'bulk-delete-running', None)
        blocked = self.client.delete('/api/privacy/analyses')
        self.assertEqual(blocked.status_code, 409)

    def test_privacy_settings_require_authentication(self):
        unauthenticated = TestClient(web_api.app)
        self.addCleanup(unauthenticated.close)
        self.assertEqual(
            unauthenticated.get('/api/privacy/settings').status_code,
            401
        )
        self.assertEqual(
            unauthenticated.delete('/api/privacy/analyses').status_code,
            401
        )

    def test_review_queue_ui_and_api_contract_are_published(self):
        page = self.client.get('/')
        schema = self.client.get('/openapi.json')
        script = self.client.get('/app.js')
        stylesheet = self.client.get('/styles.css')

        self.assertEqual(page.status_code, 200)
        self.assertEqual(
            page.headers.get('cache-control'),
            'no-cache, must-revalidate'
        )
        self.assertNotIn('id="review-section"', page.text)
        self.assertIn('id="manual-text-form"', page.text)
        self.assertIn('id="manual-text-input"', page.text)
        self.assertIn('id="manual-text-submit"', page.text)
        self.assertIn('id="telegram-status"', page.text)
        self.assertIn('id="telegram-source-form"', page.text)
        self.assertEqual(schema.status_code, 200)
        self.assertIn('/api/review/events', schema.json()['paths'])
        self.assertIn('/api/review/items', schema.json()['paths'])
        self.assertIn('/api/extremism/status', schema.json()['paths'])
        self.assertIn('/api/telegram/status', schema.json()['paths'])
        self.assertIn('/api/telegram/sources', schema.json()['paths'])
        self.assertIn('/api/telegram/webhook', schema.json()['paths'])
        self.assertEqual(script.status_code, 200)
        self.assertEqual(
            script.headers.get('cache-control'),
            'no-cache, must-revalidate'
        )
        self.assertEqual(
            stylesheet.headers.get('cache-control'),
            'no-cache, must-revalidate'
        )
        self.assertNotIn('/api/review/events', script.text)
        self.assertIn('/api/telegram/status', script.text)
        self.assertIn('/api/telegram/sources', script.text)
        self.assertIn('not_configured', script.text)
        self.assertNotIn('data-workspace-view="review-section"', page.text)
        self.assertIn('data-workspace-view="sources-section"', page.text)
        self.assertIn('class="sidebar-account"', page.text)
        self.assertIn(
            'Целевой классификатор ожидает результат анализа.',
            page.text
        )
        self.assertIn('ЦЕЛЕВОЙ КЛАСС', page.text)
        self.assertIn('id="target-candidate-filter"', page.text)
        self.assertIn('id="target-evidence-count"', page.text)
        self.assertIn('id="target-evidence-list"', page.text)
        self.assertIn('id="retry-target-analysis"', page.text)
        self.assertNotIn('SAFE/UNSAFE ПИЛОТ', page.text)

    def test_public_telegram_sources_are_persistent_and_private_to_each_user(self):
        unauthenticated = TestClient(web_api.app)
        self.addCleanup(unauthenticated.close)
        self.assertEqual(
            unauthenticated.get('/api/telegram/sources').status_code,
            401
        )
        invalid = self.client.post(
            '/api/telegram/sources',
            json={'username': 'https://t.me/+private-invite'}
        )
        self.assertEqual(invalid.status_code, 422)

        added = self.client.post(
            '/api/telegram/sources',
            json={'username': '@PublicChannel'}
        )
        self.assertEqual(added.status_code, 201)
        source = added.json()['source']
        self.assertEqual(source['username'], 'publicchannel')
        self.assertIsNone(source['last_message_id'])
        self.assertTrue(auth_store.update_telegram_public_source_cursor(
            source['id'], self.user['id'], 44
        ))
        self.assertEqual(
            auth_store.get_telegram_public_comment_cursor(
                source['id'], self.user['id'], 43
            ),
            {'last_comment_id': 0, 'last_reply_count': 0}
        )
        self.assertTrue(auth_store.update_telegram_public_comment_cursor(
            source['id'], self.user['id'], 43, 71, 8
        ))
        self.assertEqual(
            auth_store.get_telegram_public_comment_cursor(
                source['id'], self.user['id'], 43
            ),
            {'last_comment_id': 71, 'last_reply_count': 8}
        )
        self.assertEqual(
            auth_store.get_telegram_public_comment_cursor(
                source['id'], self.user['id'] + 1, 43
            ),
            {'last_comment_id': 0, 'last_reply_count': 0}
        )
        self.assertEqual(
            self.client.post(
                '/api/telegram/sources',
                json={'username': 'publicchannel'}
            ).status_code,
            409
        )

        self.client.post('/api/auth/logout')
        login = self.client.post(
            '/api/auth/login',
            json={
                'username': 'primary-user',
                'password': 'long-test-password'
            }
        )
        self.assertEqual(login.status_code, 200)
        persisted_source = self.client.get(
            '/api/telegram/sources'
        ).json()['sources'][0]
        self.assertEqual(persisted_source['id'], source['id'])
        self.assertEqual(persisted_source['last_message_id'], 44)

        other_client = TestClient(web_api.app)
        self.addCleanup(other_client.close)
        other_registration = other_client.post(
            '/api/auth/register',
            json={
                'username': 'secondary-user',
                'password': 'another-long-password'
            }
        )
        self.assertEqual(other_registration.status_code, 201)
        self.assertEqual(
            other_client.get('/api/telegram/sources').json()['sources'],
            []
        )
        self.assertEqual(
            other_client.delete(
                f"/api/telegram/sources/{source['id']}"
            ).status_code,
            404
        )
        self.assertEqual(
            self.client.delete(f"/api/telegram/sources/{source['id']}").status_code,
            200
        )
        self.assertEqual(
            self.client.get('/api/telegram/sources').json()['sources'],
            []
        )

    def test_telegram_status_requires_authentication_and_reports_missing_setup(self):
        unauthenticated = TestClient(web_api.app)
        self.addCleanup(unauthenticated.close)
        with patch.dict('os.environ', {
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': '',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': '',
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '',
            'TOXISCOPE_TELEGRAM_API_ID': '',
            'TOXISCOPE_TELEGRAM_API_HASH': ''
        }):
            unauthorized = unauthenticated.get('/api/telegram/status')
            status = self.client.get('/api/telegram/status')
            webhook = self.client.post('/api/telegram/webhook', json={})

        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()['status'], 'not_configured')
        self.assertFalse(status.json()['enabled'])
        self.assertEqual(status.json()['allowed_channel_count'], 0)
        self.assertFalse(status.json()['public_parser_configured'])
        self.assertEqual(status.json()['public_source_count'], 0)
        self.assertEqual(webhook.status_code, 503)

    def test_public_html_export_works_without_mtproto_credentials(self):
        posts = [{
            'id': 42,
            'date': '2026-11-25T10:00:00+03:00',
            'views': '1.2K',
            'content_html': '<b>Проверочная публикация</b>'
        }]
        with patch.dict('os.environ', {
            'TOXISCOPE_TELEGRAM_API_ID': '',
            'TOXISCOPE_TELEGRAM_API_HASH': ''
        }), patch.object(
            telegram_web_parser,
            'collect_posts',
            return_value=posts
        ) as collect_posts:
            response = self.client.post(
                '/api/telegram/public-export',
                json={'username': '@publicchannel', 'limit': 500}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['content-type'], 'text/html; charset=utf-8')
        self.assertEqual(response.headers['x-telegram-post-count'], '1')
        self.assertIn('Проверочная публикация', response.text)
        collect_posts.assert_called_once_with('publicchannel', limit=500)

    def test_public_html_export_defaults_to_500_posts(self):
        posts = [{
            'id': 42,
            'date': '2026-11-25T10:00:00+03:00',
            'views': '1.2K',
            'content_html': '<b>Проверочная публикация</b>'
        }]
        with patch.object(
            telegram_web_parser,
            'collect_posts',
            return_value=posts
        ) as collect_posts:
            response = self.client.post(
                '/api/telegram/public-export',
                json={'username': 'publicchannel'}
            )

        self.assertEqual(response.status_code, 200)
        collect_posts.assert_called_once_with('publicchannel', limit=500)

    def test_public_html_export_rejects_limits_above_500(self):
        response = self.client.post(
            '/api/telegram/public-export',
            json={'username': '@publicchannel', 'limit': 501}
        )

        self.assertEqual(response.status_code, 422)

    def test_public_html_export_returns_clear_upstream_errors(self):
        with patch.object(
            telegram_web_parser,
            'collect_posts',
            side_effect=urllib.error.URLError('network unavailable')
        ):
            response = self.client.post(
                '/api/telegram/public-export',
                json={'username': 'publicchannel'}
            )

        self.assertEqual(response.status_code, 502)
        self.assertIn('публичную страницу Telegram', response.json()['detail'])

    def test_public_html_export_rejects_invalid_username(self):
        response = self.client.post(
            '/api/telegram/public-export',
            json={'username': 'https://t.me/publicchannel'}
        )

        self.assertEqual(response.status_code, 422)

    def test_telegram_status_reports_local_polling_mode(self):
        configuration = {
            'TELEGRAM_BOT_TOKEN': '1:test-token',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': self.user['username'],
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-1001234567890',
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': ''
        }
        with patch.dict('os.environ', configuration):
            status = self.client.get('/api/telegram/status')
            webhook = self.client.post('/api/telegram/webhook', json={})

        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()['status'], 'ready')
        self.assertEqual(status.json()['mode'], 'polling')
        self.assertEqual(webhook.status_code, 503)

    def test_telegram_webhook_checks_secret_and_channel_allowlist(self):
        configuration = {
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': 'test_secret-123',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': self.user['username'],
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-1001234567890'
        }
        update = {
            'update_id': 1001,
            'channel_post': {
                'message_id': 71,
                'date': 1794330000,
                'chat': {
                    'id': -1001234567890,
                    'type': 'channel',
                    'title': 'Учебный канал'
                },
                'text': 'Проверочная публикация'
            }
        }
        with patch.dict('os.environ', configuration):
            unauthorized = self.client.post(
                '/api/telegram/webhook',
                json=update,
                headers={'X-Telegram-Bot-Api-Secret-Token': 'wrong'}
            )
            accepted = self.client.post(
                '/api/telegram/webhook',
                json=update,
                headers={'X-Telegram-Bot-Api-Secret-Token': 'test_secret-123'}
            )
            duplicate = self.client.post(
                '/api/telegram/webhook',
                json=update,
                headers={'X-Telegram-Bot-Api-Secret-Token': 'test_secret-123'}
            )
            other_channel = {
                **update,
                'channel_post': {
                    **update['channel_post'],
                    'chat': {
                        **update['channel_post']['chat'],
                        'id': -1009999999999
                    }
                }
            }
            ignored = self.client.post(
                '/api/telegram/webhook',
                json=other_channel,
                headers={'X-Telegram-Bot-Api-Secret-Token': 'test_secret-123'}
            )
            status = self.client.get('/api/telegram/status')

        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(accepted.json(), {'status': 'accepted', 'created': 1})
        self.assertEqual(duplicate.json()['created'], 0)
        self.assertEqual(ignored.json()['status'], 'ignored')
        self.assertEqual(status.json()['status'], 'ready')
        self.assertEqual(status.json()['allowed_channel_count'], 1)

        items = self.client.get('/api/review/items').json()['items']
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['source'], 'telegram:-1001234567890')
        self.assertEqual(items[0]['event_id'], '71')
        self.assertEqual(items[0]['text'], 'Проверочная публикация')
        self.assertIn('Учебный канал', items[0]['context'])
        self.assertEqual(
            items[0]['classification'],
            {'status': 'disabled', 'result': None}
        )
        self.assertNotIn('prediction', items[0])

    def test_telegram_webhook_ignores_non_channel_and_empty_messages(self):
        configuration = {
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': 'test_secret-123',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': self.user['username'],
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-1001234567890'
        }
        headers = {'X-Telegram-Bot-Api-Secret-Token': 'test_secret-123'}
        with patch.dict('os.environ', configuration):
            non_channel = self.client.post(
                '/api/telegram/webhook',
                json={'update_id': 1, 'message': {'text': 'not a channel post'}},
                headers=headers
            )
            empty_post = self.client.post(
                '/api/telegram/webhook',
                json={
                    'update_id': 2,
                    'channel_post': {
                        'message_id': 2,
                        'chat': {'id': -1001234567890, 'type': 'channel'}
                    }
                },
                headers=headers
            )

        self.assertEqual(non_channel.json()['reason'], 'unsupported_update')
        self.assertEqual(empty_post.json()['reason'], 'no_text')
        self.assertEqual(self.client.get('/api/review/items').json()['total'], 0)

    def test_telegram_webhook_routes_events_to_configured_user_and_accepts_caption(self):
        other_client = TestClient(web_api.app)
        self.addCleanup(other_client.close)
        registration = other_client.post(
            '/api/auth/register',
            json={
                'username': 'telegram-owner',
                'password': 'another-long-password'
            }
        )
        self.assertEqual(registration.status_code, 201)
        configuration = {
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': 'test_secret-123',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': 'telegram-owner',
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-1001234567890'
        }
        with patch.dict('os.environ', configuration):
            response = self.client.post(
                '/api/telegram/webhook',
                json={
                    'update_id': 3,
                    'channel_post': {
                        'message_id': 3,
                        'chat': {'id': -1001234567890, 'type': 'channel'},
                        'caption': 'Подпись к публикации'
                    }
                },
                headers={
                    'X-Telegram-Bot-Api-Secret-Token': 'test_secret-123'
                }
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get('/api/review/items').json()['total'], 0)
        items = other_client.get('/api/review/items').json()['items']
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]['text'], 'Подпись к публикации')

    def test_telegram_webhook_fails_explicitly_when_owner_is_missing(self):
        configuration = {
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': 'test_secret-123',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': 'missing-user',
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-1001234567890'
        }
        with patch.dict('os.environ', configuration):
            status = self.client.get('/api/telegram/status')
            webhook = self.client.post(
                '/api/telegram/webhook',
                json={},
                headers={
                    'X-Telegram-Bot-Api-Secret-Token': 'test_secret-123'
                }
            )

        self.assertEqual(status.json()['status'], 'owner_not_found')
        self.assertEqual(webhook.status_code, 503)

    def test_telegram_status_reports_invalid_channel_allowlist(self):
        configuration = {
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': 'test_secret-123',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': self.user['username'],
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': 'not-a-channel-id'
        }
        with patch.dict('os.environ', configuration):
            status = self.client.get('/api/telegram/status')

        self.assertEqual(status.json()['status'], 'invalid_configuration')
        self.assertFalse(status.json()['enabled'])

    def test_telegram_webhook_rejects_oversized_and_invalid_json(self):
        configuration = {
            'TOXISCOPE_TELEGRAM_WEBHOOK_SECRET': 'test_secret-123',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': self.user['username'],
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-1001234567890'
        }
        headers = {'X-Telegram-Bot-Api-Secret-Token': 'test_secret-123'}
        with patch.dict('os.environ', configuration):
            oversized = self.client.post(
                '/api/telegram/webhook',
                content=b'x' * (web_api.TELEGRAM_WEBHOOK_MAX_BYTES + 1),
                headers={**headers, 'Content-Type': 'application/json'}
            )
            invalid = self.client.post(
                '/api/telegram/webhook',
                content=b'{invalid json',
                headers={**headers, 'Content-Type': 'application/json'}
            )

        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(invalid.status_code, 400)

    def test_review_event_ingestion_requires_authentication(self):
        unauthenticated = TestClient(web_api.app)
        self.addCleanup(unauthenticated.close)

        response = unauthenticated.post(
            '/api/review/events',
            json={'events': [{'source': 'demo', 'text': 'Review this message'}]}
        )

        self.assertEqual(response.status_code, 401)

    def test_extremism_classifier_status_is_separate_and_not_configured(self):
        with patch.object(
            web_api.extremism_target,
            'load_target_model',
            return_value=None
        ), patch.object(
            web_api,
            '_load_miws_subtype_model',
            return_value=None
        ):
            response = self.client.get('/api/extremism/status')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            'domain': 'extremism_content',
            'status': 'not_configured',
            'model': None,
            'reuses_toxicity_model': False,
            'automatic_actions': False,
            'internal_macro_f1': None,
            'internal_validation_independent': False,
            'independent_expert_test': 'not_run',
            'target_classifier': {
                'status': 'not_trained',
                'model': None,
                'labels': [
                    'extremism_candidate',
                    'terrorism_candidate',
                    'not_target'
                ],
                'scope': None,
                'evaluation_kind': None,
                'experimental': False,
                'validation_independent': False,
                'benchmark_validation_macro_f1': None,
                'extremism_decision_threshold': None,
                'source_held_out_test_macro_f1': None,
                'source_held_out_test_extremism_metrics': None,
                'aggregate_class': {
                    'label': 'extremist_related_candidate',
                    'source_labels': [
                        'extremism_candidate',
                        'terrorism_candidate'
                    ]
                },
                'miws_subtypes': {
                    'status': 'not_trained',
                    'model': None,
                    'labels': [
                        'propaganda',
                        'radicalization',
                        'recruitment'
                    ],
                    'reason': (
                        'Модель подтипов обучается отдельно на MIWS и при '
                        'наличии артефакта применяется только к '
                        'агрегированным кандидатам. Подтипы остаются слабыми '
                        'сигналами и требуют ручной проверки.'
                    )
                }
            },
            'safety_pilot': {
                'status': 'disabled',
                'model': None,
                'internal_macro_f1': None,
                'internal_validation_independent': False,
                'independent_expert_test': 'not_run'
            },
            'disclaimer': (
                'Целевые предсказания являются экспериментальными сигналами '
                'и требуют ручной проверки; они не являются юридической оценкой.'
            )
        })

    def test_benchmark_target_model_requires_explicit_environment_opt_in(self):
        with patch.object(
            web_api.extremism_target,
            'load_target_model'
        ) as load_model:
            with patch.dict('os.environ', {}, clear=True):
                web_api._load_extremism_target_model()
            load_model.assert_called_once_with(
                allow_benchmark=False,
                allow_synthetic=False
            )

            load_model.reset_mock()
            with patch.dict(
                'os.environ',
                {'TOXISCOPE_ENABLE_BENCHMARK_TARGET_MODEL': 'true'},
                clear=True
            ):
                web_api._load_extremism_target_model()
            load_model.assert_called_once_with(
                allow_benchmark=True,
                allow_synthetic=False
            )

            load_model.reset_mock()
            with patch.dict(
                'os.environ',
                {'TOXISCOPE_ENABLE_SYNTHETIC_TARGET_MODEL': 'true'},
                clear=True
            ):
                web_api._load_extremism_target_model()
            load_model.assert_called_once_with(
                allow_benchmark=False,
                allow_synthetic=True
            )

    def test_safety_pilot_is_disabled_for_status_and_review_events(self):
        with patch.object(
            web_api.extremism_target,
            'load_target_model',
            return_value=None
        ), patch.object(
            web_api,
            '_load_miws_subtype_model',
            return_value=None
        ):
            status = self.client.get('/api/extremism/status')
            created = self.client.post(
                '/api/review/events',
                json={'events': [{
                    'source': 'demo',
                    'text': 'A test message'
                }]}
            )

        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()['status'], 'not_configured')
        self.assertEqual(
            status.json()['safety_pilot']['status'],
            'disabled'
        )
        self.assertFalse(status.json()['automatic_actions'])
        self.assertFalse(status.json()['internal_validation_independent'])
        self.assertEqual(
            status.json()['target_classifier']['status'],
            'not_trained'
        )
        self.assertEqual(created.status_code, 201)
        classification = created.json()['items'][0]['classification']
        self.assertEqual(classification['status'], 'disabled')
        self.assertIsNone(classification['result'])
        self.assertNotIn('prediction', created.json()['items'][0])
        self.assertIsNone(created.json()['items'][0]['decision'])

    def test_target_inference_failure_is_reported_without_a_false_count(self):
        def fail_prediction(_texts):
            raise TypeError('sparse feature weights')

        target_model = SimpleNamespace(
            predict_batch=fail_prediction,
            metadata={'model_name': 'broken target model'}
        )
        messages = [{
            'index': 0,
            'sender': 'Alice',
            'text': 'A test message'
        }]
        with patch.object(
            web_api,
            '_load_extremism_target_model',
            return_value=target_model
        ):
            summary = web_api._classify_analysis_messages_with_target(
                messages
            )

        self.assertEqual(summary['status'], 'unavailable')
        self.assertEqual(summary['error_type'], 'TypeError')
        self.assertEqual(summary['candidate_count'], 0)
        self.assertEqual(
            messages[0]['extremism_target']['status'],
            'unavailable'
        )

    def test_target_classifier_status_reports_active_expert_model(self):
        target_model = SimpleNamespace(
            metadata={
                'model_name': 'test target classifier',
                'target_labels': [
                    'extremism_candidate',
                    'not_target'
                ],
                'scope': 'benchmark_extremism_category_unsafe_vs_other',
                'validation': {
                    'independent': False,
                    'selected_candidate': 'word_svm_c1',
                    'candidate_metrics': {
                        'word_svm_c1': {'macro_f1_mean': 0.68}
                    }
                },
                'decision_thresholds': {'extremism_candidate': 0.1},
                'source_held_out_test': {
                    'metrics': {'macro_f1': 0.73}
                }
            }
        )
        with (
            patch.object(
                web_api.extremism_target,
                'load_target_model',
                return_value=target_model
            )
        ):
            response = self.client.get('/api/extremism/status')

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body['status'], 'target_classifier_active')
        self.assertEqual(
            body['target_classifier']['status'],
            'active'
        )
        self.assertEqual(
            body['target_classifier']['source_held_out_test_macro_f1'],
            0.73
        )
        self.assertEqual(
            body['target_classifier']['labels'],
            ['extremism_candidate', 'not_target']
        )
        self.assertEqual(
            body['target_classifier']['scope'],
            'benchmark_extremism_category_unsafe_vs_other'
        )
        self.assertEqual(
            body['target_classifier']['benchmark_validation_macro_f1'],
            0.68
        )
        self.assertEqual(
            body['target_classifier']['extremism_decision_threshold'],
            0.1
        )
        self.assertFalse(
            body['target_classifier']['validation_independent']
        )
        self.assertIsNone(
            body['target_classifier'][
                'source_held_out_test_extremism_metrics'
            ]
        )
        self.assertFalse(body['automatic_actions'])

    def test_review_events_are_persisted_and_can_be_triaged(self):
        with patch.object(
            web_api,
            '_load_extremism_target_model',
            return_value=None
        ):
            response = self.client.post(
                '/api/review/events',
                json={'events': [{
                    'source': 'demo',
                    'event_id': 'sample-1',
                    'text': 'Проверочное сообщение',
                    'context': 'Предыдущее сообщение'
                }]}
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()['created'], 1)
        item = response.json()['items'][0]
        self.assertEqual(item['domain'], 'extremism_content')
        self.assertEqual(item['review_status'], 'pending')
        self.assertIsNone(item['decision'])
        self.assertNotIn('prediction', item)
        self.assertEqual(
            item['classification'],
            {'status': 'disabled', 'result': None}
        )
        self.assertEqual(
            item['target_classification'],
            {
                'status': 'not_trained',
                'result': None,
                'aggregate_label': 'extremist_related_candidate',
                'miws_subtypes': {
                    'status': 'not_applicable',
                    'result': None
                }
            }
        )
        self.assertGreaterEqual(item['review_age_seconds'], 0)

        listed = self.client.get('/api/review/items?status=pending')
        reviewed = self.client.patch(
            f"/api/review/items/{item['id']}",
            json={
                'decision': 'needs_expert_review',
                'note': 'Нужна оценка специалиста.'
            }
        )
        reviewed_list = self.client.get('/api/review/items?status=reviewed')

        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()['total'], 1)
        self.assertEqual(
            listed.json()['items'][0]['text'],
            'Проверочное сообщение'
        )
        self.assertEqual(reviewed.status_code, 200)
        self.assertEqual(
            reviewed.json()['item']['review_status'],
            'reviewed'
        )
        self.assertEqual(
            reviewed.json()['item']['decision'],
            'needs_expert_review'
        )
        self.assertIsNotNone(reviewed.json()['item']['reviewed_at'])
        self.assertIsNotNone(
            reviewed.json()['item']['review_latency_seconds']
        )
        self.assertEqual(
            reviewed_list.json()['items'][0]['note'],
            'Нужна оценка специалиста.'
        )
        self.assertIsNotNone(
            reviewed_list.json()['items'][0]['review_latency_seconds']
        )

    def test_manual_review_annotations_export_only_owned_labeled_records(self):
        created = self.client.post(
            '/api/review/events',
            json={'events': [
                {
                    'source': 'private-channel-123',
                    'text': '=SUM(1,1)',
                    'context': 'Context',
                    'event_id': 'labeled'
                },
                {
                    'source': 'private-channel-123',
                    'text': 'Unlabeled record',
                    'event_id': 'unlabeled'
                }
            ]}
        ).json()['items']
        labeled = self.client.patch(
            f"/api/review/items/{created[0]['id']}",
            json={
                'decision': 'needs_expert_review',
                'annotation_label': 'extremism_candidate',
                'note': '+Needs expert review'
            }
        )
        self.client.patch(
            f"/api/review/items/{created[1]['id']}",
            json={'decision': 'uncertain'}
        )

        response = self.client.get('/api/review/annotations/export')
        rows = list(csv.DictReader(
            io.StringIO(response.content.decode('utf-8-sig'))
        ))

        self.assertEqual(labeled.status_code, 200)
        self.assertEqual(
            labeled.json()['item']['annotation_label'],
            'extremism_candidate'
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['annotation_label'], 'extremism_candidate')
        self.assertEqual(rows[0]['source_group'].split('-')[0], 'source')
        self.assertEqual(rows[0]['text'], "'=SUM(1,1)")
        self.assertEqual(rows[0]['annotation_note'], "'+Needs expert review")
        self.assertNotIn('private-channel-123', response.text)

        other_client = TestClient(web_api.app)
        self.addCleanup(other_client.close)
        other_client.post(
            '/api/auth/register',
            json={
                'username': 'review-user',
                'password': 'another-long-password'
            }
        )
        other_export = other_client.get('/api/review/annotations/export')
        other_rows = list(csv.DictReader(
            io.StringIO(other_export.content.decode('utf-8-sig'))
        ))
        self.assertEqual(other_rows, [])

    def test_existing_review_database_is_migrated_for_manual_annotations(self):
        database_path = Path(self.auth_directory.name) / 'legacy.sqlite3'
        connection = sqlite3.connect(database_path)
        connection.execute(
            '''
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at INTEGER NOT NULL
            )
            '''
        )
        connection.execute(
            '''
            CREATE TABLE review_items (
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
        connection.close()

        with patch.object(auth_store, 'AUTH_DB_PATH', database_path):
            auth_store.initialize_auth_db()
            with auth_store._connect() as migrated:
                columns = {
                    column['name']
                    for column in migrated.execute(
                        'PRAGMA table_info(review_items)'
                    )
                }
                tables = {
                    row['name']
                    for row in migrated.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }

        self.assertIn('annotation_label', columns)
        self.assertIn('review_source_aliases', tables)

    def test_review_events_are_idempotent_and_owner_scoped(self):
        first = self.client.post(
            '/api/review/events',
            json={'events': [{
                'source': 'demo',
                'event_id': 'same-event',
                'text': 'Original content'
            }]}
        ).json()['items'][0]
        duplicate = self.client.post(
            '/api/review/events',
            json={'events': [{
                'source': 'demo',
                'event_id': 'same-event',
                'text': 'Changed duplicate content'
            }]}
        )

        self.assertEqual(duplicate.status_code, 201)
        self.assertEqual(duplicate.json()['created'], 0)
        self.assertEqual(duplicate.json()['items'][0]['id'], first['id'])
        self.assertEqual(
            duplicate.json()['items'][0]['text'],
            'Original content'
        )

        other_client = TestClient(web_api.app)
        self.addCleanup(other_client.close)
        registration = other_client.post(
            '/api/auth/register',
            json={
                'username': 'review-user',
                'password': 'another-long-password'
            }
        )
        self.assertEqual(registration.status_code, 201)
        self.assertEqual(
            other_client.get(f"/api/review/items/{first['id']}").status_code,
            404
        )
        self.assertEqual(other_client.get('/api/review/items').json()['total'], 0)

    def test_review_event_batch_and_decision_are_validated(self):
        too_many_events = self.client.post(
            '/api/review/events',
            json={'events': [
                {'source': 'demo', 'text': f'Message {index}'}
                for index in range(51)
            ]}
        )
        created = self.client.post(
            '/api/review/events',
            json={'events': [{'source': 'demo', 'text': 'Valid message'}]}
        ).json()['items'][0]
        invalid_decision = self.client.patch(
            f"/api/review/items/{created['id']}",
            json={'decision': 'extremist'}
        )
        invalid_annotation = self.client.patch(
            f"/api/review/items/{created['id']}",
            json={
                'decision': 'uncertain',
                'annotation_label': 'confirmed_extremism'
            }
        )

        self.assertEqual(too_many_events.status_code, 422)
        self.assertEqual(invalid_decision.status_code, 422)
        self.assertEqual(invalid_annotation.status_code, 422)

    def test_review_queue_can_be_cleared_without_affecting_analysis_history(self):
        auth_store.save_analysis({
            'id': 'review-clear-analysis',
            'owner_id': self.user['id'],
            'filename': 'chat.html',
            'model': 'test',
            'created_at': datetime.now().isoformat(),
            'completed_at': datetime.now().isoformat(),
            'stats': {},
            'labels': [],
            'messages': []
        })
        created = self.client.post(
            '/api/review/events',
            json={'events': [
                {'source': 'demo', 'text': 'First message'},
                {'source': 'demo', 'text': 'Second message'}
            ]}
        ).json()['items']
        self.client.patch(
            f"/api/review/items/{created[0]['id']}",
            json={
                'decision': 'needs_expert_review',
                'annotation_label': 'terrorism_candidate'
            }
        )

        cleared = self.client.delete('/api/review/items')
        with auth_store._connect() as connection:
            alias_count = connection.execute(
                'SELECT COUNT(*) FROM review_source_aliases WHERE owner_id = ?',
                (self.user['id'],)
            ).fetchone()[0]

        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()['removed_items'], 2)
        self.assertEqual(alias_count, 0)
        self.assertEqual(self.client.get('/api/review/items').json()['total'], 0)
        self.assertEqual(self.client.get('/api/analyses').json()['total'], 1)

    def test_review_event_text_and_source_cannot_be_blank(self):
        response = self.client.post(
            '/api/review/events',
            json={'events': [{'source': '   ', 'text': '   '}]}
        )

        self.assertEqual(response.status_code, 422)

    def test_completed_analysis_is_persisted_by_background_worker(self):
        job_id = 'worker-persisted-analysis'
        job = {
            'id': job_id,
            'owner_id': self.user['id'],
            'filename': 'worker.html',
            'status': 'queued',
            'created_at': '2026-03-01T10:00:00'
        }
        with web_api.jobs_lock:
            web_api.jobs[job_id] = job
        self.addCleanup(web_api.jobs.pop, job_id, None)

        model = SimpleNamespace(labels=['Не токсичность', 'Оскорбление'])
        fake_analyser = SimpleNamespace(
            explore=lambda _path: True,
            model=model,
            messages=[{
                'sender': 'Alice',
                'text': 'Проверка',
                'timestamp': '2026-03-01T10:00:00'
            }],
            probas=[[0.1, 0.9]],
            preds=['Оскорбление'],
            classifications=[{
                'prediction': 'Оскорбление',
                'confidence': 0.9,
                'is_toxic': True,
                'category_matches': [{
                    'label': 'Оскорбление',
                    'probability': 0.9,
                    'threshold': 0.5,
                    'source': 'model',
                    'threshold_status': 'internal_validation_provisional'
                }]
            }],
            sentiments=[{'sentiment': 'негативный'}],
            analysis_stats={'total_messages': 1}
        )
        fake_target = SimpleNamespace(
            predict_batch=lambda texts: [{
                'predicted_label': 'extremism_candidate',
                'scores': {
                    'extremism_candidate': 0.7,
                    'not_target': 0.3
                },
                'scope': 'benchmark_extremism_category_unsafe_vs_other',
                'evidence_terms': [{
                    'term': 'проверка',
                    'contribution': 0.25
                }],
                'human_review_required': True,
                'disclaimer': 'Benchmark signal; human review required.'
            } for _ in texts],
            metadata={
                'model_name': 'test target classifier',
                'target_labels': [
                    'extremism_candidate',
                    'not_target'
                ],
                'scope': 'benchmark_extremism_category_unsafe_vs_other',
                'validation': {
                    'independent': False,
                    'selected_candidate': 'word_svm_c1',
                    'candidate_metrics': {
                        'word_svm_c1': {'macro_f1_mean': 0.68}
                    }
                },
                'decision_thresholds': {'extremism_candidate': 0.1},
                'disclaimer': 'Benchmark signal; human review required.',
                'source_held_out_test': {
                    'status': 'not_available',
                    'metrics': None
                }
            }
        )
        with tempfile.TemporaryDirectory() as upload_dir:
            file_path = Path(upload_dir) / 'worker.html'
            file_path.write_text('<html></html>', encoding='utf-8')
            with (
                patch.object(web_api, '_get_analyser', return_value=fake_analyser),
                patch.object(web_api, '_selected_model_name', return_value='RuModernBERT-small'),
                patch.object(
                    web_api,
                    '_load_extremism_target_model',
                    return_value=fake_target
                )
            ):
                web_api._run_analysis(job_id, file_path)

        persisted = auth_store.get_analysis(job_id, self.user['id'])
        response = self.client.get(f'/api/analyses/{job_id}')
        self.assertEqual(persisted['status'], 'completed')
        self.assertEqual(persisted['filename'], 'worker.html')
        self.assertEqual(persisted['messages'][0]['prediction'], 'Оскорбление')
        self.assertNotIn('extremism_pilot', persisted)
        self.assertNotIn(
            'extremism_pilot',
            persisted['messages'][0]
        )
        self.assertEqual(
            persisted['messages'][0]['extremism_target']['result'][
                'predicted_label'
            ],
            'extremism_candidate'
        )
        self.assertEqual(
            persisted['extremism_target']['candidate_count'],
            1
        )
        self.assertEqual(
            persisted['extremism_target']['candidate_examples'][0][
                'evidence_terms'
            ][0]['term'],
            'проверка'
        )
        self.assertIsNone(
            persisted['extremism_target']['source_held_out_test_macro_f1']
        )
        self.assertEqual(
            persisted['extremism_target']['benchmark_validation_macro_f1'],
            0.68
        )
        self.assertEqual(
            persisted['extremism_target']['decision_threshold'],
            0.1
        )
        self.assertFalse(
            persisted['extremism_target']['validation_independent']
        )
        self.assertEqual(
            persisted['extremism_target']['disclaimer'],
            'Benchmark signal; human review required.'
        )
        self.assertEqual(
            response.json()['messages'][0]['extremism_target']['result'][
                'predicted_label'
            ],
            'extremism_candidate'
        )
        self.assertNotIn(
            'extremism_pilot',
            response.json()['messages'][0]
        )
        self.assertEqual(
            persisted['label_sources'],
            {'Не токсичность': 'model', 'Оскорбление': 'model'}
        )

    def test_analysis_history_is_isolated_by_owner(self):
        auth_store.save_analysis({
            'id': 'private-persisted-analysis',
            'owner_id': self.user['id'],
            'filename': 'private.html',
            'model': 'RuModernBERT-small',
            'created_at': '2026-03-01T10:00:00',
            'completed_at': '2026-03-01T10:01:00',
            'stats': {},
            'labels': [],
            'messages': []
        })
        other_client = TestClient(web_api.app)
        self.addCleanup(other_client.close)
        other_client.post(
            '/api/auth/register',
            json={'username': 'isolated-user', 'password': 'another-long-password'}
        )

        history = other_client.get('/api/analyses')
        detail = other_client.get(
            '/api/analyses/private-persisted-analysis'
        )
        deletion = other_client.delete(
            '/api/analyses/private-persisted-analysis'
        )

        self.assertEqual(history.status_code, 200)
        self.assertEqual(history.json()['total'], 0)
        self.assertEqual(detail.status_code, 404)
        self.assertEqual(deletion.status_code, 404)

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

    def test_multilabel_summary_counts_unique_toxic_messages_and_overlaps(self):
        summary = web_api._classification_summary([
            {
                'text': 'one',
                'prediction': 'Оскорбление',
                'is_toxic': True,
                'category_matches': [
                    {'label': 'Токсичность'},
                    {'label': 'Оскорбление'}
                ]
            },
            {
                'text': 'two',
                'prediction': 'Угроза',
                'is_toxic': True,
                'category_matches': [
                    {'label': 'Угроза'},
                    {'label': 'Оскорбление'}
                ]
            },
            {
                'text': 'related only',
                'prediction': 'Не токсичность',
                'is_toxic': False,
                'category_matches': [
                    {'label': 'Сексуальный контент'}
                ]
            }
        ])

        self.assertEqual(summary['processed_messages'], 3)
        self.assertEqual(summary['toxic_messages'], 2)
        self.assertEqual(summary['non_toxic_messages'], 1)
        self.assertTrue(summary['category_counts_overlap'])
        self.assertEqual(summary['class_distribution'], {
            'Токсичность': 1,
            'Оскорбление': 2,
            'Угроза': 1,
            'Сексуальный контент': 1,
            'Не токсичность': 1
        })

    def test_upload_rejects_unsupported_file_extension(self):
        response = self.client.post(
            '/api/analyses',
            files={'file': ('chat.rtf', b'not supported', 'text/plain')}
        )

        self.assertEqual(response.status_code, 415)

    def test_upload_queues_html_file_and_status_is_readable(self):
        with tempfile.TemporaryDirectory() as upload_dir:
            self._assert_upload_queued(upload_dir, 'chat.html', 'text/html')

    def test_upload_queues_supported_document_formats(self):
        for extension, content_type in (
            ('pdf', 'application/pdf'),
            ('docx', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'),
            ('txt', 'text/plain'),
            ('csv', 'text/csv')
        ):
            with self.subTest(extension=extension):
                with tempfile.TemporaryDirectory() as upload_dir:
                    self._assert_upload_queued(
                        upload_dir,
                        f'document.{extension}',
                        content_type
                    )

    def test_upload_queues_multiple_export_files_as_one_analysis(self):
        with tempfile.TemporaryDirectory() as upload_dir:
            with (
                patch.object(web_api.executor, 'submit') as submit,
                patch.object(web_api, 'UPLOAD_DIR', Path(upload_dir))
            ):
                response = self.client.post(
                    '/api/analyses',
                    files=[
                        (
                            'files',
                            (
                                'telegram-export/messages.html',
                                b'<html></html>',
                                'text/html'
                            )
                        ),
                        (
                            'files',
                            (
                                'telegram-export/messages2.html',
                                b'<html></html>',
                                'text/html'
                            )
                        ),
                        (
                            'files',
                            (
                                'telegram-export/photo.jpg',
                                b'ignored media',
                                'image/jpeg'
                            )
                        )
                    ]
                )
                self.assertEqual(response.status_code, 202)
                job_id = response.json()['id']
                job = auth_store.get_analysis_job(
                    job_id, self.user['id']
                )
                upload_path = Path(job['file_path'])
                self.assertTrue(upload_path.is_dir())
                self.assertTrue(
                    (upload_path / 'telegram-export' / 'messages.html').is_file()
                )
                self.assertTrue(
                    (upload_path / 'telegram-export' / 'messages2.html').is_file()
                )
                self.assertEqual(job['filename'], 'telegram-export (2 файлов)')
                submit.assert_called_once_with(
                    web_api._run_analysis,
                    job_id,
                    upload_path
                )

                with web_api.jobs_lock:
                    web_api.jobs.pop(job_id, None)
                auth_store.delete_analysis_job(job_id, self.user['id'])
                web_api._remove_upload_path(upload_path)

    def test_analysis_queue_is_capacity_limited_in_persistent_store(self):
        created_jobs = []
        with tempfile.TemporaryDirectory() as upload_dir:
            for index in range(web_api.MAX_PENDING_JOBS):
                job_id = f'capacity-job-{index}'
                job = {
                    'id': job_id,
                    'owner_id': self.user['id'],
                    'filename': f'{job_id}.txt',
                    'file_path': str(Path(upload_dir) / f'{job_id}.txt'),
                    'created_at': '2026-03-01T10:00:00'
                }
                self.assertTrue(
                    auth_store.reserve_analysis_job(
                        job, web_api.MAX_PENDING_JOBS
                    )
                )
                auth_store.update_analysis_job(job_id, 'queued')
                created_jobs.append(job_id)

            overflow_job = {
                'id': 'capacity-overflow',
                'owner_id': self.user['id'],
                'filename': 'overflow.txt',
                'file_path': str(Path(upload_dir) / 'overflow.txt'),
                'created_at': '2026-03-01T10:00:00'
            }
            self.assertFalse(
                auth_store.reserve_analysis_job(
                    overflow_job, web_api.MAX_PENDING_JOBS
                )
            )

        for job_id in created_jobs:
            auth_store.delete_analysis_job(job_id, self.user['id'])

    def test_analysis_queue_recovers_after_restart_and_expires_partial_upload(self):
        with tempfile.TemporaryDirectory() as upload_dir:
            queued_path = Path(upload_dir) / 'queued.txt'
            queued_path.write_text('queued content', encoding='utf-8')
            queued_job = {
                'id': 'recoverable-job',
                'owner_id': self.user['id'],
                'filename': 'queued.txt',
                'file_path': str(queued_path),
                'created_at': '2026-03-01T10:00:00'
            }
            self.assertTrue(
                auth_store.reserve_analysis_job(
                    queued_job, web_api.MAX_PENDING_JOBS
                )
            )
            auth_store.update_analysis_job(
                queued_job['id'],
                'running',
                started_at='2026-03-01T10:01:00'
            )

            partial_path = Path(upload_dir) / 'partial.txt'
            partial_path.write_text('partial upload', encoding='utf-8')
            partial_job = {
                'id': 'partial-upload-job',
                'owner_id': self.user['id'],
                'filename': 'partial.txt',
                'file_path': str(partial_path),
                'created_at': '2026-03-01T10:00:00'
            }
            self.assertTrue(
                auth_store.reserve_analysis_job(
                    partial_job, web_api.MAX_PENDING_JOBS
                )
            )

            with (
                patch.object(web_api, 'UPLOAD_DIR', Path(upload_dir)),
                patch.object(web_api.executor, 'submit') as submit
            ):
                web_api.recover_analysis_queue()

            recovered = auth_store.get_analysis_job(
                queued_job['id'], self.user['id']
            )
            abandoned = auth_store.get_analysis_job(
                partial_job['id'], self.user['id']
            )
            self.assertEqual(recovered['status'], 'queued')
            self.assertIsNone(recovered['started_at'])
            self.assertEqual(abandoned['status'], 'failed')
            self.assertFalse(partial_path.exists())
            submit.assert_called_once()
            self.assertEqual(
                submit.call_args.args,
                (web_api._run_analysis, queued_job['id'], queued_path)
            )
            with web_api.jobs_lock:
                web_api.jobs.pop(queued_job['id'], None)

            for job in auth_store.delete_all_analysis_jobs(self.user['id']):
                Path(job['file_path']).unlink(missing_ok=True)

    def test_application_lifespan_recovers_persistent_analysis_queue(self):
        with tempfile.TemporaryDirectory() as upload_dir:
            queued_path = Path(upload_dir) / 'startup-recovery.txt'
            queued_path.write_text('queued content', encoding='utf-8')
            job = {
                'id': 'startup-recovery-job',
                'owner_id': self.user['id'],
                'filename': queued_path.name,
                'file_path': str(queued_path),
                'created_at': '2026-03-01T10:00:00'
            }
            self.assertTrue(
                auth_store.reserve_analysis_job(
                    job, web_api.MAX_PENDING_JOBS
                )
            )
            auth_store.update_analysis_job(job['id'], 'running')

            with patch.object(web_api.executor, 'submit') as submit:
                with TestClient(web_api.app):
                    recovered = auth_store.get_analysis_job(
                        job['id'], self.user['id']
                    )

            self.assertEqual(recovered['status'], 'queued')
            self.assertIsNone(recovered['started_at'])
            submit.assert_called_once_with(
                web_api._run_analysis,
                job['id'],
                queued_path
            )
            with web_api.jobs_lock:
                web_api.jobs.pop(job['id'], None)
            auth_store.delete_analysis_job(job['id'], self.user['id'])

    def _assert_upload_queued(self, upload_dir, filename, content_type):
        suffix = Path(filename).suffix
        with (
            patch.object(web_api.executor, 'submit') as submit,
            patch.object(web_api, 'UPLOAD_DIR', Path(upload_dir))
        ):
            response = self.client.post(
                '/api/analyses',
                files={'file': (filename, b'test document contents', content_type)}
            )
            job_id = response.json()['id']
            status = self.client.get(f'/api/analyses/{job_id}')
            stored_job = auth_store.get_analysis_job(
                job_id, self.user['id']
            )
            stored_path = web_api.UPLOAD_DIR / f'{job_id}{suffix}'
            stored_path.unlink(missing_ok=True)
            auth_store.delete_analysis_job(job_id, self.user['id'])
            with web_api.jobs_lock:
                web_api.jobs.pop(job_id, None)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(status.json()['status'], 'queued')
        self.assertEqual(stored_job['status'], 'queued')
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
            'is_toxic': True,
            'category_matches': [
                {
                    'label': 'Токсичность',
                    'probability': 0.82,
                    'threshold': 0.5,
                    'source': 'model',
                    'threshold_status': 'binary_holdout_default'
                },
                {
                    'label': 'Оскорбление',
                    'probability': 0.91,
                    'threshold': 0.8,
                    'source': 'model',
                    'threshold_status': 'internal_validation_provisional'
                }
            ],
            'probabilities': {
                'Не токсичность': 0.09,
                'Токсичность': 0.82,
                'Оскорбление': 0.91
            },
            'sentiment': 'негативный',
            'extremism_pilot': {
                'status': 'pilot_signal',
                'result': {'signal': 'uncertain', 'unsafe_score': 0.48}
            },
            'extremism_target': {
                'status': 'target_prediction',
                'result': {
                    'predicted_label': 'extremism_candidate',
                    'evidence_terms': [{
                        'term': 'candidate',
                        'contribution': 0.4
                    }],
                    'scores': {
                        'extremism_candidate': 0.8,
                        'terrorism_candidate': 0.1,
                        'not_target': 0.1
                    }
                }
            }
        }
        lower_confidence_message = {
            **message,
            'index': 1,
            'sender': 'Bob',
            'text': 'Проверочное сообщение',
            'prediction': 'Не токсичность',
            'confidence': 0.6,
            'is_toxic': False,
            'category_matches': [],
            'probabilities': {
                'Не токсичность': 0.6,
                'Токсичность': 0.3,
                'Оскорбление': 0.4
            },
            'extremism_target': {
                'status': 'target_prediction',
                'result': {'predicted_label': 'not_target'}
            }
        }
        terrorism_message = {
            **lower_confidence_message,
            'index': 2,
            'sender': 'Carol',
            'extremism_target': {
                'status': 'target_prediction',
                'result': {'predicted_label': 'terrorism_candidate'}
            }
        }
        unassessed_message = {
            **lower_confidence_message,
            'index': 3,
            'sender': 'Dana',
            'extremism_target': {
                'status': 'not_evaluated',
                'result': None
            }
        }
        with web_api.jobs_lock:
            web_api.jobs[job_id] = {
                'id': job_id,
                'owner_id': self.user['id'],
                'filename': 'chat.html',
                'status': 'completed',
                'model': 'RuModernBERT-small',
                'stats': {'total_messages': 1},
                'extremism_pilot': {
                    'status': 'evaluated',
                    'signal_counts': {'uncertain': 1}
                },
                'extremism_target': {
                    'status': 'evaluated',
                    'predicted_counts': {'extremism_candidate': 1}
                },
                'labels': [
                    'Не токсичность', 'Токсичность', 'Оскорбление'
                ],
                'messages': [
                    message,
                    lower_confidence_message,
                    terrorism_message,
                    unassessed_message
                ]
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
            destructive_results = self.client.get(
                f'/api/analyses/{job_id}',
                params={'destructive_only': 'true'}
            )
            target_results = self.client.get(
                f'/api/analyses/{job_id}',
                params={'target_class': 'extremism_candidate'}
            )
            aggregate_target_results = self.client.get(
                f'/api/analyses/{job_id}',
                params={
                    'target_class': 'extremist_related_candidate'
                }
            )
            unassessed_results = self.client.get(
                f'/api/analyses/{job_id}',
                params={'target_class': 'not_evaluated'}
            )
            unassessed_export = self.client.get(
                f'/api/analyses/{job_id}/export',
                params={
                    'format': 'json',
                    'target_class': 'not_evaluated'
                }
            )
            overlapping_category_results = self.client.get(
                f'/api/analyses/{job_id}',
                params={'category': 'Токсичность'}
            )
            multi_category_results = self.client.get(
                f'/api/analyses/{job_id}',
                params={
                    'category': 'Оскорбление,Токсичность',
                    'sort': 'confidence_desc'
                }
            )
            confidence_sorted_results = self.client.get(
                f'/api/analyses/{job_id}',
                params={'sort': 'confidence_asc'}
            )
            filtered_json_export = self.client.get(
                f'/api/analyses/{job_id}/export',
                params={
                    'format': 'json',
                    'category': 'Оскорбление',
                    'query': 'alice',
                    'min_confidence': 0.75
                }
            )
            second_page = self.client.get(
                f'/api/analyses/{job_id}',
                params={'page': 2, 'page_size': 1}
            )
            export = self.client.get(
                f'/api/analyses/{job_id}/export',
                params={'format': 'csv'}
            )
            json_export = self.client.get(
                f'/api/analyses/{job_id}/export',
                params={'format': 'json'}
            )
        finally:
            with web_api.jobs_lock:
                web_api.jobs.pop(job_id, None)

        self.assertEqual(results.status_code, 200)
        self.assertEqual(results.json()['total_filtered'], 1)
        self.assertEqual(results.json()['messages'][0]['prediction'], 'Оскорбление')
        self.assertEqual(destructive_results.status_code, 200)
        self.assertEqual(destructive_results.json()['total_filtered'], 1)
        self.assertEqual(
            destructive_results.json()['messages'][0]['prediction'],
            'Оскорбление'
        )
        self.assertEqual(target_results.status_code, 200)
        self.assertEqual(target_results.json()['total_filtered'], 1)
        self.assertEqual(
            target_results.json()['messages'][0]['extremism_target'][
                'result'
            ]['predicted_label'],
            'extremism_candidate'
        )
        self.assertEqual(aggregate_target_results.status_code, 200)
        self.assertEqual(
            aggregate_target_results.json()['total_filtered'],
            2
        )
        self.assertEqual(unassessed_results.status_code, 200)
        self.assertEqual(unassessed_results.json()['total_filtered'], 1)
        self.assertEqual(
            unassessed_results.json()['messages'][0]['sender'],
            'Dana'
        )
        self.assertEqual(unassessed_export.status_code, 200)
        self.assertEqual(
            [row['sender'] for row in unassessed_export.json()['messages']],
            ['Dana']
        )
        self.assertEqual(overlapping_category_results.status_code, 200)
        self.assertEqual(
            overlapping_category_results.json()['messages'][0]['prediction'],
            'Оскорбление'
        )
        self.assertEqual(multi_category_results.status_code, 200)
        self.assertGreaterEqual(
            multi_category_results.json()['total_filtered'],
            1
        )
        sorted_messages = confidence_sorted_results.json()['messages']
        if len(sorted_messages) >= 2:
            confidences = [
                float(message['confidence'])
                for message in sorted_messages
            ]
            self.assertEqual(confidences, sorted(confidences))
        self.assertEqual(filtered_json_export.status_code, 200)
        filtered_payload = filtered_json_export.json()
        self.assertEqual(len(filtered_payload['messages']), 1)
        self.assertEqual(
            filtered_payload['messages'][0]['prediction'],
            'Оскорбление'
        )
        self.assertEqual(second_page.status_code, 200)
        self.assertEqual(second_page.json()['page'], 2)
        self.assertEqual(second_page.json()['total_pages'], 4)
        self.assertEqual(
            second_page.json()['messages'][0]['text'],
            'Проверочное сообщение'
        )
        self.assertEqual(export.status_code, 200)
        csv_rows = list(csv.reader(io.StringIO(export.text.lstrip('\ufeff'))))
        self.assertEqual(csv_rows[1][2], "'=1+1")
        self.assertNotIn('Pilot signal', csv_rows[0])
        self.assertNotIn('Pilot unsafe score', csv_rows[0])
        self.assertIn('Target extremism label', csv_rows[0])
        self.assertIn('Extremist-related class', csv_rows[0])
        self.assertIn('Target extremism scores', csv_rows[0])
        self.assertIn('Target evidence terms', csv_rows[0])
        self.assertIn('Matched categories', csv_rows[0])
        self.assertEqual(csv_rows[1][9], 'extremism_candidate')
        self.assertEqual(
            csv_rows[1][10],
            'extremist_related_candidate'
        )
        self.assertIn('candidate', csv_rows[1][12])
        self.assertEqual(
            json_export.json()['extremism_pilot']['status'],
            'evaluated'
        )
        self.assertEqual(
            json_export.json()['extremism_target']['status'],
            'evaluated'
        )
        self.assertEqual(
            json_export.json()['messages'][0]['category_matches'][0]['label'],
            'Токсичность'
        )

    def test_target_classification_can_be_retried_for_saved_analysis(self):
        job_id = 'saved-analysis-target-retry'
        now = datetime.now().astimezone().isoformat()
        auth_store.save_analysis({
            'id': job_id,
            'owner_id': self.user['id'],
            'filename': 'saved.txt',
            'model': 'RuModernBERT-small',
            'created_at': now,
            'completed_at': now,
            'status': 'completed',
            'stats': {
                'processed_messages': 2,
                'toxic_messages': 1
            },
            'labels': ['Не токсичность', 'Оскорбление'],
            'messages': [
                {
                    'index': 0,
                    'sender': 'Alice',
                    'text': 'A candidate cue appears here.',
                    'timestamp': '',
                    'prediction': 'Оскорбление',
                    'confidence': 0.9,
                    'probabilities': {
                        'Не токсичность': 0.1,
                        'Оскорбление': 0.9
                    },
                    'sentiment': '',
                    'extremism_target': {
                        'status': 'unavailable',
                        'result': None
                    }
                },
                {
                    'index': 1,
                    'sender': 'Bob',
                    'text': 'A neutral message.',
                    'timestamp': '',
                    'prediction': 'Не токсичность',
                    'confidence': 0.8,
                    'probabilities': {
                        'Не токсичность': 0.8,
                        'Оскорбление': 0.2
                    },
                    'sentiment': '',
                    'extremism_target': {
                        'status': 'unavailable',
                        'result': None
                    }
                }
            ]
        })
        target_model = SimpleNamespace(
            predict_batch=lambda texts: [
                {
                    'predicted_label': (
                        'extremism_candidate'
                        if 'candidate' in text
                        else 'not_target'
                    ),
                    'scores': {
                        'extremism_candidate': 0.8,
                        'not_target': 0.2
                    },
                    'evidence_terms': [{
                        'term': 'candidate',
                        'contribution': 0.4
                    }],
                    'scope': (
                        'benchmark_extremism_category_unsafe_vs_other'
                    ),
                    'human_review_required': True,
                    'disclaimer': 'Требуется ручная проверка.'
                }
                for text in texts
            ],
            metadata={
                'model_name': 'test target classifier',
                'target_labels': [
                    'extremism_candidate',
                    'not_target'
                ],
                'scope': 'benchmark_extremism_category_unsafe_vs_other',
                'validation': {'metrics': {'macro_f1_mean': 0.62}},
                'decision_thresholds': {
                    'extremism_candidate': 0.1
                },
                'disclaimer': 'Требуется ручная проверка.'
            }
        )
        with patch.object(
            web_api,
            '_load_extremism_target_model',
            return_value=target_model
        ):
            response = self.client.post(
                f'/api/analyses/{job_id}/target-classification'
            )

        self.assertEqual(response.status_code, 200)
        summary = response.json()['extremism_target']
        self.assertEqual(summary['status'], 'evaluated')
        self.assertEqual(summary['candidate_count'], 1)
        self.assertEqual(
            summary['candidate_examples'][0]['evidence_terms'][0]['term'],
            'candidate'
        )
        persisted = auth_store.get_analysis(job_id, self.user['id'])
        self.assertEqual(persisted['stats']['toxic_messages'], 1)
        self.assertEqual(
            persisted['messages'][0]['extremism_target']['result'][
                'predicted_label'
            ],
            'extremism_candidate'
        )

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

        self.assertIn('<title>ToxiScope — текстовый анализатор</title>', html)
        self.assertIn('id="telegram-web-export-form"', html)
        self.assertIn('Разовая выгрузка HTML без API', html)
        self.assertIn('Получить HTML и запустить анализ', html)
        self.assertIn('Количество последних публикаций (до 500)', html)
        self.assertIn('min="1" max="500" value="500"', html)
        self.assertIn(
            '<details id="parsing-report" class="parsing-report hidden">',
            html
        )
        self.assertIn('<summary id="parsing-report-summary">', html)
        self.assertIn('id="load-more-messages"', html)
        self.assertNotIn('id="next-page"', html)
        self.assertIn('id="confidence-filter"', html)
        self.assertIn('id="sender-filter"', html)
        self.assertIn('id="date-from-filter"', html)
        self.assertIn('id="date-to-filter"', html)
        self.assertIn('aria-label="Основная навигация"', html)
        self.assertIn('id="app-shell"', html)
        self.assertIn('id="auth-form"', html)
        self.assertIn('id="history-section"', html)
        self.assertIn('id="history-list"', html)
        self.assertIn('/api/analyses?page=${state.historyPage}', script)
        self.assertIn('id="password-visibility-toggle"', html)
        self.assertIn('id="remembered-accounts"', html)
        self.assertIn('id="retention-days"', html)
        self.assertIn('id="delete-all-analyses"', html)
        self.assertIn('id="admin-users-section"', html)
        self.assertIn('id="account-avatar"', html)
        self.assertIn('id="sources-section"', html)
        self.assertIn('id="destructive-chart"', html)
        self.assertIn('aria-pressed="false"', html)
        self.assertIn('id="destructive-percentage"', html)
        for label in ('Обзор', 'Новый анализ', 'Результаты', 'Модель'):
            self.assertIn(f'aria-label="{label}" title="{label}"', html)
            self.assertIn(f'<span class="nav-label">{label}</span>', html)
        for section in (
            'overview', 'new-analysis', 'sources-section',
            'history-section', 'results-section', 'model-section'
        ):
            self.assertIn(f'data-section="{section}"', html)
            self.assertIn(f'data-workspace-view="{section}"', html)
        self.assertIn('id="manual-text-form"', html)
        self.assertIn('manual-text-submit', script)
        self.assertIn('id="model-section-name"', html)
        self.assertIn('message-details-toggle', script)


if __name__ == '__main__':
    unittest.main()
