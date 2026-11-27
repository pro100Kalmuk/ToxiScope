import unittest
from unittest.mock import patch

import telegram_bot


class TelegramBotTests(unittest.TestCase):
    def test_load_configuration_requires_credentials_owner_and_allowlist(self):
        with self.assertRaisesRegex(ValueError, 'TELEGRAM_BOT_TOKEN'):
            telegram_bot.load_configuration({})

        with patch.object(
            telegram_bot.auth_store,
            'get_user_by_username',
            return_value=None
        ):
            with self.assertRaisesRegex(ValueError, 'не найден'):
                telegram_bot.load_configuration({
                    'TELEGRAM_BOT_TOKEN': '1:test-token',
                    'TOXISCOPE_TELEGRAM_OWNER_USERNAME': 'test-owner',
                    'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-100123,-100456'
                })

    def test_load_configuration_rejects_bad_token_and_channel_ids(self):
        base = {
            'TELEGRAM_BOT_TOKEN': 'invalid',
            'TOXISCOPE_TELEGRAM_OWNER_USERNAME': 'test-owner',
            'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS': '-1001234567890'
        }
        with self.assertRaisesRegex(ValueError, 'формат'):
            telegram_bot.load_configuration(base)

        base['TELEGRAM_BOT_TOKEN'] = '1:test-token'
        base['TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS'] = '@somechannel'
        with self.assertRaisesRegex(ValueError, 'ID каналов'):
            telegram_bot.load_configuration(base)

    def test_load_configuration_resolves_local_queue_owner(self):
        owner = {'id': 42, 'username': 'test-owner', 'role': 'user'}
        with patch.object(
            telegram_bot.auth_store,
            'get_user_by_username',
            return_value=owner
        ) as get_user:
            configuration = telegram_bot.load_configuration({
                'TELEGRAM_BOT_TOKEN': '1:test-token',
                'TOXISCOPE_TELEGRAM_OWNER_USERNAME': 'test-owner',
                'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS':
                    '-1001234567890,-1002345678901'
            })

        self.assertEqual(configuration['owner'], owner)
        self.assertEqual(configuration['channel_ids'], {
            -1001234567890,
            -1002345678901
        })
        get_user.assert_called_once_with('test-owner')

    def test_update_parser_accepts_only_allowlisted_channel_text_and_caption(self):
        update = {
            'update_id': 7,
            'channel_post': {
                'message_id': 19,
                'date': 1794330000,
                'chat': {
                    'id': -1001234567890,
                    'type': 'channel',
                    'title': 'Учебный канал'
                },
                'text': 'Проверочная публикация'
            }
        }

        event = telegram_bot._review_event(update, {-1001234567890})
        caption_event = telegram_bot._review_event({
            'channel_post': {
                'message_id': 20,
                'chat': {'id': -1001234567890, 'type': 'channel'},
                'caption': 'Подпись к публикации'
            }
        }, {-1001234567890})
        ignored = telegram_bot._review_event(update, {-1009999999999})

        self.assertEqual(event['source'], 'telegram:-1001234567890')
        self.assertEqual(event['event_id'], '19')
        self.assertEqual(event['text'], 'Проверочная публикация')
        self.assertIn('Учебный канал', event['context'])
        self.assertIn('Опубликовано:', event['context'])
        self.assertEqual(caption_event['text'], 'Подпись к публикации')
        self.assertIsNone(ignored)

    def test_update_parser_ignores_non_channel_empty_and_oversized_messages(self):
        channel = {
            'message_id': 1,
            'chat': {'id': -1001234567890, 'type': 'channel'}
        }

        self.assertIsNone(telegram_bot._review_event(
            {'message': {'text': 'private'}}, {-1001234567890}
        ))
        self.assertIsNone(telegram_bot._review_event(
            {'channel_post': channel}, {-1001234567890}
        ))
        self.assertIsNone(telegram_bot._review_event({
            'channel_post': {
                **channel,
                'text': 'x' * (telegram_bot.MAX_MESSAGE_LENGTH + 1)
            }
        }, {-1001234567890}))

    def test_process_update_saves_only_allowlisted_events_to_manual_queue(self):
        configuration = {
            'owner': {'id': 42},
            'channel_ids': {-1001234567890}
        }
        update = {
            'update_id': 8,
            'channel_post': {
                'message_id': 21,
                'chat': {'id': -1001234567890, 'type': 'channel'},
                'text': 'Review manually'
            }
        }
        with patch.object(
            telegram_bot.auth_store,
            'create_review_items',
            return_value=(1, [])
        ) as create_items:
            processed = telegram_bot.process_update(update, configuration)
            ignored = telegram_bot.process_update(
                update,
                {**configuration, 'channel_ids': {-1009999999999}}
            )

        self.assertTrue(processed)
        self.assertFalse(ignored)
        create_items.assert_called_once_with(42, [{
            'source': 'telegram:-1001234567890',
            'event_id': '21',
            'text': 'Review manually',
            'context': 'Telegram channel ID: -1001234567890'
        }])

    def test_api_errors_never_include_bot_token(self):
        token = '1:test-token'
        with patch.object(
            telegram_bot,
            'urlopen',
            side_effect=OSError('network unavailable')
        ):
            with self.assertRaises(telegram_bot.TelegramAPIError) as raised:
                telegram_bot.call_api(token, 'getMe')

        self.assertNotIn(token, str(raised.exception))

    def test_poll_processes_updates_and_advances_offset(self):
        configuration = {
            'owner': {'id': 42},
            'channel_ids': {-1001234567890}
        }
        updates = [{
            'update_id': 50,
            'channel_post': {
                'message_id': 7,
                'chat': {'id': -1001234567890, 'type': 'channel'},
                'text': 'A test publication'
            }
        }]
        api_calls = []
        stop_checks = iter([False, False, True])

        def fake_api(_token, method, parameters=None):
            api_calls.append((method, parameters))
            if method == 'getUpdates':
                return updates if len(api_calls) == 1 else []
            raise AssertionError(f'Unexpected API method: {method}')

        with (
            patch.object(telegram_bot, 'check_bot', return_value='test_bot'),
            patch.object(telegram_bot, 'call_api', side_effect=fake_api),
            patch.object(
                telegram_bot,
                'process_update',
                return_value=True
            ) as process_update
        ):
            telegram_bot.poll(
                'unused-test-token',
                configuration,
                stop_requested=lambda: next(stop_checks)
            )

        self.assertEqual(api_calls, [
            ('getUpdates', {
                'timeout': telegram_bot.POLL_TIMEOUT_SECONDS,
                'allowed_updates': ['channel_post']
            }),
            ('getUpdates', {
                'timeout': telegram_bot.POLL_TIMEOUT_SECONDS,
                'allowed_updates': ['channel_post'],
                'offset': 51
            })
        ])
        process_update.assert_called_once_with(updates[0], configuration)


if __name__ == '__main__':
    unittest.main()
