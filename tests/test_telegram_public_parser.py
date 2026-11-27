import asyncio
import unittest
from datetime import datetime, timezone
from pathlib import Path

import telegram_public_parser as parser


class FakeStore:
    def __init__(self):
        self.created_events = []
        self.cursor_updates = []
        self.comment_cursors = {}

    def create_review_items(self, owner_id, events):
        self.created_events.extend(
            (owner_id, event) for event in events
        )
        return len(events), events

    def update_telegram_public_source_cursor(
        self, source_id, owner_id, message_id
    ):
        self.cursor_updates.append((source_id, owner_id, message_id))
        return True

    def get_telegram_public_comment_cursor(self, source_id, owner_id, post_id):
        return self.comment_cursors.get((source_id, post_id), {
            'last_comment_id': 0,
            'last_reply_count': 0
        })

    def update_telegram_public_comment_cursor(
        self,
        source_id,
        owner_id,
        post_id,
        last_comment_id,
        last_reply_count
    ):
        self.comment_cursors[(source_id, post_id)] = {
            'last_comment_id': last_comment_id,
            'last_reply_count': last_reply_count
        }
        return True


class FakeMessage:
    def __init__(self, message_id, text, date=None, replies=None, sender_id=None):
        self.id = message_id
        self.message = text
        self.date = date
        self.replies = replies
        self.sender_id = sender_id


class FakeReplies:
    def __init__(self, count, max_id=None):
        self.replies = count
        self.max_id = max_id


class FakeEntity:
    username = 'publicchannel'
    broadcast = True


class FakeClient:
    def __init__(self, messages, latest_messages=None, comments=None):
        self.messages = messages
        self.latest_messages = latest_messages or messages
        self.comments = comments or {}
        self.entity_requests = []
        self.history_requests = []
        self.incremental_requests = []
        self.comment_requests = []

    async def get_entity(self, username):
        self.entity_requests.append(username)
        return FakeEntity()

    async def get_messages(self, entity, limit):
        self.history_requests.append(limit)
        if limit == parser.COMMENT_POST_LOOKBACK:
            return self.latest_messages
        return self.messages

    async def iter_messages(self, entity, **parameters):
        if 'reply_to' in parameters:
            self.comment_requests.append(parameters)
            yielded = 0
            for message in self.comments.get(parameters['reply_to'], []):
                if message.id > parameters['min_id']:
                    yield message
                    yielded += 1
                    if yielded >= parameters['limit']:
                        break
            return
        self.incremental_requests.append(parameters)
        for message in self.messages:
            yield message


SOURCE = {
    'id': 12,
    'owner_id': 7,
    'username': 'publicchannel',
    'last_message_id': None
}


class TelegramPublicParserTests(unittest.TestCase):
    def test_load_configuration_validates_api_credentials_without_logging_them(self):
        config = parser.load_configuration({
            'TOXISCOPE_TELEGRAM_API_ID': '123456',
            'TOXISCOPE_TELEGRAM_API_HASH': 'a' * 32,
            'TOXISCOPE_TELEGRAM_SESSION_PATH': 'data/test.session'
        })

        self.assertEqual(config['api_id'], 123456)
        self.assertEqual(config['api_hash'], 'a' * 32)
        self.assertEqual(config['session_path'], Path('data/test.session'))

        with self.assertRaisesRegex(ValueError, 'API_ID'):
            parser.load_configuration({
                'TOXISCOPE_TELEGRAM_API_ID': '0',
                'TOXISCOPE_TELEGRAM_API_HASH': 'a' * 32
            })
        with self.assertRaisesRegex(ValueError, 'API_HASH'):
            parser.load_configuration({
                'TOXISCOPE_TELEGRAM_API_ID': '123456',
                'TOXISCOPE_TELEGRAM_API_HASH': 'not-a-hash'
            })

    def test_first_poll_imports_only_the_latest_bounded_text_messages(self):
        messages = [
            FakeMessage(4, 'x' * (parser.MAX_MESSAGE_LENGTH + 1)),
            FakeMessage(3, '   '),
            FakeMessage(2, 'Второе сообщение', datetime.now(timezone.utc)),
            FakeMessage(1, 'Первое сообщение')
        ]
        client = FakeClient(messages)
        store = FakeStore()

        result = asyncio.run(parser.collect_source(client, SOURCE, store))

        self.assertEqual(result, {'created': 2, 'cursor': 4})
        self.assertEqual(parser.INITIAL_HISTORY_LIMIT, 100)
        self.assertEqual(client.history_requests, [parser.INITIAL_HISTORY_LIMIT])
        self.assertEqual(
            [event['event_id'] for _, event in store.created_events],
            ['1', '2']
        )
        self.assertEqual(
            store.created_events[0][1]['source'],
            'telegram-public:@publicchannel'
        )
        self.assertIn('https://t.me/publicchannel/2', store.created_events[1][1]['context'])
        self.assertEqual(store.cursor_updates, [(12, 7, 4)])

    def test_incremental_poll_uses_saved_cursor_and_bounded_batch(self):
        source = {**SOURCE, 'last_message_id': 10}
        message = FakeMessage(11, 'Новое сообщение')
        client = FakeClient([message])
        store = FakeStore()

        result = asyncio.run(parser.collect_source(client, source, store))

        self.assertEqual(result, {'created': 1, 'cursor': 11})
        self.assertEqual(
            client.history_requests,
            [parser.COMMENT_POST_LOOKBACK]
        )
        self.assertEqual(parser.COMMENT_POST_LOOKBACK, 100)
        self.assertEqual(client.incremental_requests, [{
            'min_id': 10,
            'reverse': True,
            'limit': parser.MESSAGE_BATCH_LIMIT
        }])

    def test_collect_source_adds_comment_messages_as_separate_review_events(self):
        post = FakeMessage(
            11,
            'Публикация канала',
            replies=FakeReplies(1, max_id=25)
        )
        comment = FakeMessage(
            25,
            'Комментарий читателя',
            datetime.now(timezone.utc),
            sender_id=9001
        )
        client = FakeClient([post], comments={11: [comment]})
        store = FakeStore()

        result = asyncio.run(parser.collect_source(client, SOURCE, store))

        self.assertEqual(result, {'created': 2, 'cursor': 11})
        self.assertEqual(
            [event['source'] for _, event in store.created_events],
            [
                'telegram-public:@publicchannel',
                'telegram-public:@publicchannel:comments:11'
            ]
        )
        comment_event = store.created_events[1][1]
        self.assertEqual(comment_event['text'], 'Комментарий читателя')
        self.assertIn(
            'https://t.me/publicchannel/11?comment=25',
            comment_event['context']
        )
        self.assertIn('Автор Telegram ID: 9001', comment_event['context'])
        self.assertEqual(
            client.comment_requests,
            [{
                'reply_to': 11,
                'min_id': 0,
                'reverse': True,
                'limit': parser.COMMENT_BATCH_LIMIT
            }]
        )
        self.assertEqual(
            store.comment_cursors[(SOURCE['id'], 11)],
            {'last_comment_id': 25, 'last_reply_count': 1}
        )

    def test_incremental_poll_rescans_recent_posts_for_new_comments(self):
        new_post = FakeMessage(11, 'Новая публикация')
        recent_post = FakeMessage(
            10,
            'Пост из предыдущего цикла',
            replies=FakeReplies(1, max_id=26)
        )
        comment = FakeMessage(26, 'Новый комментарий', sender_id=9002)
        client = FakeClient(
            [new_post],
            latest_messages=[new_post, recent_post],
            comments={10: [comment]}
        )
        store = FakeStore()

        result = asyncio.run(parser.collect_source(
            client,
            {**SOURCE, 'last_message_id': 10},
            store
        ))

        self.assertEqual(result, {'created': 2, 'cursor': 11})
        self.assertEqual(
            client.comment_requests,
            [{
                'reply_to': 10,
                'min_id': 0,
                'reverse': True,
                'limit': parser.COMMENT_BATCH_LIMIT
            }]
        )
        self.assertEqual(
            store.created_events[1][1]['source'],
            'telegram-public:@publicchannel:comments:10'
        )
        already_scanned = FakeClient(
            [],
            latest_messages=[new_post, recent_post],
            comments={10: [comment]}
        )
        duplicate_result = asyncio.run(parser.collect_source(
            already_scanned,
            {**SOURCE, 'last_message_id': 11},
            store
        ))
        self.assertEqual(duplicate_result, {'created': 0, 'cursor': 11})
        self.assertEqual(already_scanned.comment_requests, [])

    def test_large_comment_threads_are_imported_in_bounded_incremental_batches(self):
        post = FakeMessage(
            100,
            'Публикация с длинной веткой',
            replies=FakeReplies(
                parser.COMMENT_BATCH_LIMIT + 1,
                max_id=parser.COMMENT_BATCH_LIMIT + 101
            )
        )
        comments = [
            FakeMessage(101 + index, f'Комментарий {index}')
            for index in range(parser.COMMENT_BATCH_LIMIT + 1)
        ]
        store = FakeStore()
        first_client = FakeClient([post], comments={100: comments})

        first_result = asyncio.run(parser.collect_source(
            first_client, SOURCE, store
        ))
        self.assertEqual(
            first_result['created'],
            parser.COMMENT_BATCH_LIMIT + 1
        )
        self.assertEqual(
            store.comment_cursors[(SOURCE['id'], 100)],
            {
                'last_comment_id': parser.COMMENT_BATCH_LIMIT + 100,
                'last_reply_count': 0
            }
        )

        next_client = FakeClient(
            [],
            latest_messages=[post],
            comments={100: comments}
        )
        next_result = asyncio.run(parser.collect_source(
            next_client,
            {**SOURCE, 'last_message_id': 100},
            store
        ))
        self.assertEqual(next_result, {'created': 1, 'cursor': 100})
        self.assertEqual(
            store.comment_cursors[(SOURCE['id'], 100)],
            {
                'last_comment_id': parser.COMMENT_BATCH_LIMIT + 101,
                'last_reply_count': parser.COMMENT_BATCH_LIMIT + 1
            }
        )

    def test_non_public_channel_is_rejected_before_ingestion(self):
        entity = FakeEntity()
        entity.broadcast = False

        class NonPublicClient(FakeClient):
            async def get_entity(self, username):
                return entity

        store = FakeStore()
        with self.assertRaisesRegex(ValueError, 'публичным каналом'):
            asyncio.run(parser.collect_source(
                NonPublicClient([]), SOURCE, store
            ))
        self.assertEqual(store.created_events, [])
        self.assertEqual(store.cursor_updates, [])


if __name__ == '__main__':
    unittest.main()
