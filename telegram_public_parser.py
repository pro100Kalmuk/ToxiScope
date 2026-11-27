import argparse
import asyncio
import logging
import os
from pathlib import Path

import auth as auth_store


APP_DIR = Path(__file__).resolve().parent
DEFAULT_SESSION_PATH = APP_DIR / 'data' / 'telegram_public_parser.session'
INITIAL_HISTORY_LIMIT = 100
MESSAGE_BATCH_LIMIT = 50
COMMENT_POST_LOOKBACK = 100
COMMENT_BATCH_LIMIT = 500
POLL_INTERVAL_SECONDS = 60
SOURCE_DELAY_SECONDS = 1
MAX_MESSAGE_LENGTH = 5000


def load_configuration(environment=None):
    if environment is None:
        environment = os.environ
    raw_api_id = environment.get('TOXISCOPE_TELEGRAM_API_ID', '').strip()
    api_hash = environment.get('TOXISCOPE_TELEGRAM_API_HASH', '').strip()
    if (
        not raw_api_id.isdecimal()
        or len(raw_api_id) > 10
        or int(raw_api_id) <= 0
    ):
        raise ValueError('TOXISCOPE_TELEGRAM_API_ID должен быть положительным числом.')
    if len(api_hash) != 32 or any(
        character not in '0123456789abcdefABCDEF'
        for character in api_hash
    ):
        raise ValueError(
            'TOXISCOPE_TELEGRAM_API_HASH должен содержать 32 hex-символа.'
        )
    session_path = Path(environment.get(
        'TOXISCOPE_TELEGRAM_SESSION_PATH',
        str(DEFAULT_SESSION_PATH)
    )).expanduser()
    return {
        'api_id': int(raw_api_id),
        'api_hash': api_hash,
        'session_path': session_path
    }


def _message_text(message):
    text = getattr(message, 'message', None)
    if not isinstance(text, str):
        text = getattr(message, 'text', None)
    return text.strip() if isinstance(text, str) else ''


def _review_event(message, source, parent_post_id=None):
    message_id = getattr(message, 'id', None)
    if not isinstance(message_id, int) or isinstance(message_id, bool):
        return None
    text = _message_text(message)
    if not text or len(text) > MAX_MESSAGE_LENGTH:
        return None

    published = getattr(message, 'date', None)
    context = [f'Публичный Telegram-канал: @{source["username"]}']
    if published is not None and hasattr(published, 'isoformat'):
        context.append(f'Опубликовано: {published.isoformat()}')
    event_source = f'telegram-public:@{source["username"]}'
    if parent_post_id is None:
        context.append(
            f'https://t.me/{source["username"]}/{message_id}'
        )
    else:
        event_source += f':comments:{parent_post_id}'
        context.append(
            f'Комментарий к публикации: '
            f'https://t.me/{source["username"]}/{parent_post_id}'
            f'?comment={message_id}'
        )
        sender_id = getattr(message, 'sender_id', None)
        if isinstance(sender_id, int) and not isinstance(sender_id, bool):
            context.append(f'Автор Telegram ID: {sender_id}')
    return {
        'source': event_source,
        'event_id': str(message_id),
        'text': text,
        'context': '; '.join(context)
    }


async def _comment_events(client, entity, post, source, cursor):
    replies = getattr(post, 'replies', None)
    if replies is None:
        return [], cursor['last_comment_id'], cursor['last_reply_count']
    reply_count = getattr(replies, 'replies', 0)
    latest_comment_id = getattr(replies, 'max_id', None)
    if (
        reply_count == cursor['last_reply_count']
        and (
            not isinstance(latest_comment_id, int)
            or latest_comment_id <= cursor['last_comment_id']
        )
    ):
        return [], cursor['last_comment_id'], cursor['last_reply_count']
    from telethon.errors import RPCError

    try:
        events = []
        comment_ids = []
        async for comment in client.iter_messages(
            entity,
            reply_to=post.id,
            min_id=cursor['last_comment_id'],
            reverse=True,
            limit=COMMENT_BATCH_LIMIT
        ):
            comment_id = getattr(comment, 'id', None)
            if isinstance(comment_id, int) and not isinstance(comment_id, bool):
                comment_ids.append(comment_id)
            event = _review_event(
                comment,
                source,
                parent_post_id=post.id
            )
            if event is not None:
                events.append(event)
        caught_up = len(comment_ids) < COMMENT_BATCH_LIMIT
        next_cursor = max(
            [cursor['last_comment_id'], *comment_ids]
        )
        next_reply_count = (
            reply_count if caught_up else cursor['last_reply_count']
        )
        return events, next_cursor, next_reply_count
    except RPCError:
        logging.exception(
            'Could not fetch comments for @%s/%s',
            source['username'],
            post.id
        )
        return [], cursor['last_comment_id'], cursor['last_reply_count']


async def _channel_messages(client, entity, source):
    cursor = source['last_message_id']
    if cursor is None:
        messages = await client.get_messages(
            entity, limit=INITIAL_HISTORY_LIMIT
        )
        return list(reversed(messages or []))
    return [
        message async for message in client.iter_messages(
            entity,
            min_id=cursor,
            reverse=True,
            limit=MESSAGE_BATCH_LIMIT
        )
    ]


async def collect_source(client, source, store=auth_store):
    entity = await client.get_entity(source['username'])
    username = getattr(entity, 'username', None)
    if (
        not isinstance(username, str)
        or username.casefold() != source['username'].casefold()
        or not getattr(entity, 'broadcast', False)
    ):
        raise ValueError(
            f'@{source["username"]} не является доступным публичным каналом.'
        )

    messages = await _channel_messages(client, entity, source)
    if not messages:
        messages = []

    message_ids = [
        message.id for message in messages
        if isinstance(getattr(message, 'id', None), int)
        and not isinstance(message.id, bool)
    ]
    if not message_ids:
        newest_message_id = source['last_message_id']
    else:
        newest_message_id = max(message_ids)

    events = [
        event
        for message in messages
        if (event := _review_event(message, source)) is not None
    ]
    comment_posts = messages
    if source['last_message_id'] is not None:
        latest_posts = await client.get_messages(
            entity, limit=COMMENT_POST_LOOKBACK
        )
        comment_posts = list(messages) + list(latest_posts or [])
    seen_post_ids = set()
    comment_cursor_updates = []
    for post in comment_posts:
        post_id = getattr(post, 'id', None)
        if (
            not isinstance(post_id, int)
            or isinstance(post_id, bool)
            or post_id in seen_post_ids
        ):
            continue
        seen_post_ids.add(post_id)
        comment_cursor = store.get_telegram_public_comment_cursor(
            source['id'], source['owner_id'], post_id
        )
        comment_events, last_comment_id, last_reply_count = (
            await _comment_events(
                client, entity, post, source, comment_cursor
            )
        )
        events.extend(comment_events)
        if (
            last_comment_id != comment_cursor['last_comment_id']
            or last_reply_count != comment_cursor['last_reply_count']
        ):
            comment_cursor_updates.append((
                post_id,
                last_comment_id,
                last_reply_count
            ))

    created = 0
    if events:
        created, _ = store.create_review_items(source['owner_id'], events)
    for post_id, last_comment_id, last_reply_count in comment_cursor_updates:
        store.update_telegram_public_comment_cursor(
            source['id'],
            source['owner_id'],
            post_id,
            last_comment_id,
            last_reply_count
        )
    if newest_message_id is not None:
        store.update_telegram_public_source_cursor(
            source['id'], source['owner_id'], newest_message_id
        )
    return {'created': created, 'cursor': newest_message_id}


async def run_polling(client, store=auth_store):
    from telethon.errors import RPCError

    while True:
        for source in store.list_telegram_public_sources():
            try:
                result = await collect_source(client, source, store)
                logging.info(
                    'Public Telegram source polled '
                    '(username=%s, created=%d, cursor=%s)',
                    source['username'],
                    result['created'],
                    result['cursor']
                )
            except (RPCError, OSError, asyncio.TimeoutError, ValueError):
                logging.exception(
                    'Could not poll public Telegram channel @%s',
                    source['username']
                )
            await asyncio.sleep(SOURCE_DELAY_SECONDS)
        await asyncio.sleep(POLL_INTERVAL_SECONDS)


async def _run_cli(arguments):
    try:
        from telethon import TelegramClient
        from telethon.errors import RPCError
    except ImportError as error:
        raise RuntimeError(
            'Установите зависимости проекта, включая Telethon.'
        ) from error

    configuration = load_configuration()
    configuration['session_path'].parent.mkdir(
        parents=True, exist_ok=True
    )
    client = TelegramClient(
        str(configuration['session_path']),
        configuration['api_id'],
        configuration['api_hash']
    )
    try:
        if arguments.login:
            await client.start()
            logging.info(
                'Telegram public-channel parser session authorized.'
            )
            return

        await client.connect()
        if not await client.is_user_authorized():
            raise RuntimeError(
                'Сначала выполните telegram_public_parser.py --login.'
            )
        if arguments.check:
            logging.info('Telegram MTProto session is authorized.')
            return
        await run_polling(client)
    except (RPCError, OSError, asyncio.TimeoutError) as error:
        raise RuntimeError(
            'Не удалось подключиться к Telegram через MTProto. '
            'Проверьте сеть и API ID/API hash.'
        ) from error
    finally:
        if client.is_connected():
            await client.disconnect()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Сбор новых публикаций из явно добавленных публичных каналов.'
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--login', action='store_true')
    mode.add_argument('--check', action='store_true')
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s'
    )
    try:
        asyncio.run(_run_cli(arguments))
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
