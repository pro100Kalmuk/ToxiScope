import argparse
from datetime import datetime, timezone
import json
import logging
import os
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import auth as auth_store


API_BASE_URL = 'https://api.telegram.org/bot'
POLL_TIMEOUT_SECONDS = 25
REQUEST_TIMEOUT_SECONDS = POLL_TIMEOUT_SECONDS + 10
MAX_MESSAGE_LENGTH = 5000


class TelegramAPIError(RuntimeError):
    pass


def load_configuration(environment=None):
    if environment is None:
        environment = os.environ
    token = environment.get('TELEGRAM_BOT_TOKEN', '').strip()
    owner_username = environment.get(
        'TOXISCOPE_TELEGRAM_OWNER_USERNAME', ''
    ).strip()
    raw_channel_ids = environment.get(
        'TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS', ''
    ).strip()
    if not token or not owner_username or not raw_channel_ids:
        raise ValueError(
            'Задайте TELEGRAM_BOT_TOKEN, TOXISCOPE_TELEGRAM_OWNER_USERNAME '
            'и TOXISCOPE_TELEGRAM_ALLOWED_CHANNEL_IDS.'
        )
    if not re.fullmatch(r'[0-9]+:[A-Za-z0-9_-]+', token):
        raise ValueError('TELEGRAM_BOT_TOKEN имеет неверный формат.')

    channel_ids = set()
    try:
        for value in raw_channel_ids.split(','):
            channel_id = int(value.strip())
            if channel_id >= 0:
                raise ValueError
            channel_ids.add(channel_id)
    except ValueError as error:
        raise ValueError(
            'ID каналов должны быть отрицательными целыми числами, '
            'разделёнными запятыми.'
        ) from error
    if not channel_ids:
        raise ValueError('Список разрешённых каналов пуст.')

    owner = auth_store.get_user_by_username(owner_username)
    if owner is None:
        raise ValueError(
            'Локальный пользователь-владелец Telegram-событий не найден.'
        )
    return {
        'token': token,
        'owner': owner,
        'channel_ids': channel_ids
    }


def call_api(token, method, parameters=None):
    request = Request(
        f'{API_BASE_URL}{token}/{method}',
        data=json.dumps(parameters or {}).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            result = json.loads(response.read())
    except (
        HTTPError, URLError, TimeoutError, OSError,
        json.JSONDecodeError, UnicodeDecodeError
    ) as error:
        raise TelegramAPIError(
            'Не удалось безопасно выполнить запрос к Telegram Bot API.'
        ) from error
    if not isinstance(result, dict) or result.get('ok') is not True:
        raise TelegramAPIError(
            'Telegram Bot API отклонил запрос. Проверьте конфигурацию бота.'
        )
    return result.get('result')


def check_bot(token):
    webhook_info = call_api(token, 'getWebhookInfo')
    if not isinstance(webhook_info, dict):
        raise TelegramAPIError('Telegram вернул некорректный статус webhook.')
    if webhook_info.get('url'):
        raise TelegramAPIError(
            'У бота уже настроен webhook. Для локального polling сначала '
            'отключите его у владельца бота через Bot API deleteWebhook.'
        )
    bot = call_api(token, 'getMe')
    if not isinstance(bot, dict) or not isinstance(bot.get('username'), str):
        raise TelegramAPIError('Telegram вернул некорректный профиль бота.')
    return bot['username']


def _review_event(update, allowed_channel_ids):
    if not isinstance(update, dict):
        return None
    message = update.get('channel_post')
    if not isinstance(message, dict):
        return None
    chat = message.get('chat')
    if not isinstance(chat, dict) or chat.get('type') != 'channel':
        return None
    channel_id = chat.get('id')
    message_id = message.get('message_id')
    if (
        not isinstance(channel_id, int) or isinstance(channel_id, bool)
        or channel_id not in allowed_channel_ids
    ):
        return None
    if not isinstance(message_id, int) or isinstance(message_id, bool):
        return None
    text = message.get('text') or message.get('caption')
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    if len(text) > MAX_MESSAGE_LENGTH:
        logging.warning(
            'Skipped overlong Telegram channel post '
            '(channel_id=%s, message_id=%s)',
            channel_id,
            message_id
        )
        return None

    context = [f'Telegram channel ID: {channel_id}']
    title = chat.get('title')
    if isinstance(title, str) and title.strip():
        context.append(f'Канал: {title.strip()[:500]}')
    published = message.get('date')
    if isinstance(published, int) and not isinstance(published, bool):
        try:
            timestamp = datetime.fromtimestamp(
                published, tz=timezone.utc
            ).isoformat()
            context.append(f'Опубликовано: {timestamp}')
        except (OverflowError, OSError, ValueError):
            logging.warning(
                'Skipped invalid Telegram timestamp '
                '(channel_id=%s, message_id=%s)',
                channel_id,
                message_id
            )
    return {
        'source': f'telegram:{channel_id}',
        'event_id': str(message_id),
        'text': text,
        'context': '; '.join(context)
    }


def process_update(update, configuration):
    event = _review_event(update, configuration['channel_ids'])
    if event is None:
        return False
    created, _ = auth_store.create_review_items(
        configuration['owner']['id'],
        [event]
    )
    logging.info(
        'Telegram channel post queued for manual review '
        '(channel_id=%s, message_id=%s, created=%s)',
        event['source'].partition(':')[2],
        event['event_id'],
        created
    )
    return True


def poll(token, configuration, stop_requested=lambda: False):
    username = check_bot(token)
    logging.info(
        'Telegram polling started for @%s; allowlisted channels: %d',
        username,
        len(configuration['channel_ids'])
    )
    offset = None
    while not stop_requested():
        parameters = {
            'timeout': POLL_TIMEOUT_SECONDS,
            'allowed_updates': ['channel_post']
        }
        if offset is not None:
            parameters['offset'] = offset
        try:
            updates = call_api(token, 'getUpdates', parameters)
            if not isinstance(updates, list):
                raise TelegramAPIError(
                    'Telegram вернул некорректный список событий.'
                )
            for update in updates:
                if not isinstance(update, dict):
                    raise TelegramAPIError(
                        'Telegram вернул событие неверного формата.'
                    )
                update_id = update.get('update_id')
                if not isinstance(update_id, int) or isinstance(update_id, bool):
                    raise TelegramAPIError(
                        'Telegram вернул событие без корректного update_id.'
                    )
                process_update(update, configuration)
                offset = update_id + 1
        except TelegramAPIError as error:
            logging.error('%s', error)
            if stop_requested():
                break
            time.sleep(5)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            'Получает новые публикации разрешённых Telegram-каналов '
            'и помещает их в очередь ручной проверки ToxiScope.'
        )
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help='проверить конфигурацию и доступность Bot API без запуска polling'
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s'
    )
    try:
        configuration = load_configuration()
        if arguments.check:
            username = check_bot(configuration['token'])
            print(
                f'Bot API доступен (@{username}); '
                f'разрешённых каналов: {len(configuration["channel_ids"])}.'
            )
            return 0
        poll(
            configuration['token'],
            configuration,
            stop_requested=lambda: False
        )
    except (ValueError, TelegramAPIError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        logging.info('Telegram polling stopped.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
