import argparse
import html
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag


MAX_POSTS = 500
REQUEST_TIMEOUT_SECONDS = 20
TELEGRAM_USERNAME_PATTERN = re.compile(r'[A-Za-z][A-Za-z0-9_]{4,31}\Z')
SAFE_INLINE_TAGS = {
    'a', 'b', 'blockquote', 'br', 'code', 'del', 'em', 'i',
    'ins', 'pre', 's', 'span', 'strong', 'u'
}


def normalize_username(value):
    username = value.strip()
    if username.startswith('@'):
        username = username[1:]
    if not TELEGRAM_USERNAME_PATTERN.fullmatch(username):
        raise ValueError(
            'Укажите username публичного Telegram-канала (5–32 символа, '
            'латинские буквы, цифры и подчёркивание).'
        )
    return username


def _safe_content(node):
    if isinstance(node, NavigableString):
        return html.escape(str(node), quote=False)
    if not isinstance(node, Tag):
        return ''

    content = ''.join(_safe_content(child) for child in node.children)
    name = node.name.lower()
    if name not in SAFE_INLINE_TAGS:
        return content
    if name == 'br':
        return '<br>'
    if name == 'a':
        href = node.get('href', '')
        parsed = urllib.parse.urlsplit(href)
        if parsed.scheme.lower() in {'http', 'https'} and parsed.netloc:
            return (
                f'<a href="{html.escape(href, quote=True)}" '
                'target="_blank" rel="noopener noreferrer">'
                f'{content}</a>'
            )
        return content
    if name == 'span' and 'tg-spoiler' in node.get('class', []):
        return f'<span class="tg-spoiler">{content}</span>'
    return f'<{name}>{content}</{name}>'


def parse_posts(page_html, username):
    soup = BeautifulSoup(page_html, 'html.parser')
    posts = []
    for card in soup.select('.tgme_widget_message[data-post]'):
        reference = card.get('data-post', '')
        channel, separator, post_id = reference.rpartition('/')
        if (
            not separator
            or channel.casefold() != username.casefold()
            or not post_id.isdecimal()
        ):
            continue

        message = card.select_one('.tgme_widget_message_text')
        if message is None or not message.get_text(strip=True):
            continue
        time_element = card.select_one(
            '.tgme_widget_message_date time[datetime]'
        ) or card.select_one('time[datetime]')
        views_element = card.select_one('.tgme_widget_message_views')
        posts.append({
            'id': int(post_id),
            'date': time_element.get('datetime', '').strip()
            if time_element else '',
            'views': views_element.get_text(' ', strip=True)
            if views_element else '',
            'content_html': _safe_content(message)
        })
    return posts


def _fetch_page(username, before=None):
    url = f'https://t.me/s/{urllib.parse.quote(username)}'
    if before is not None:
        url += '?' + urllib.parse.urlencode({'before': before})
    request = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'ToxiScope public channel HTML collector/1.0'
        }
    )
    with urllib.request.urlopen(
        request, timeout=REQUEST_TIMEOUT_SECONDS
    ) as response:
        return response.read()


def collect_posts(username, limit=500, fetch_page=None):
    username = normalize_username(username)
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError('Лимит постов должен быть целым числом.')
    if limit < 1 or limit > MAX_POSTS:
        raise ValueError(f'Лимит постов должен быть от 1 до {MAX_POSTS}.')
    if fetch_page is None:
        fetch_page = _fetch_page

    posts_by_id = {}
    before = None
    while len(posts_by_id) < limit:
        page_posts = parse_posts(fetch_page(username, before), username)
        if not page_posts:
            break
        new_posts = [
            post for post in page_posts if post['id'] not in posts_by_id
        ]
        if not new_posts:
            break
        for post in new_posts:
            posts_by_id[post['id']] = post
            if len(posts_by_id) == limit:
                break

        oldest_id = min(post['id'] for post in page_posts)
        if before is not None and oldest_id >= before:
            break
        before = oldest_id

    return [posts_by_id[key] for key in sorted(posts_by_id)]


def render_html(username, posts):
    title = html.escape(f'Публичный Telegram-канал @{username}')
    rows = []
    for post in posts:
        post_id = post['id']
        published = html.escape(post['date'], quote=True)
        views = html.escape(post['views'])
        post_url = f'https://t.me/{username}/{post_id}'
        rows.append(
            f'<div class="message default clearfix" id="message{post_id}" '
            f'data-post-id="{post_id}" data-views="{views}">\n'
            f'  <div class="from_name">@{html.escape(username)}</div>\n'
            f'  <div class="text">{post["content_html"]}</div>\n'
            f'  <div class="views details">Просмотры: {views}</div>\n'
            f'  <div class="pull_right date details" title="{published}">'
            f'{published}</div>\n'
            f'  <a class="post-link" href="{post_url}">Открыть публикацию</a>\n'
            '</div>'
        )
    return (
        '<!doctype html>\n<html lang="ru">\n<head>\n'
        '<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<title>{title}</title>\n</head>\n<body>\n'
        '<div class="page_wrap">\n'
        '<div class="page_header"><div class="content">'
        f'<div class="text bold">{title}</div></div></div>\n'
        '<div class="page_body chat_page"><div class="history">\n'
        + '\n'.join(rows)
        + '\n</div></div></div>\n</body>\n</html>\n'
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            'Сохранить текстовые публикации публичного Telegram-канала '
            'из веб-страницы t.me/s/ в HTML.'
        )
    )
    parser.add_argument('username', help='username канала, например @durov')
    parser.add_argument(
        '--limit',
        type=int,
        default=500,
        help=f'Максимум постов (по умолчанию 100, не более {MAX_POSTS})'
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='Путь итогового HTML-файла (по умолчанию telegram_<канал>.html)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Разрешить перезапись существующего файла'
    )
    arguments = parser.parse_args(argv)
    try:
        username = normalize_username(arguments.username)
        output = arguments.output or Path(f'telegram_{username}.html')
        if output.exists() and not arguments.force:
            raise ValueError(
                f'Файл {output} уже существует; укажите другой --output '
                'или используйте --force для перезаписи.'
            )
        posts = collect_posts(username, arguments.limit)
        if not posts:
            raise ValueError(
                'На публичной странице не найдено текстовых публикаций.'
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            render_html(username, posts),
            encoding='utf-8'
        )
    except (OSError, urllib.error.URLError, ValueError) as error:
        parser.error(str(error))

    logging.info(
        'Сохранено публикаций: %d; HTML-файл: %s',
        len(posts),
        output
    )


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    main()
