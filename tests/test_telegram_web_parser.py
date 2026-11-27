import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from parse import ChatParser
import telegram_web_parser as parser


def _page(posts):
    return f'''
    <div class="tgme_widget_message" data-post="publicchannel/{posts[0]}">
      <div class="tgme_widget_message_text">
        <b>Текст {posts[0]}</b><br><a href="https://example.com">ссылка</a>
        <script>alert("не запускать")</script>
      </div>
      <div class="tgme_widget_message_date">
        <time datetime="2026-11-25T10:00:00+03:00"></time>
      </div>
      <span class="tgme_widget_message_views">1.2K</span>
    </div>
    ''' + ''.join(
        f'<div class="tgme_widget_message" data-post="publicchannel/{post}">'
        f'<div class="tgme_widget_message_text">Пост {post}</div>'
        f'<time datetime="2026-11-24T10:00:00+03:00"></time>'
        f'<span class="tgme_widget_message_views">20</span></div>'
        for post in posts[1:]
    )


class TelegramWebParserTests(unittest.TestCase):
    def test_normalize_username_accepts_handle_and_rejects_urls(self):
        self.assertEqual(parser.normalize_username('@publicchannel'), 'publicchannel')
        with self.assertRaises(ValueError):
            parser.normalize_username('https://t.me/publicchannel')

    def test_collect_posts_paginates_deduplicates_and_preserves_metadata(self):
        requests = []

        def fetch_page(username, before):
            requests.append((username, before))
            if before is None:
                return _page([102, 101])
            return _page([101, 100])

        posts = parser.collect_posts(
            'publicchannel',
            limit=3,
            fetch_page=fetch_page
        )

        self.assertEqual(requests, [
            ('publicchannel', None),
            ('publicchannel', 101)
        ])
        self.assertEqual([post['id'] for post in posts], [100, 101, 102])
        self.assertEqual(posts[-1]['date'], '2026-11-25T10:00:00+03:00')
        self.assertEqual(posts[-1]['views'], '1.2K')
        self.assertIn('<b>Текст 102</b>', posts[-1]['content_html'])
        self.assertNotIn('<script', posts[-1]['content_html'])

    def test_fetch_page_uses_public_web_preview_and_older_post_cursor(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'<html></html>'

        with patch(
            'telegram_web_parser.urllib.request.urlopen',
            return_value=FakeResponse()
        ) as urlopen:
            self.assertEqual(
                parser._fetch_page('publicchannel', before=42),
                b'<html></html>'
            )

        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            'https://t.me/s/publicchannel?before=42'
        )
        self.assertIn(
            'user-agent',
            {name.lower() for name in request.headers}
        )

    def test_rendered_html_is_accepted_by_project_parser_with_ids_and_dates(self):
        posts = parser.parse_posts(_page([42]), 'publicchannel')
        document = parser.render_html('publicchannel', posts)

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'messages.html'
            path.write_text(document, encoding='utf-8')
            messages = ChatParser().parse_telegram_export(path)

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]['metadata']['id'], 'message42')
        self.assertEqual(messages[0]['timestamp'], '2026-11-25T10:00:00+03:00')
        self.assertIn('Текст 42', messages[0]['text'])
        self.assertIn('Просмотры: 1.2K', document)
        self.assertIn('data-post-id="42"', document)

    def test_collect_posts_enforces_bounded_positive_limit(self):
        self.assertEqual(parser.MAX_POSTS, 500)
        with self.assertRaises(ValueError):
            parser.collect_posts('publicchannel', limit=0, fetch_page=lambda *_: '')
        with self.assertRaises(ValueError):
            parser.collect_posts(
                'publicchannel',
                limit=parser.MAX_POSTS + 1,
                fetch_page=lambda *_: ''
            )


if __name__ == '__main__':
    unittest.main()
