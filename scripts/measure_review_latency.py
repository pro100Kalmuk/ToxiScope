import argparse
from datetime import datetime
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient


def measure(count):
    with tempfile.TemporaryDirectory() as temporary_directory:
        database_path = Path(temporary_directory) / 'benchmark.sqlite3'
        previous_database_path = os.environ.get('TOXISCOPE_AUTH_DB_PATH')
        os.environ['TOXISCOPE_AUTH_DB_PATH'] = str(database_path)
        try:
            import auth as auth_store
            import web_api

            with patch.object(auth_store, 'AUTH_DB_PATH', database_path):
                auth_store.initialize_auth_db()
                with TestClient(web_api.app) as client:
                    registration = client.post(
                        '/api/auth/register',
                        json={
                            'username': 'latency-benchmark',
                            'password': 'benchmark-password-2026'
                        }
                    )
                    registration.raise_for_status()

                    latencies_ms = []
                    source = f'local-benchmark-{uuid.uuid4().hex}'
                    for index in range(count):
                        started = time.perf_counter()
                        response = client.post(
                            '/api/review/events',
                            json={
                                'events': [{
                                    'source': source,
                                    'event_id': str(index),
                                    'text': f'Synthetic test event {index}.',
                                    'context': 'Generated locally for latency testing.'
                                }]
                            }
                        )
                        response.raise_for_status()
                        item_id = response.json()['items'][0]['id']
                        queue_response = client.get(
                            '/api/review/items',
                            params={'status': 'pending', 'page_size': count}
                        )
                        queue_response.raise_for_status()
                        visible_ids = {
                            item['id'] for item in queue_response.json()['items']
                        }
                        if item_id not in visible_ids:
                            raise RuntimeError(
                                f'Событие {item_id} отсутствует в очереди оператора.'
                            )
                        latencies_ms.append(
                            (time.perf_counter() - started) * 1000
                        )
        finally:
            if previous_database_path is None:
                os.environ.pop('TOXISCOPE_AUTH_DB_PATH', None)
            else:
                os.environ['TOXISCOPE_AUTH_DB_PATH'] = previous_database_path

    ordered = sorted(latencies_ms)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    p95_ms = ordered[p95_index]
    return {
        'measured_at': datetime.now().astimezone().isoformat(),
        'method': 'in-process FastAPI TestClient; POST event then confirm in GET queue',
        'environment': {
            'platform': platform.platform(),
            'python': platform.python_version()
        },
        'sample_count': count,
        'latency_ms': {
            'p50': round(statistics.median(ordered), 3),
            'p95_nearest_rank': round(p95_ms, 3),
            'max': round(max(ordered), 3)
        },
        'target_p95_ms': 60000,
        'target_met_in_this_test': p95_ms <= 60000,
        'limitations': [
            'Measures local in-process API latency, not Telegram delivery or browser rendering.',
            'Does not measure classification latency or model quality.'
        ]
    }


def main():
    parser = argparse.ArgumentParser(
        description='Measure local synthetic event-to-queue latency.'
    )
    parser.add_argument(
        '--count',
        type=int,
        default=30,
        choices=range(1, 101),
        metavar='1..100',
        help='Number of synthetic events to submit (default: 30).'
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='Optional path for a JSON report; stdout is used by default.'
    )
    args = parser.parse_args()
    report = json.dumps(measure(args.count), ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + '\n', encoding='utf-8')
    else:
        print(report)


if __name__ == '__main__':
    main()
