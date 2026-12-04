"""Preview transport checks using generated frames and a loopback-only server."""
import http.client
import threading
import time
from urllib.parse import urlencode

import cv2
import numpy as np
import pytest

import streamer


@pytest.fixture
def broadcaster(tmp_path):
    instance = streamer.PreviewBroadcaster()
    instance.shm_path = str(tmp_path / 'preview.jpg')
    return instance


def publish(broadcaster, value=40, *, grid_shape=(1, 1)):
    return broadcaster.update_frame(np.full((96, 160, 3), value, dtype=np.uint8),
                                    grid_shape=grid_shape)


@pytest.fixture
def preview_server(broadcaster, monkeypatch):
    monkeypatch.setattr(streamer, '_broadcaster', broadcaster)
    monkeypatch.setattr(streamer.StreamingHandler, 'preview_wait_seconds', .08)
    server = streamer.ThreadedHTTPServer(('127.0.0.1', 0), streamer.StreamingHandler)
    worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
    worker.start()
    try:
        yield server.server_address
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        assert not worker.is_alive()


def request(address, path):
    connection = http.client.HTTPConnection(*address, timeout=4)
    try:
        connection.request('GET', path)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def assert_frame_headers(headers, broadcaster, frame_id, grid_shape=(1, 1)):
    assert headers['X-Preview-Session'] == broadcaster.session_id
    assert headers['X-Frame-Id'] == str(frame_id)
    assert headers['X-Grid-Rows'] == str(grid_shape[0])
    assert headers['X-Grid-Columns'] == str(grid_shape[1])
    assert headers['Cache-Control'] == 'no-store'


def test_initial_missing_frame_waits_then_reports_unknown_age(broadcaster):
    started = time.monotonic()
    jpeg, metadata = broadcaster.get_preview_frame(timeout=.08)
    assert time.monotonic() - started >= .06
    assert jpeg is None
    assert metadata == {'session_id': broadcaster.session_id, 'frame_id': 0,
                        'age_ms': None, 'rows': 1, 'columns': 1}


def test_unspecified_grid_defaults_to_one_pane(broadcaster):
    frame = np.full((96, 160, 3), 50, dtype=np.uint8)
    jpeg = broadcaster.update_frame(frame)
    received, metadata = broadcaster.get_preview_frame(timeout=0)
    assert received == jpeg
    assert (metadata['rows'], metadata['columns']) == (1, 1)


def test_failed_encoding_keeps_the_previous_jpeg_grid_and_identity(broadcaster, monkeypatch):
    jpeg = publish(broadcaster, grid_shape=(4, 4))
    _, before = broadcaster.get_preview_frame(timeout=0)
    monkeypatch.setattr(streamer.cv2, 'imencode', lambda *args: (False, None))
    assert publish(broadcaster, 180, grid_shape=(2, 3)) is None
    received, metadata = broadcaster.get_preview_frame(timeout=0)
    assert received == jpeg
    assert metadata['frame_id'] == before['frame_id']
    assert (metadata['rows'], metadata['columns']) == (4, 4)


@pytest.mark.parametrize('existing_frame', [False, True])
def test_spurious_wakeup_does_not_return_until_a_new_frame(broadcaster, monkeypatch, existing_frame):
    if existing_frame:
        publish(broadcaster)
    before = broadcaster.frame_id
    waiting, waiting_again, complete = threading.Event(), threading.Event(), threading.Event()
    original_wait = broadcaster.condition.wait
    waits, result, errors = [], [], []

    def wait(timeout=None):
        waits.append(timeout)
        (waiting if len(waits) == 1 else waiting_again).set()
        return original_wait(timeout)

    monkeypatch.setattr(broadcaster.condition, 'wait', wait)

    def consume():
        try:
            result.append(broadcaster.get_preview_frame(broadcaster.session_id, before, timeout=2))
        except BaseException as exc:
            errors.append(exc)
        finally:
            complete.set()

    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    try:
        assert waiting.wait(1)
        with broadcaster.condition:
            broadcaster.condition.notify_all()
        assert waiting_again.wait(1), 'consumer accepted a notification with no new JPEG'
        assert not complete.is_set()
        jpeg = publish(broadcaster, 90)
        assert complete.wait(1)
        assert not errors
        assert result[0][0] == jpeg
        assert result[0][1]['frame_id'] == before + 1
    finally:
        worker.join(timeout=3)
        assert not worker.is_alive()


def test_frame_age_uses_monotonic_clock_when_wall_clock_moves_backwards(broadcaster, monkeypatch):
    clocks = {'wall': 1000., 'monotonic': 100.}
    monkeypatch.setattr(streamer.time, 'time', lambda: clocks['wall'])
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: clocks['monotonic'])
    jpeg = publish(broadcaster)
    clocks.update(wall=10., monotonic=103.5)
    received, metadata = broadcaster.get_preview_frame(timeout=0)
    assert received == jpeg
    assert metadata['age_ms'] == 3500


def test_legacy_wait_does_not_replay_unchanged_jpeg(broadcaster):
    jpeg = publish(broadcaster)
    frame_id = broadcaster.frame_id
    assert broadcaster.get_jpeg_wait(frame_id - 1, timeout=0) == (jpeg, frame_id)
    assert broadcaster.get_jpeg_wait(frame_id, timeout=.02) == (None, frame_id)


def test_preview_frame_first_request_waits_without_frame(preview_server, broadcaster):
    started = time.monotonic()
    status, headers, body = request(preview_server, '/preview-frame')
    assert time.monotonic() - started >= .06
    assert status == 204 and body == b''
    assert_frame_headers(headers, broadcaster, 0)
    assert 'X-Frame-Age-Ms' not in headers


def test_preview_frame_sends_new_frame_then_204_without_replaying(preview_server, broadcaster):
    jpeg = publish(broadcaster, grid_shape=(4, 4))
    status, headers, body = request(preview_server, '/preview-frame')
    assert status == 200 and body == jpeg
    assert headers['Content-Type'].split(';')[0] == 'image/jpeg'
    assert int(headers['Content-Length']) == len(jpeg)
    assert_frame_headers(headers, broadcaster, 1, (4, 4))
    assert int(headers['X-Frame-Age-Ms']) >= 0
    query = urlencode({'session': broadcaster.session_id, 'after': 1})
    status, unchanged, body = request(preview_server, '/preview-frame?' + query)
    assert status == 204 and body == b''
    assert_frame_headers(unchanged, broadcaster, 1, (4, 4))
    assert int(unchanged['X-Frame-Age-Ms']) >= int(headers['X-Frame-Age-Ms'])
    newer = publish(broadcaster, 180, grid_shape=(2, 3))
    status, headers, body = request(preview_server, '/preview-frame?' + query)
    assert status == 200 and body == newer
    assert_frame_headers(headers, broadcaster, 2, (2, 3))


def test_new_server_session_resynchronizes_even_when_frame_ids_match(
        preview_server, broadcaster, monkeypatch, tmp_path):
    publish(broadcaster, grid_shape=(4, 4))
    old_session, old_id = broadcaster.session_id, broadcaster.frame_id
    replacement = streamer.PreviewBroadcaster()
    replacement.shm_path = str(tmp_path / 'replacement.jpg')
    jpeg = publish(replacement, 150, grid_shape=(3, 3))
    assert replacement.frame_id == old_id
    assert replacement.session_id != old_session
    monkeypatch.setattr(streamer, '_broadcaster', replacement)
    query = urlencode({'session': old_session, 'after': old_id})
    status, headers, body = request(preview_server, '/preview-frame?' + query)
    assert status == 200 and body == jpeg
    assert_frame_headers(headers, replacement, old_id, (3, 3))


def test_http_metadata_and_jpeg_remain_paired_during_concurrent_updates(
        preview_server, broadcaster, monkeypatch):
    expected = {}
    grids = {frame_id: (1 + frame_id % 4, 1 + frame_id % 5) for frame_id in range(1, 41)}
    for frame_id in range(1, 41):
        ok, encoded = cv2.imencode('.jpg', np.full((64, 96, 3), frame_id * 5, dtype=np.uint8))
        assert ok
        expected[frame_id] = encoded.tobytes()
    identifiers = iter(expected)
    monkeypatch.setattr(streamer.cv2, 'imencode',
                        lambda *args: (True, np.frombuffer(expected[next(identifiers)], dtype=np.uint8)))
    publish(broadcaster, grid_shape=grids[1])
    _, first_headers, first_body = request(preview_server, '/preview-frame')
    assert first_body == expected[int(first_headers['X-Frame-Id'])]
    assert_frame_headers(first_headers, broadcaster, 1, grids[1])
    errors = []

    def produce():
        try:
            for frame_id in range(2, 41):
                publish(broadcaster, grid_shape=grids[frame_id])
                time.sleep(.003)
        except BaseException as exc:
            errors.append(exc)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    try:
        for _ in range(25):
            status, headers, body = request(preview_server, '/preview-frame')
            assert status == 200
            frame_id = int(headers['X-Frame-Id'])
            assert headers['X-Preview-Session'] == broadcaster.session_id
            assert body == expected[frame_id]
            assert_frame_headers(headers, broadcaster, frame_id, grids[frame_id])
            assert cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) is not None
    finally:
        producer.join(timeout=3)
        assert not producer.is_alive()
    assert not errors


@pytest.mark.parametrize('query', [
    'after=', 'after=-1', 'after=abc', 'after=1.5', 'after=%2B1',
    'after=' + '9' * 21, 'after=%D9%A1', 'after=1&after=2',
    'session=' + 's' * 65, 'session=a&session=b',
])
def test_invalid_preview_queries_return_400(preview_server, query):
    status, _, _ = request(preview_server, '/preview-frame?' + query)
    assert status == 400


def test_valid_large_cursor_with_new_session_returns_current_frame(preview_server, broadcaster):
    jpeg = publish(broadcaster)
    query = urlencode({'session': 'unknown-session', 'after': '9' * 20})
    status, headers, body = request(preview_server, '/preview-frame?' + query)
    assert status == 200 and body == jpeg
    assert_frame_headers(headers, broadcaster, 1)


@pytest.mark.parametrize('path', ['/preview.jpg', '/latest.jpg', '/snapshot.jpg'])
def test_legacy_snapshots_accept_query_strings(preview_server, broadcaster, path):
    jpeg = publish(broadcaster)
    status, headers, body = request(preview_server, path + '?cache=synthetic')
    assert status == 200 and body == jpeg
    assert headers['Content-Type'].split(';')[0] == 'image/jpeg'


@pytest.mark.parametrize('path', ['/stream', '/video_feed'])
def test_legacy_streams_accept_query_strings(preview_server, broadcaster, path):
    jpeg = publish(broadcaster)
    connection = http.client.HTTPConnection(*preview_server, timeout=4)
    try:
        connection.request('GET', path + '?cache=synthetic')
        response = connection.getresponse()
        assert response.status == 200 and response.version == 10
        assert response.getheader('Content-Type').startswith('multipart/x-mixed-replace')
        assert response.readline() == b'--FRAME\r\n'
        headers = {}
        while True:
            line = response.readline()
            if line == b'\r\n':
                break
            name, value = line.decode('ascii').split(':', 1)
            headers[name] = value.strip()
        assert response.read(int(headers['Content-Length'])) == jpeg
    finally:
        connection.close()


def test_legacy_stream_closes_when_frames_stop_instead_of_repeating(
        preview_server, broadcaster, monkeypatch):
    jpeg = publish(broadcaster)
    monkeypatch.setattr(streamer.StreamingHandler, 'stream_idle_seconds', .04)
    status, headers, body = request(preview_server, '/stream')
    assert status == 200
    assert body.count(b'--FRAME\r\n') == 1
    assert body.endswith(jpeg + b'\r\n--FRAME--\r\n')


def test_preview_javascript_is_served_without_caching(preview_server):
    status, headers, body = request(preview_server, '/preview.js?version=synthetic')
    assert status == 200 and body
    assert 'javascript' in headers['Content-Type']
    assert headers['Cache-Control'] == 'no-store'
    assert int(headers['Content-Length']) == len(body)


@pytest.mark.parametrize('path', ['/?view=synthetic', '/index.html?view=synthetic'])
def test_monitor_document_accepts_query_strings(preview_server, path):
    status, headers, body = request(preview_server, path)
    assert status == 200 and b'<!DOCTYPE html>' in body
    assert headers['Content-Type'].startswith('text/html')
