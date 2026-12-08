"""Preview transport checks using generated frames and a loopback-only server."""
import http.client
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import streamer
from alert_media import AlertHistory, MediaConfig
from frame_quality import analyze_black_panes


@pytest.fixture
def broadcaster(tmp_path):
    instance = streamer.PreviewBroadcaster()
    instance.shm_path = str(tmp_path / 'preview.jpg')
    return instance


def publish(broadcaster, value=40, *, grid_shape=(1, 1)):
    return broadcaster.update_frame(np.full((96, 160, 3), value, dtype=np.uint8),
                                    grid_shape=grid_shape)


def camera_wall(black_panes=(), *, grid_shape=(2, 2), shape=(96, 160), value=60):
    """A synthetic wall whose unavailable panes retain a tiny camera label."""
    height, width = shape
    rows, columns = grid_shape
    raw = np.full((height, width, 3), value, dtype=np.uint8)
    for pane in black_panes:
        row, column = divmod(pane, columns)
        left, right = column * width // columns, (column + 1) * width // columns
        top, bottom = row * height // rows, (row + 1) * height // rows
        raw[top:bottom, left:right] = 0
        raw[top + 2, left + 2:left + 7] = 255
    return raw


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
    assert 'X-Black-Panes' not in headers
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


def test_black_raw_frame_holds_preview_despite_bright_annotations_then_recovers(broadcaster):
    good = publish(broadcaster, 60, grid_shape=(2, 3))
    _, before = broadcaster.get_preview_frame(timeout=0)
    saved_frame = broadcaster.latest_frame.copy()
    saved_wall = broadcaster.last_update_time
    saved_monotonic = broadcaster.last_update_monotonic
    path = Path(broadcaster.shm_path)
    saved_mtime = path.stat().st_mtime_ns
    raw = np.zeros((96, 160, 3), dtype=np.uint8)
    annotated = raw.copy()
    cv2.rectangle(annotated, (80, 60), (140, 85), (255, 255, 255), -1)

    current = broadcaster.update_frame(annotated, source_frame=raw, grid_shape=(4, 4))

    # Current bytes still belong to this frame for alert history; only preview
    # publication is withheld. Returning the retained JPEG would invent evidence.
    assert current and current != good
    decoded = cv2.imdecode(np.frombuffer(current, np.uint8), cv2.IMREAD_COLOR)
    assert decoded[75, 100].min() > 240
    assert decoded[75, 20].max() < 5
    assert not raw.any()
    assert broadcaster.get_jpeg() == good
    assert np.array_equal(broadcaster.latest_frame, saved_frame)
    assert broadcaster.last_update_time == saved_wall
    assert broadcaster.last_update_monotonic == saved_monotonic
    unchanged, metadata = broadcaster.get_preview_frame(before['session_id'], before['frame_id'], timeout=0)
    assert unchanged is None
    assert metadata['frame_id'] == before['frame_id']
    assert (metadata['rows'], metadata['columns']) == (2, 3)
    assert metadata['age_ms'] >= before['age_ms']
    assert path.read_bytes() == good
    assert path.stat().st_mtime_ns == saved_mtime

    recovered = publish(broadcaster, 140, grid_shape=(4, 4))
    received, metadata = broadcaster.get_preview_frame(before['session_id'], before['frame_id'], timeout=0)
    assert received == recovered and received != good
    assert metadata['frame_id'] == before['frame_id'] + 1
    assert (metadata['rows'], metadata['columns']) == (4, 4)
    assert path.read_bytes() == recovered


@pytest.mark.parametrize('value', [0, 3])
def test_initial_black_frame_encodes_for_history_without_publishing_a_preview(broadcaster, value):
    current = broadcaster.update_frame(np.full((96, 160, 3), value, dtype=np.uint8),
                                       grid_shape=(4, 4))
    assert current
    assert cv2.imdecode(np.frombuffer(current, np.uint8), cv2.IMREAD_COLOR) is not None
    assert broadcaster.get_jpeg() is None
    assert broadcaster.latest_frame is None
    assert broadcaster.last_update_time == 0
    assert broadcaster.last_update_monotonic is None
    assert not Path(broadcaster.shm_path).exists()
    received, metadata = broadcaster.get_preview_frame(timeout=0)
    assert received is None
    assert metadata == {'session_id': broadcaster.session_id, 'frame_id': 0,
                        'age_ms': None, 'rows': 1, 'columns': 1}


def test_faint_single_channel_detail_covering_over_one_percent_keeps_a_dark_frame(broadcaster):
    raw = np.zeros((96, 160, 3), dtype=np.uint8)
    # Preserve real dark detail even though its blue-only luminance is very low.
    raw[40:60, 80:100, 0] = 4
    jpeg = broadcaster.update_frame(raw)
    received, metadata = broadcaster.get_preview_frame(timeout=0)
    assert received == jpeg and received
    assert metadata['frame_id'] == 1


def test_dark_textured_night_frame_is_published(broadcaster):
    texture = (np.indices((96, 160)).sum(axis=0) % 24).astype(np.uint8)
    raw = np.repeat(texture[:, :, None], 3, axis=2)
    jpeg = broadcaster.update_frame(raw)
    assert broadcaster.get_jpeg() == jpeg and jpeg
    assert broadcaster.frame_id == 1


def test_initial_unused_black_pane_does_not_freeze_the_camera_wall(broadcaster):
    raw = np.full((96, 160, 3), 40, dtype=np.uint8)
    raw[:24, :40] = 0
    jpeg = broadcaster.update_frame(raw, grid_shape=(4, 4))
    received, metadata = broadcaster.get_preview_frame(timeout=0)
    assert received == jpeg and received
    assert (metadata['rows'], metadata['columns']) == (4, 4)
    assert metadata['frame_id'] == 1
    assert 'black_panes' not in metadata
    for value in (50, 60):
        raw[:] = value
        raw[:24, :40] = 0
        current = broadcaster.update_frame(raw, grid_shape=(4, 4))
        assert broadcaster.get_jpeg() == current
    assert broadcaster.frame_id == 3


def test_current_return_bytes_still_age_history_for_direct_broadcaster_consumers(broadcaster):
    history = AlertHistory(MediaConfig(history_frames=2))
    good = publish(broadcaster)
    history.append(good, 0, 'synthetic', has_person=True)
    for timestamp in (1, 2):
        current = broadcaster.update_frame(np.zeros((96, 160, 3), dtype=np.uint8))
        assert current and current != good
        history.append(current, timestamp, 'synthetic', has_person=False)
    assert history.snapshot() == ()
    assert [frame.timestamp for frame in history.frames] == [1, 2]
    assert broadcaster.get_jpeg() == good
    assert broadcaster.frame_id == 1


def test_sparse_camera_labels_do_not_publish_a_nearly_black_capture(broadcaster):
    previous = publish(broadcaster, grid_shape=(4, 4))
    source = np.zeros((96, 160, 3), dtype=np.uint8)
    # Tiny capture labels remain visible even when all sixteen feeds go black.
    for row in range(4):
        for column in range(4):
            source[row * 24 + 2, column * 40 + 2:column * 40 + 7] = 255
    current = broadcaster.update_frame(source, grid_shape=(4, 4))
    assert current and current != previous
    assert broadcaster.get_jpeg() == previous
    assert broadcaster.frame_id == 1


def test_canary_holds_whole_http_preview_until_recovery(
        preview_server, broadcaster):
    previous = publish(broadcaster, 70, grid_shape=(2, 2))
    source = np.full((96, 160, 3), 90, dtype=np.uint8)
    source[:48, 80:] = 0  # Pane2 is unavailable; the other panes keep advancing.
    source[2, 82:87] = 255
    current = broadcaster.update_frame(source, grid_shape=(2, 2))
    status, headers, body = request(preview_server, '/preview-frame')
    assert current != previous
    assert status == 200 and body == previous
    assert_frame_headers(headers, broadcaster, 1, (2, 2))
    query = urlencode({'session': broadcaster.session_id, 'after': 1})
    status, headers, body = request(preview_server, '/preview-frame?' + query)
    assert status == 204 and body == b''
    assert_frame_headers(headers, broadcaster, 1, (2, 2))
    recovered = publish(broadcaster, 140, grid_shape=(2, 2))
    status, headers, body = request(preview_server, '/preview-frame?' + query)
    assert status == 200 and body == recovered
    assert_frame_headers(headers, broadcaster, 2, (2, 2))


def test_camera_labels_covering_two_percent_trigger_preview_hold_only(broadcaster):
    previous = publish(broadcaster, 70, grid_shape=(2, 2))
    raw = camera_wall(value=90)
    raw[:48, :80] = 0
    raw[0, :80] = 255  # 2.08% remains visible: fails the strict inference skip.
    quality = analyze_black_panes(raw, 2, 2)
    assert quality.blank_panes == ()
    assert quality.preview_blank_panes == (0,)
    current = broadcaster.update_frame(raw, grid_shape=(2, 2), quality=quality)
    assert current != previous  # Current capture is still available for alert history.
    assert broadcaster.get_jpeg() == previous
    assert broadcaster.frame_id == 1
    recovered = publish(broadcaster, 110, grid_shape=(2, 2))
    assert broadcaster.get_jpeg() == recovered and broadcaster.frame_id == 2


def test_staggered_dropout_holds_until_every_newly_bad_pane_recovers(broadcaster, monkeypatch):
    clock = {'now': 100.}
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: clock['now'])
    encoder = Mock(wraps=streamer.cv2.imencode)
    monkeypatch.setattr(streamer.cv2, 'imencode', encoder)
    good = broadcaster.update_frame(camera_wall(), grid_shape=(2, 2))
    saved_frame = broadcaster.latest_frame.copy()
    saved_wall = broadcaster.last_update_time
    path = Path(broadcaster.shm_path)
    saved_mtime = path.stat().st_mtime_ns
    for stamp, missing in [(100.1, (0,)), (100.6, (0, 1)), (100.9, (1,))]:
        clock['now'] = stamp
        current = broadcaster.update_frame(camera_wall(missing, value=80), grid_shape=(2, 2))
        assert current and current != good
        assert broadcaster.get_jpeg() == good
        assert broadcaster.frame_id == 1
        assert np.array_equal(broadcaster.latest_frame, saved_frame)
        assert broadcaster.last_update_time == saved_wall
        assert broadcaster.last_update_monotonic == 100.
        assert path.read_bytes() == good and path.stat().st_mtime_ns == saved_mtime
    unchanged, metadata = broadcaster.get_preview_frame(broadcaster.session_id, 1, timeout=0)
    assert unchanged is None and metadata['age_ms'] == 900
    clock['now'] = 101.1
    recovered = broadcaster.update_frame(camera_wall(value=100), grid_shape=(2, 2))
    assert broadcaster.get_jpeg() == recovered and recovered != good
    assert broadcaster.frame_id == 2
    # Current alert-history bytes still receive one encode per processed frame;
    # holding the preview never adds a second encode or a compositing pass.
    assert encoder.call_count == 5


def test_staggered_panes_cannot_extend_hold_past_two_seconds(broadcaster, monkeypatch):
    clock = {'now': 100.}
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: clock['now'])
    good = broadcaster.update_frame(camera_wall(), grid_shape=(2, 2))
    for stamp, missing in [(101., (0,)), (102.75, (0, 1)), (102.99, (0, 1, 2))]:
        clock['now'] = stamp
        broadcaster.update_frame(camera_wall(missing), grid_shape=(2, 2))
        assert broadcaster.get_jpeg() == good
        assert broadcaster.frame_id == 1
    clock['now'] = 103.
    partial = broadcaster.update_frame(camera_wall((0, 1, 2), value=90), grid_shape=(2, 2))
    assert broadcaster.get_jpeg() == partial and partial != good
    assert broadcaster.frame_id == 2 and broadcaster.last_update_monotonic == 103.
    clock['now'] = 103.1
    newer = broadcaster.update_frame(camera_wall((0, 1, 2), value=110), grid_shape=(2, 2))
    assert broadcaster.get_jpeg() == newer and newer != partial
    assert broadcaster.frame_id == 3  # Persistent unavailable panes do not re-arm the hold.


def test_unused_pane_does_not_keep_a_recovered_canary_on_hold(broadcaster, monkeypatch):
    clock = {'now': 100.}
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: clock['now'])
    baseline = broadcaster.update_frame(camera_wall((3,)), grid_shape=(2, 2))
    clock['now'] = 100.2
    broadcaster.update_frame(camera_wall((0, 3)), grid_shape=(2, 2))
    assert broadcaster.get_jpeg() == baseline
    clock['now'] = 100.5
    recovered = broadcaster.update_frame(camera_wall((3,), value=100), grid_shape=(2, 2))
    assert broadcaster.get_jpeg() == recovered and recovered != baseline
    assert broadcaster.frame_id == 2


@pytest.mark.parametrize('shape,grid', [((120, 200), (2, 2)), ((96, 160), (1, 4))])
def test_resolution_or_grid_change_discards_previous_canary_hold(broadcaster, monkeypatch, shape, grid):
    clock = {'now': 100.}
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: clock['now'])
    baseline = broadcaster.update_frame(camera_wall(), grid_shape=(2, 2))
    clock['now'] = 100.2
    broadcaster.update_frame(camera_wall((0,)), grid_shape=(2, 2))
    assert broadcaster.get_jpeg() == baseline
    clock['now'] = 100.4
    current = broadcaster.update_frame(camera_wall((0,), shape=shape, grid_shape=grid), grid_shape=grid)
    assert broadcaster.get_jpeg() == current and current != baseline
    assert broadcaster.frame_id == 2
    assert broadcaster.grid_shape == grid
    clock['now'] = 100.6
    newer = broadcaster.update_frame(camera_wall((0,), shape=shape, grid_shape=grid, value=90), grid_shape=grid)
    assert broadcaster.get_jpeg() == newer
    assert broadcaster.frame_id == 3


def test_precomputed_raw_quality_is_reused_without_rescanning(broadcaster, monkeypatch):
    source = np.full((96, 160, 3), 80, dtype=np.uint8)
    source[:48, :80] = 0
    quality = analyze_black_panes(source, 2, 2)
    monkeypatch.setattr(streamer, 'analyze_black_panes',
                        Mock(side_effect=AssertionError('quality should not be recomputed')))
    annotated = source.copy()
    cv2.rectangle(annotated, (4, 4), (70, 40), (255, 255, 255), -1)
    current = broadcaster.update_frame(annotated, source_frame=source, grid_shape=(2, 2),
                                       quality=quality)
    received, metadata = broadcaster.get_preview_frame(timeout=0)
    assert received == current and current
    assert metadata['frame_id'] == 1


def test_debug_quality_logs_dark_transitions_and_periodic_summary_only(broadcaster, monkeypatch):
    clock = {'now': 100.}
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: clock['now'])
    logger = Mock()
    broadcaster.debug_log = logger
    good = camera_wall()
    dim = good.copy()
    dim[:48, :80] = 16
    for raw in (good, good, dim, dim):
        quality = analyze_black_panes(raw, 2, 2, diagnostics=True)
        broadcaster.observe_quality(quality, raw.shape, (2, 2))
    assert logger.call_count == 2
    message = logger.call_args.args[0]
    assert 'capture=3' in message and 'blank=[]' in message
    assert '1:0.00/100.00/100.00/16.00/-' in message
    clock['now'] = 130.
    broadcaster.observe_quality(quality, dim.shape, (2, 2))
    assert logger.call_count == 3
    assert 'capture=5' in logger.call_args.args[0]
    broadcaster.debug_log = None
    broadcaster.observe_quality(None, None, None)  # No diagnostics work when disabled.
    assert logger.call_count == 3


def test_debug_guard_logs_recovery_and_timeout_without_repeated_hold_messages(broadcaster):
    logger = Mock()
    broadcaster.debug_log = logger
    layout = (96, 160, 2, 2)
    assert not broadcaster._hold_preview((3,), layout, 100.)
    assert broadcaster._hold_preview((0, 3), layout, 101.)
    assert broadcaster._hold_preview((0, 3), layout, 101.5)
    assert broadcaster._hold_preview((0, 1, 3), layout, 102.)
    assert not broadcaster._hold_preview((3,), layout, 102.1)
    assert broadcaster._hold_preview((2, 3), layout, 103.)
    assert not broadcaster._hold_preview((2, 3), layout, 105.)
    assert not broadcaster._hold_preview((2, 3), layout, 106.)
    messages = [call.args[0] for call in logger.call_args_list]
    assert [message.split('decision=')[1].split()[0] for message in messages] == [
        'baseline', 'hold_start', 'hold_changed', 'release_recovered',
        'hold_start', 'release_timeout']
    assert 'held=[1, 2]' in messages[3] and 'elapsed_ms=1100' in messages[3]
    assert 'held=[3]' in messages[-1] and 'elapsed_ms=2000' in messages[-1]


def test_main_skips_wholly_blank_capture_before_inference_but_processes_partial_wall(
        broadcaster, monkeypatch):
    import main as application
    from trajectory import TrackingConfig

    black = np.zeros((96, 160, 3), dtype=np.uint8)
    for row in range(4):
        for column in range(4):
            black[row * 24 + 2, column * 40 + 2:column * 40 + 7] = 255
    partial = black.copy()
    partial[24:48, 40:80] = 50
    good = np.full((96, 160, 3), 60, dtype=np.uint8)
    camera = Mock()
    camera.get_frame.side_effect = [black, partial, good, KeyboardInterrupt()]
    pipeline = SimpleNamespace(
        tracking_config=TrackingConfig(rows=4, columns=4, min_movement_frames=0),
        run_inference=Mock(return_value=([], [])), pane_scores={}, preview_boxes=[],
        trackers={}, stream_generation=0, detectors=[], device='cpu',
        draw_trajectories=Mock(), get_model_colors=lambda: {}, get_confirmed_panes=lambda: [])
    health, lights, sender, callback = Mock(), Mock(), Mock(), Mock()
    encoding = Mock(wraps=broadcaster.update_frame)
    monkeypatch.setattr(broadcaster, 'update_frame', encoding)
    overrides = {
        'get_camera_manager': lambda: camera, 'get_model_pipeline': lambda: pipeline,
        'RuntimeHealth': lambda *args: health, 'start_preview_server': lambda **kwargs: None,
        'get_broadcaster': lambda: broadcaster, 'initialize_bot': lambda: None,
        'AlertMediaSender': lambda *args, **kwargs: sender, 'LightingService': lambda config: lights,
        'config': {'lighting': {'enabled': False}}, 'DEBUG_MODE': False, 'INTER_FRAME_DELAY': 0,
        'ALERT_MEDIA_CONFIG': {'debug_mode': False, 'zoom_enabled': False},
    }
    for name, value in overrides.items():
        monkeypatch.setattr(application, name, value)
    monkeypatch.setattr(application.time, 'sleep', lambda seconds: None)
    application.main(frame_callback=callback)
    assert pipeline.run_inference.call_count == 2
    assert pipeline.run_inference.call_args_list[0].args[0] is partial
    assert pipeline.run_inference.call_args_list[1].args[0] is good
    assert health.frame.call_count == 2
    assert encoding.call_count == callback.call_count == 2
    assert encoding.call_args_list[0].kwargs['quality'].blank_panes == tuple(
        index for index in range(16) if index != 5)
    assert encoding.call_args_list[1].kwargs['quality'].blank_panes == ()
    sender.submit.assert_not_called()
    lights.offer.assert_not_called()
    lights.close.assert_called_once()
    camera.stop.assert_called_once()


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
    masks = {frame_id: ((frame_id % (rows * columns),) if rows * columns > 1 else ())
             for frame_id, (rows, columns) in grids.items()}
    for frame_id in range(1, 41):
        ok, encoded = cv2.imencode('.jpg', np.full((64, 96, 3), frame_id * 5, dtype=np.uint8))
        assert ok
        expected[frame_id] = encoded.tobytes()
    identifiers = iter(expected)
    monkeypatch.setattr(streamer.cv2, 'imencode',
                        lambda *args: (True, np.frombuffer(expected[next(identifiers)], dtype=np.uint8)))

    def publish_frame(frame_id):
        raw = np.full((96, 160, 3), 40, dtype=np.uint8)
        rows, columns = grids[frame_id]
        for index in masks[frame_id]:
            row, column = divmod(index, columns)
            raw[row * 96 // rows:(row + 1) * 96 // rows,
                column * 160 // columns:(column + 1) * 160 // columns] = 0
        broadcaster.update_frame(raw, grid_shape=grids[frame_id])

    publish_frame(1)
    _, first_headers, first_body = request(preview_server, '/preview-frame')
    assert first_body == expected[int(first_headers['X-Frame-Id'])]
    assert_frame_headers(first_headers, broadcaster, 1, grids[1])
    errors = []

    def produce():
        try:
            for frame_id in range(2, 41):
                publish_frame(frame_id)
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
