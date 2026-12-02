import io
import subprocess
import sys
import threading
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest
from alert_media import MediaConfig, AlertHistory, HistoryFrame, draw_person_zoom, encode_alert_video
from alerts import AlertMediaSender
from trajectory import TrackingConfig


def jpeg(value=0, width=96, height=64):
    ok, data = cv2.imencode('.jpg', np.full((height, width, 3), value, np.uint8))
    assert ok
    return data.tobytes()


def test_zoom_uses_raw_pixels_without_mutating_inference_input():
    raw = np.zeros((180, 240, 3), np.uint8)
    raw[80:100, 90:100] = [0, 255, 0]
    saved = raw.copy()
    canvas = np.zeros_like(raw)
    result = draw_person_zoom(raw, [([90, 80, 100, 100], 'a')], MediaConfig(), canvas=canvas)
    assert np.array_equal(raw, saved)
    assert np.count_nonzero(canvas) == 0
    assert np.count_nonzero(np.all(result == [0, 255, 0], axis=2)) > 200


def test_cross_model_zoom_duplicates_are_suppressed():
    raw = np.full((180, 240, 3), 100, np.uint8)
    a = ([90, 80, 100, 100], 'a')
    b = ([90, 80, 100, 100], 'a')
    assert np.array_equal(draw_person_zoom(raw, [a], MediaConfig()),
                          draw_person_zoom(raw, [a, b], MediaConfig()))


def test_zoom_never_spills_into_another_camera_pane():
    raw = np.full((180, 400, 3), 100, np.uint8)
    result = draw_person_zoom(raw, [([190, 80, 230, 100], 'a')], MediaConfig(),
                              TrackingConfig(rows=1, columns=2))
    assert np.array_equal(result[:, :200], raw[:, :200])
    assert not np.array_equal(result[:, 200:], raw[:, 200:])


def test_sixty_frame_history_is_chronological_bounded_and_immutable():
    history = AlertHistory(MediaConfig())
    for i in range(65):
        history.append(jpeg(i), i, 'camera')
    snapshot = history.snapshot()
    assert [f.timestamp for f in snapshot] == list(range(5, 65))
    history.append(jpeg(100), 100, 'new-camera')
    assert len(history.snapshot()) == 1
    assert len(snapshot) == 60 and snapshot[-1].timestamp == 64


def test_history_byte_budget_and_invalid_encode():
    data = jpeg()
    history = AlertHistory(MediaConfig(history_max_mb=len(data)*2/1024/1024))
    for i in range(5):
        history.append(data, i, 'a')
    assert len(history.snapshot()) == 2
    assert history.size_bytes == len(data)*2
    history.append(None, 6, 'a')
    assert len(history.snapshot()) == 2


def test_real_h264_clip_has_all_sixty_frames(tmp_path):
    frames = tuple(HistoryFrame(jpeg(i*3, width=95, height=63), i) for i in range(60))
    path = tmp_path / 'alert.mp4'
    encode_alert_video(frames, path, 5)
    video = cv2.VideoCapture(str(path))
    decoded = []
    while True:
        ok, image = video.read()
        if not ok:
            break
        decoded.append(image)
    video.release()
    assert len(decoded) == 60
    assert decoded[0].shape[:2] == (64, 96)
    assert decoded[-1].mean() > decoded[0].mean() + 100
    blob = path.read_bytes()
    assert b'avc1' in blob  # H.264, not OpenCV's unsupported-in-some-clients mp4v
    assert blob.index(b'moov') < blob.index(b'mdat')  # Streamable header


def sender_without_thread(bot, config=None):
    sender = object.__new__(AlertMediaSender)
    sender.bot = bot
    sender.config = config or MediaConfig()
    sender.chat_ids = [1, 2]
    return sender


def test_video_encoding_failure_falls_back_to_independent_photo_streams():
    bot = MagicMock()
    sender = sender_without_thread(bot)
    frames = (HistoryFrame(jpeg(10), 0), HistoryFrame(jpeg(20), 1))
    sent = []
    bot.sendPhoto.side_effect = lambda chat, photo, **kw: sent.append((chat, photo.read()))
    with patch('alert_media.encode_alert_video', side_effect=RuntimeError('no encoder')):
        sender.send_snapshot(frames)
    assert sorted(sent) == [(1, frames[-1].jpeg), (2, frames[-1].jpeg)]
    bot.sendVideo.assert_not_called()
    assert all("caption" not in call.kwargs for call in bot.sendPhoto.call_args_list)


def test_video_upload_failure_falls_back_only_for_failed_recipient(tmp_path):
    bot = MagicMock()
    sender = sender_without_thread(bot)
    def encode(frames, path, fps, **kwargs):
        path.write_bytes(b'video')
    videos = []
    photos = []
    def upload(chat, clip, **kwargs):
        videos.append((chat, clip.read()))
        if chat == 1:
            raise RuntimeError('upload failed')
    bot.sendVideo.side_effect = upload
    bot.sendPhoto.side_effect = lambda chat, photo, **kw: photos.append(chat)
    with patch('alert_media.encode_alert_video', side_effect=encode):
        sender.send_snapshot((HistoryFrame(jpeg(), 0), HistoryFrame(jpeg(), 1)))
    assert sorted(videos) == [(1, b'video'), (2, b'video')]
    assert all("caption" not in call.kwargs for call in bot.sendVideo.call_args_list)
    assert photos == [1]


def test_submission_remains_nonblocking_with_a_busy_encoder():
    started, release = threading.Event(), threading.Event()
    def blocked(self, frames):
        started.set()
        release.wait(5)
    with patch.object(AlertMediaSender, 'send_snapshot', blocked):
        sender = AlertMediaSender(MagicMock(), MediaConfig(), chat_ids=[])
        frame = (HistoryFrame(jpeg(), 0),)
        try:
            assert sender.submit(frame)
            assert started.wait(2)
            assert not sender.submit(frame)
            assert not sender.submit(frame)  # Bounded queue; returns without waiting
        finally:
            release.set()
            sender.queue.join()


def test_fast_recipient_delivers_during_another_recipients_retry_without_queuing():
    """One failed chat must not delay another or release the active-clip slot."""
    retry_started = threading.Event()
    release_retry = threading.Event()
    fast_delivery_reported = threading.Event()
    clip_complete = threading.Event()
    bot, health = MagicMock(), MagicMock()
    streams, payloads, statuses, attempts = [], [], [], {}
    encoded_paths = []

    def encode(frames, path, fps, **kwargs):
        path.write_bytes(b'one immutable encoded clip')
        encoded_paths.append(path)

    def upload(chat, clip, **kwargs):
        attempts[chat] = attempts.get(chat, 0) + 1
        streams.append(clip)
        payloads.append((chat, clip.read()))
        if chat == 1:
            if attempts[chat] == 1:
                raise TimeoutError('first attempt failed')
            retry_started.set()
            assert release_retry.wait(5), 'test did not release the stalled recipient'
            assert Path(clip.name).exists()
        else:
            assert retry_started.wait(5), 'first recipient never reached its retry'

    def update_health(**values):
        statuses.append(values)
        if values.get('last_delivery_recipients') == 1 and values.get('last_delivery_at'):
            fast_delivery_reported.set()
        if 'media_busy_since' in values and values['media_busy_since'] is None:
            clip_complete.set()

    bot.sendVideo.side_effect = upload
    health.update.side_effect = update_health
    frames = (HistoryFrame(jpeg(), 0), HistoryFrame(jpeg(20), 1))
    with patch('alert_media.encode_alert_video', side_effect=encode) as encoder:
        sender = AlertMediaSender(bot, MediaConfig(retry_backoff_seconds=.001),
                                  chat_ids=[1, 2], health=health)
        try:
            assert sender.submit(frames)
            assert retry_started.wait(3)
            assert fast_delivery_reported.wait(3), 'fast recipient was blocked by another recipient'
            assert not clip_complete.is_set()
            assert encoded_paths[0].exists()
            assert not sender.submit(frames)
            assert not sender.submit(frames)
        finally:
            release_retry.set()
            assert clip_complete.wait(5), 'sender did not finish after retry was released'
            sender.queue.join()

    assert encoder.call_count == 1
    assert attempts == {1: 2, 2: 1}
    assert all(payload == b'one immutable encoded clip' for _, payload in payloads)
    assert len({id(stream) for stream in streams}) == 3
    assert all(stream.closed for stream in streams)
    assert not encoded_paths[0].exists()
    assert [s['last_delivery_recipients'] for s in statuses if 'last_delivery_recipients' in s][-1] == 2
    assert [s['media_error'] for s in statuses if 'media_error' in s][-1] is None
    bot.sendPhoto.assert_not_called()


def test_recipient_parallelism_is_bounded_for_a_large_chat_list():
    bot = MagicMock()
    sender = sender_without_thread(bot, MediaConfig(video_enabled=False))
    sender.chat_ids = list(range(7))
    four_started, release, finished = threading.Event(), threading.Event(), threading.Event()
    lock = threading.Lock()
    active, peak, delivered, failures = 0, 0, [], []

    def upload(chat, photo, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 4:
                four_started.set()
        try:
            assert release.wait(5)
            delivered.append((chat, photo.read()))
        finally:
            with lock:
                active -= 1

    def send():
        try:
            sender.send_snapshot((HistoryFrame(b'jpeg', 0),))
        except BaseException as exc:
            failures.append(exc)
        finally:
            finished.set()

    bot.sendPhoto.side_effect = upload
    worker = threading.Thread(target=send, daemon=True)
    worker.start()
    try:
        assert four_started.wait(3), 'four recipients should be able to upload together'
    finally:
        release.set()
        assert finished.wait(5)
        worker.join()
    assert not failures
    assert peak == 4
    assert sorted(delivered) == [(chat, b'jpeg') for chat in range(7)]


def test_no_recipients_does_not_start_an_invalid_worker_pool():
    bot = MagicMock()
    sender = sender_without_thread(bot, MediaConfig(video_enabled=False))
    sender.chat_ids = []
    sender.health = MagicMock()
    sender.send_snapshot((HistoryFrame(b'jpeg', 0),))
    bot.sendPhoto.assert_not_called()
    bot.sendVideo.assert_not_called()
    assert sender.health.update.call_args.kwargs['last_delivery_recipients'] == 0


def test_stalled_recipient_does_not_hold_process_open_at_shutdown():
    script = textwrap.dedent('''
        import threading
        from alert_media import HistoryFrame, MediaConfig
        from alerts import AlertMediaSender

        started = threading.Event()
        class StalledBot:
            def sendPhoto(self, *args, **kwargs):
                started.set()
                threading.Event().wait(30)

        sender = AlertMediaSender(StalledBot(), MediaConfig(video_enabled=False), chat_ids=[1, 2])
        assert sender.submit((HistoryFrame(b'jpeg', 0),))
        assert started.wait(3), 'synthetic upload did not start'
        # Exit while recipients are blocked, as happens when the service stops.
    ''')
    result = subprocess.run([sys.executable, '-c', script], capture_output=True,
                            text=True, timeout=8)
    assert result.returncode == 0, result.stderr


def test_preview_encoded_jpeg_is_the_same_one_saved_and_buffered(tmp_path):
    from streamer import PreviewBroadcaster
    broadcaster = PreviewBroadcaster()
    broadcaster.shm_path = str(tmp_path / 'preview.jpg')
    raw = np.zeros((180, 240, 3), np.uint8)
    raw[80:100, 90:100] = [0, 255, 0]
    display = draw_person_zoom(raw, [([90, 80, 100, 100], 'a')], MediaConfig())
    encoded = broadcaster.update_frame(display)
    assert encoded == broadcaster.get_jpeg() == (tmp_path / 'preview.jpg').read_bytes()
    assert not np.array_equal(cv2.imdecode(np.frombuffer(encoded, np.uint8), 1), raw)


def test_default_zoom_doubles_previous_dimensions_when_pane_has_room():
    raw = np.zeros((1080, 1920, 3), np.uint8)
    box = ([200, 200, 220, 240], 'person')
    original_resize = cv2.resize
    with patch('alert_media.cv2.resize', wraps=original_resize) as resize:
        draw_person_zoom(raw, [box], MediaConfig(), TrackingConfig(rows=3, columns=3))
    assert resize.call_args.args[1] == (120, 240)


def test_empty_observations_are_omitted_but_age_out_old_people():
    history = AlertHistory(MediaConfig(history_frames=3))
    history.append(jpeg(10), 0, 'a', has_person=True)
    history.append(jpeg(20), 1, 'a', has_person=False)
    history.append(jpeg(30), 2, 'a', has_person=True)
    assert [f.timestamp for f in history.snapshot()] == [0, 2]
    assert history.size_bytes == len(jpeg(10)) + len(jpeg(30))
    history.append(jpeg(40), 3, 'a', has_person=False)
    assert [f.timestamp for f in history.snapshot()] == [2]
    history.append(jpeg(), 4, 'new-source', has_person=False)
    assert history.snapshot() == () and history.size_bytes == 0


def test_single_person_frame_sends_one_fps_video(tmp_path):
    bot = MagicMock()
    sender = sender_without_thread(bot)
    received = []
    def upload(chat, clip, **kwargs):
        path = tmp_path / f'{chat}.mp4'
        path.write_bytes(clip.read())
        cap = cv2.VideoCapture(str(path))
        received.append((cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)))
        cap.release()
    bot.sendVideo.side_effect = upload
    sender.send_snapshot((HistoryFrame(jpeg(), 0),))
    assert received == [(1, 1), (1, 1)]
    bot.sendPhoto.assert_not_called()


def test_zoom_labels_keep_each_models_raw_confidence_and_color():
    raw = np.full((1080, 1920, 3), 100, np.uint8)
    detections = [([200, 200, 250, 280], 'frcnn', .87),
                  ([200, 200, 250, 280], 'yolo', .63)]
    colors = {'frcnn': (0, 0, 255), 'yolo': (50, 205, 50)}
    with patch('alert_media.cv2.putText', wraps=cv2.putText) as text, \
         patch('alert_media.cv2.resize', wraps=cv2.resize) as resize:
        draw_person_zoom(raw, detections, MediaConfig(), model_colors=colors)
    assert resize.call_count == 1
    calls = {call.args[1]: call.args for call in text.call_args_list}
    for model, percentage in [('frcnn', '87%'), ('yolo', '63%')]:
        assert calls[model][5] == calls[percentage][5] == colors[model]
        assert calls[model][2][0] < calls[percentage][2][0]
        assert calls[model][2][1] == calls[percentage][2][1]
        assert calls[model][4] >= .7


def test_debug_mode_defaults_on_and_can_hide_only_inset_labels():
    assert MediaConfig().debug_mode is True
    with pytest.raises(ValueError, match='debug_mode must be boolean'):
        MediaConfig(debug_mode='false')
    raw = np.full((540, 960, 3), 100, np.uint8)
    with patch('alert_media.cv2.putText', wraps=cv2.putText) as text, \
         patch('alert_media.cv2.resize', wraps=cv2.resize) as resize:
        result = draw_person_zoom(raw, [([200, 200, 250, 280], 'yolo', .9)],
                                  MediaConfig(debug_mode=False))
    text.assert_not_called()
    assert resize.call_count == 1
    assert not np.array_equal(result, raw)


def test_four_by_four_focus_doubles_height_and_stays_fixed(tmp_path):
    from alert_media import compose_alert_frame, draw_confirmed_panes
    raw = np.zeros((180, 320, 3), np.uint8)
    raw[90:135, 240:320] = (40, 120, 210)  # Pane 12
    focus = (.75, .5, 1., .75)
    combined = compose_alert_frame(raw, focus)
    assert combined.shape == (360, 320, 3)
    assert np.array_equal(combined[:180], raw)
    assert np.all(combined[180:] == (40, 120, 210))
    draw_confirmed_panes(raw, [(240, 90, 320, 135)])
    assert tuple(raw[90, 240]) == (0, 255, 0)
    assert tuple(raw[89, 239]) == (0, 0, 0)
    ok, data = cv2.imencode('.jpg', raw)
    history = AlertHistory(MediaConfig())
    history.append(data.tobytes(), 0, 'grid')
    history.append(data.tobytes(), 1, 'grid')
    snapshot = history.snapshot(focus)
    history.append(jpeg(), 2, 'different-source')
    assert all(frame.focus_box == focus for frame in snapshot)
    path = tmp_path/'focused.mp4'
    encode_alert_video(snapshot, path, 1)
    cap = cv2.VideoCapture(str(path))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 2
    assert cap.get(cv2.CAP_PROP_FPS) == 1
    ok, decoded = cap.read()
    cap.release()
    assert ok and decoded.shape == (360, 320, 3)
    assert np.allclose(decoded[260, 160], (40, 120, 210), atol=8)


def test_non_square_focus_is_letterboxed_not_stretched():
    from alert_media import compose_alert_frame
    raw = np.full((100, 200, 3), 160, np.uint8)
    result = compose_alert_frame(raw, (0, 0, .5, 1))
    assert result.shape == (200, 200, 3)
    assert np.all(result[100:, :50] == 0)
    assert np.all(result[100:, 50:150] == 160)


def test_broadcaster_pane_border_survives_banner_and_scaling(tmp_path):
    from streamer import PreviewBroadcaster
    broadcaster = PreviewBroadcaster()
    broadcaster.shm_path = str(tmp_path/'preview.jpg')
    raw = np.zeros((720, 1280, 3), np.uint8)
    encoded = broadcaster.update_frame(raw, target_width=640,
                                      confirmed_panes=[(320, 0, 640, 180)])
    decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), 1)
    assert decoded.shape == (360, 640, 3)
    b, g, r = map(int, decoded[1, 200])
    assert g > 180 and g > b+80 and g > r+80


def test_status_text_does_not_darken_top_background(tmp_path):
    from streamer import PreviewBroadcaster
    broadcaster = PreviewBroadcaster()
    broadcaster.shm_path = str(tmp_path/'preview.jpg')
    raw = np.full((180, 1280, 3), 180, np.uint8)
    encoded = broadcaster.update_frame(raw)
    decoded = cv2.imdecode(np.frombuffer(encoded, np.uint8), 1)
    assert np.allclose(decoded[32, 1100], (180, 180, 180), atol=2)


def test_focus_history_excludes_people_in_other_panes():
    history = AlertHistory(MediaConfig())
    history.append(jpeg(), 1, 'grid', person_centroids=((.1, .1),))
    history.append(jpeg(), 2, 'grid', person_centroids=((.9, .9),))
    history.append(jpeg(), 3, 'grid', person_centroids=((.1, .1), (.9, .9)))
    snapshot = history.snapshot((.75, .75, 1., 1.))
    assert [f.timestamp for f in snapshot] == [2, 3]
    assert [f.timestamp for f in history.snapshot()] == [1, 2, 3]


def test_sender_reports_encoding_failure_even_when_photo_succeeds():
    sender = sender_without_thread(MagicMock())
    sender.health = MagicMock()
    with patch('alert_media.encode_alert_video', side_effect=RuntimeError('no encoder')):
        sender.send_snapshot((HistoryFrame(jpeg(), 0),))
    status = sender.health.update.call_args.kwargs
    assert status['media_error'] == 'Video encoding failed: RuntimeError'
    assert status['last_delivery_recipients'] == 2
    assert status['last_delivery_at'] > 0


def test_preroll_is_restricted_to_triggering_track_and_observed_frames(tmp_path):
    history = AlertHistory(MediaConfig())
    focus=(0,0,.5,1);person=(0,'yolo',2);wall=(0,'yolo',1);other=(1,'yolo',2)
    for time, ids, centers in [(0,[wall],[(.2,.5)]),
                               (1,[person,wall],[(.2,.5)]),
                               (2,[other],[(.7,.5)]),
                               (3,[person],[(.2,.5)])]:
        history.append(jpeg(time),time,'source',track_ids=ids,person_centroids=centers)
    clip=history.snapshot(focus,[person])
    assert [f.timestamp for f in clip]==[1,3]
    output=tmp_path/'preroll.mp4'
    encode_alert_video(clip,output,1)
    video=cv2.VideoCapture(str(output))
    assert video.read()[0] and video.read()[0] and not video.read()[0]
    video.release()
    assert history.snapshot(focus,[])==()
    # Identity-less legacy history must never leak into a tracked selection.
    history.append(jpeg(),4,'source',person_centroids=[(.2,.5)])
    assert [f.timestamp for f in history.snapshot(focus,[person])]==[1,3]
    history.append(jpeg(),5,'new-source',track_ids=[person],person_centroids=[(.2,.5)])
    assert [f.timestamp for f in history.snapshot(focus,[person])]==[5]
