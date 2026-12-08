import threading
import time
import os
import uuid
import cv2
from pathlib import Path
from alert_media import draw_confirmed_panes
from frame_quality import analyze_black_panes
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlsplit

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

class PreviewBroadcaster:
    """
    Thread-safe broadcaster for the latest processed frame.
    Stores frame in memory and exports to /dev/shm/preview.jpg.
    Uses Condition variables for zero-waste, change-driven streaming.
    """
    def __init__(self):
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.latest_jpeg = None
        self.latest_frame = None
        self.last_update_time = 0
        self.last_update_monotonic = None
        self.frame_id = 0
        self.session_id = uuid.uuid4().hex
        self.grid_shape = (1, 1)
        self._preview_layout = None
        self._previous_black_panes = frozenset()
        self._hold_panes = frozenset()
        self._hold_started = None
        self.dropout_hold_seconds = 2.0
        self.debug_log = None
        self._quality_capture = 0
        self._quality_signature = None
        self._quality_log_at = None
        self.shm_path = "/dev/shm/preview.jpg"
        self.local_path = "preview.jpg"

    def observe_quality(self, quality, shape, grid):
        """Log numbers only, on dark-pane transitions or every 30 seconds.

        This consumes the pre-inference sample statistics without reading or
        saving pixels. With debug disabled it does no formatting or timing work.
        """
        if self.debug_log is None:
            return
        self._quality_capture += 1
        dark = tuple(tuple(stat.pane for stat in quality.pane_stats
                           if getattr(stat, field) >= 90)
                     for field in ('sample_black_percent', 'sample_le16_percent',
                                   'sample_le32_percent'))
        signature = (shape[:2], grid, quality.blank_panes, quality.preview_blank_panes, dark)
        now = time.monotonic()
        if (signature == self._quality_signature and self._quality_log_at is not None
                and now - self._quality_log_at < 30):
            return
        self._quality_signature = signature
        self._quality_log_at = now
        samples = ' '.join(
            f'{stat.pane + 1}:{stat.sample_black_percent:.2f}/'
            f'{stat.sample_le16_percent:.2f}/{stat.sample_le32_percent:.2f}/'
            f'{stat.sample_mean_peak:.2f}/'
            + ('-' if stat.native_black_percent is None else f'{stat.native_black_percent:.2f}')
            for stat in quality.pane_stats)
        self.debug_log(f'[PREVIEW] quality capture={self._quality_capture} '
                       f'size={shape[1]}x{shape[0]} grid={grid[0]}x{grid[1]} '
                       f'blank={[pane + 1 for pane in quality.blank_panes]} '
                       f'preview_blank={[pane + 1 for pane in quality.preview_blank_panes]} '
                       f'sample_columns=le3_pct/le16_pct/le32_pct/mean_peak/native_le3_pct '
                       f'samples={samples}')

    def _log_hold(self, decision, black, held, elapsed=0):
        if self.debug_log is not None:
            self.debug_log(f'[PREVIEW] decision={decision} capture={self._quality_capture} '
                           f'frame_id={self.frame_id} '
                           f'black={[pane + 1 for pane in sorted(black)]} '
                           f'held={[pane + 1 for pane in sorted(held)]} '
                           f'elapsed_ms={elapsed * 1000:.0f}')

    def update_frame(self, frame, results=None, threshold=2.3, multi_box=None, status_text="Monitoring", target_width=1920, model_colors=None, confirmed_panes=(), grid_shape=(1, 1), source_frame=None, quality=None):
        """Encode this frame and hold the preview during brief black dropouts.

        The return value always belongs to this frame, so alert history keeps its
        existing aging/evidence semantics even when the preview holds its last
        good image. Pass unannotated pixels when ``frame`` already has overlays.
        """
        rows, columns = grid_shape
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in (rows, columns)):
            raise ValueError('Preview grid rows and columns must be positive integers')
        orig_h, orig_w = frame.shape[:2]
        source = frame if source_frame is None else source_frame
        # Main already checked raw pixels before inference. Standalone preview
        # callers still get the same check, before overlays add visible pixels.
        quality = quality if quality is not None else analyze_black_panes(source, rows, columns)

        # Decouple preview resolution from 2K inference resolution for fast, low-latency streaming
        if orig_w > target_width:
            scale = target_width / float(orig_w)
            target_h = int(orig_h * scale)
            preview_img = cv2.resize(frame, (target_width, target_h), interpolation=cv2.INTER_LINEAR)
        else:
            scale = 1.0
            preview_img = frame.copy()

        h, w = preview_img.shape[:2]

        # Color palette
        color_green = (0, 230, 0)
        color_red = (0, 0, 255)
        color_cyan = (255, 255, 0)
        color_white = (255, 255, 255)

        score = sum(results) if results else 0.0
        is_alert = score >= threshold

        # Default fallback color mapping
        default_model_colors = {
            "detr": (0, 0, 255),       # Red
            "yolos": (255, 100, 0),    # Cyan/Blue
            "frcnn": (0, 255, 255),    # Yellow
            "retinanet": (255, 0, 255), # Magenta
            "yolov5": (0, 165, 255),   # Orange
        }
        active_model_colors = {**default_model_colors, **(model_colors or {})}

        # Draw all candidate bounding boxes discovered across active models
        if multi_box:
            for i, item in enumerate(multi_box):
                if len(item) == 2:
                    box_coords, model_name = item
                else:
                    box_coords, model_name = item[0], "detect"

                # Scale coordinates to preview dimensions
                startX = int(box_coords[0] * scale)
                startY = int(box_coords[1] * scale)
                endX = int(box_coords[2] * scale)
                endY = int(box_coords[3] * scale)

                box_color = color_green if is_alert else active_model_colors.get(model_name, color_cyan)
                cv2.rectangle(preview_img, (startX, startY), (endX, endY), box_color, 2)

                label = f"{model_name}"
                cv2.putText(preview_img, label, (startX, max(startY - 6, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

        # Draw status text directly over the image, without a background bar.
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
        status_color = color_red if is_alert else color_green
        alert_status = "⚠️ ALERT TRIGGERED" if is_alert else "LIVE MONITOR"

        # Status text: score, threshold, timestamp, and native resolution
        left_text = f"[{alert_status}] Score: {score:.2f} / {threshold:.2f}  |  {timestamp_str}  |  {orig_w}x{orig_h}"
        cv2.putText(preview_img, left_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_white, 1)
        cv2.circle(preview_img, (w - 20, 18), 7, status_color, -1)

        draw_confirmed_panes(preview_img, confirmed_panes, scale)

        # Encode to lightweight JPEG (quality 75, ~25KB per frame)
        ret, jpeg = cv2.imencode('.jpg', preview_img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ret:
            jpeg_bytes = jpeg.tobytes()
            if quality.all_blank:
                # Do not advance identity/freshness or replace snapshots: the
                # browser holds its good image, and prolonged loss still goes stale.
                return jpeg_bytes
            with self.condition:
                now = time.monotonic()
                if self._hold_preview(quality.preview_blank_panes, (orig_h, orig_w, rows, columns), now):
                    return jpeg_bytes
                self.latest_jpeg = jpeg_bytes
                self.latest_frame = preview_img
                self.last_update_time = time.time()
                self.last_update_monotonic = now
                self.grid_shape = (rows, columns)
                self.frame_id += 1
                self.condition.notify_all()

            # Atomic save to /dev/shm (RAM buffer) and local preview.jpg
            try:
                tmp_shm = self.shm_path + ".tmp"
                with open(tmp_shm, "wb") as f:
                    f.write(jpeg_bytes)
                os.replace(tmp_shm, self.shm_path)
            except Exception:
                pass
            return jpeg_bytes
        return None

    def _hold_preview(self, black_panes, layout, now):
        """Hold a brief staggered dropout, without hiding a failed pane forever.

        Called under the publication lock. Already-black/unused panes are not
        a canary; only a previously visible pane becoming black starts a hold.
        """
        black = frozenset(black_panes)
        if layout != self._preview_layout:
            self._preview_layout = layout
            self._previous_black_panes = black
            self._hold_panes = frozenset()
            self._hold_started = None
            self._log_hold('baseline', black, ())
            return False
        previous_held = self._hold_panes
        newly_black = black - self._previous_black_panes
        self._previous_black_panes = black
        self._hold_panes = (self._hold_panes | newly_black) & black
        if not self._hold_panes:
            if self._hold_started is not None:
                self._log_hold('release_recovered', black, previous_held, now - self._hold_started)
            self._hold_started = None
            return False
        if self._hold_started is None:
            self._hold_started = now
            self._log_hold('hold_start', black, self._hold_panes)
        if now - self._hold_started >= self.dropout_hold_seconds:
            self._log_hold('release_timeout', black, self._hold_panes, now - self._hold_started)
            self._hold_started = None
            self._hold_panes = frozenset()
            return False
        if previous_held and previous_held != self._hold_panes:
            self._log_hold('hold_changed', black, self._hold_panes, now - self._hold_started)
        return True

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def get_jpeg_wait(self, last_seen_id=None, timeout=2.0):
        """Wait for new bytes; a timeout must not replay an old frame as fresh."""
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.latest_jpeg is not None and
                (last_seen_id is None or self.frame_id != last_seen_id), timeout)
            return (self.latest_jpeg if ready else None), self.frame_id

    def get_preview_frame(self, last_session=None, last_frame_id=None, timeout=2.0):
        """Atomically return new JPEG bytes and their identity/freshness metadata.

        Waiting releases the condition lock, so a slow browser cannot hold up
        inference. New sessions resynchronize clients after a service restart.
        """
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.latest_jpeg is not None and
                (last_session != self.session_id or last_frame_id != self.frame_id), timeout)
            age = (None if self.last_update_monotonic is None else
                   max(0, round((time.monotonic()-self.last_update_monotonic)*1000)))
            metadata = {'session_id': self.session_id, 'frame_id': self.frame_id, 'age_ms': age,
                        'rows': self.grid_shape[0], 'columns': self.grid_shape[1]}
            return (self.latest_jpeg if ready else None), metadata

_broadcaster = PreviewBroadcaster()

def get_broadcaster():
    return _broadcaster

class StreamingHandler(BaseHTTPRequestHandler):
    """HTTP handler serving MJPEG streams and snapshot JPEGs."""
    timeout = 10
    preview_wait_seconds = 2.0
    stream_idle_seconds = 10.0

    def log_message(self, format, *args):
        # Suppress standard HTTP request logging
        return

    def do_HEAD(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()

    def do_GET(self):
        broadcaster = get_broadcaster()
        target = urlsplit(self.path)
        path = target.path

        if path in ('/', '/index.html'):
            html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
    <title>Camera Monitor Preview</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        html, body { width: 100%; height: 100%; overflow: hidden; }
        body {
            background: #000;
            color: #e6edf3;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        .monitor {
            position: fixed;
            inset: 0;
            width: 100%;
            height: 100vh;
            height: 100dvh;
            display: grid;
            place-items: center;
        }
        .preview-viewport {
            position: relative;
            width: 100%;
            height: 100%;
            overflow: hidden;
        }
        img.stream {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: block;
        }
        .pane-controls {
            position: absolute;
            inset: 0;
        }
        .pane-controls button {
            position: absolute;
            border: 0;
            background: transparent;
            color: inherit;
            cursor: zoom-in;
            touch-action: manipulation;
        }
        .pane-controls button:focus-visible {
            outline: 3px solid #79c0ff;
            outline-offset: -3px;
        }
        .preview-viewport[data-zoomed="true"] .pane-controls button { cursor: zoom-out; }
        .zoom-label {
            position: fixed;
            top: max(12px, env(safe-area-inset-top));
            left: max(12px, env(safe-area-inset-left));
            max-width: calc(100vw - 80px - env(safe-area-inset-left) - env(safe-area-inset-right));
            padding: 8px 12px;
            border-radius: 8px;
            background: rgba(15, 17, 23, 0.5);
            font-size: 0.875rem;
            pointer-events: none;
        }
        .monitor-menu {
            position: fixed;
            top: max(12px, env(safe-area-inset-top));
            right: max(12px, env(safe-area-inset-right));
            z-index: 1;
        }
        .monitor-menu summary, .menu-panel {
            background: rgba(15, 17, 23, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 8px;
        }
        .monitor-menu summary {
            width: 44px;
            height: 44px;
            margin-left: auto;
            display: flex;
            align-items: center;
            justify-content: center;
            list-style: none;
            cursor: pointer;
            color: #fff;
        }
        .monitor-menu summary::-webkit-details-marker { display: none; }
        .monitor-menu summary:focus-visible, .menu-panel a:focus-visible,
        .menu-panel button:focus-visible {
            outline: 2px solid #79c0ff;
            outline-offset: 3px;
        }
        .menu-panel {
            position: absolute;
            right: 0;
            margin-top: 8px;
            width: min(360px, calc(100vw - 24px - env(safe-area-inset-left) - env(safe-area-inset-right)));
            max-height: calc(100dvh - 88px - env(safe-area-inset-top) - env(safe-area-inset-bottom));
            overflow: auto;
            padding: 16px;
            line-height: 1.6;
            font-size: 0.875rem;
            overflow-wrap: anywhere;
            text-shadow: 0 1px 3px #000;
        }
        .menu-panel h1 { font-size: 1rem; line-height: 1.4; margin-bottom: 12px; }
        .menu-panel p + p { margin-top: 8px; }
        .menu-panel a { color: #a5d6ff; text-underline-offset: 3px; }
        .menu-panel button {
            margin-top: 12px;
            padding: 8px 12px;
            color: inherit;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 6px;
            font: inherit;
            cursor: pointer;
        }
        .connection-notice {
            position: fixed;
            bottom: max(12px, env(safe-area-inset-bottom));
            left: max(12px, env(safe-area-inset-left));
            max-width: calc(100vw - 24px - env(safe-area-inset-left) - env(safe-area-inset-right));
            padding: 10px 14px;
            color: #ffe3a0;
            background: rgba(15, 17, 23, 0.75);
            border: 1px solid rgba(255, 227, 160, 0.3);
            border-radius: 8px;
            font-size: 0.875rem;
        }
        .live-dot {
            width: 8px;
            height: 8px;
            margin-right: 6px;
            border-radius: 50%;
            background: #d29922;
            display: inline-block;
        }
        .live-dot[data-state="live"] { background: #3fb950; }
        .live-dot[data-state="offline"], .live-dot[data-state="paused"] { background: #8b949e; }
    </style>
</head>
<body>
    <main class="monitor" aria-label="Camera monitor">
        <div id="preview-viewport" class="preview-viewport">
            <img class="stream" alt="Live Camera Preview" draggable="false">
            <div id="pane-controls" class="pane-controls"></div>
        </div>
    </main>
    <div id="preview-zoom-label" class="zoom-label" role="status" aria-live="polite" hidden></div>
    <div id="preview-notice" class="connection-notice" role="status" aria-live="polite">Connecting to camera preview…</div>
    <details class="monitor-menu">
        <summary aria-label="Camera information" title="Camera information">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M4 6h16M4 12h16M4 18h16" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
            </svg>
        </summary>
        <section class="menu-panel" aria-label="Camera information">
            <h1><span class="live-dot" aria-hidden="true"></span>Camera Object Detection Monitor</h1>
            <p id="preview-state" role="status" aria-live="polite">Connecting to camera preview…</p>
            <p>Source: <code>/dev/video0</code> &bull; Feed: <a href="/stream" target="_blank" rel="noopener">/stream</a></p>
            <p>Direct snapshot available at <a href="/preview.jpg" target="_blank" rel="noopener">/preview.jpg</a></p>
            <p>Jetson Orin Nano</p>
            <button id="preview-reconnect" type="button">Reconnect preview</button>
        </section>
    </details>
    <script>
        const menu = document.querySelector('.monitor-menu');
        document.addEventListener('pointerdown', (event) => {
            if (menu.open && !menu.contains(event.target)) menu.open = false;
        });
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && menu.open) {
                event.preventDefault();
                menu.open = false;
                menu.querySelector('summary').focus();
            }
        });
    </script>
    <script src="/preview.js" defer></script>
</body>
</html>"""
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html.encode('utf-8'))))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(html.encode('utf-8'))

        elif path == '/preview.js':
            data = Path(__file__).with_name('preview.js').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        elif path == '/preview-frame':
            try:
                query = parse_qs(target.query, keep_blank_values=True, max_num_fields=4)
                after = query.get('after', [None])
                session = query.get('session', [None])
                if len(after) != 1 or len(session) != 1:
                    raise ValueError('Repeated cursor fields')
                after, session = after[0], session[0]
                if after is not None and (not after.isascii() or not after.isdigit() or len(after) > 20):
                    raise ValueError('Invalid frame cursor')
                if session is not None and len(session) > 64:
                    raise ValueError('Invalid session cursor')
                after = None if after is None else int(after)
            except ValueError:
                self.send_error(400, 'Invalid preview cursor')
                return
            frame, metadata = broadcaster.get_preview_frame(
                session, after, timeout=self.preview_wait_seconds)
            try:
                self.send_response(200 if frame is not None else 204)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Preview-Session', metadata['session_id'])
                self.send_header('X-Frame-Id', str(metadata['frame_id']))
                self.send_header('X-Grid-Rows', str(metadata['rows']))
                self.send_header('X-Grid-Columns', str(metadata['columns']))
                if metadata['age_ms'] is not None:
                    self.send_header('X-Frame-Age-Ms', str(metadata['age_ms']))
                if frame is not None:
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(frame)))
                self.end_headers()
                if frame is not None:
                    self.wfile.write(frame)
            except (OSError, ConnectionError):
                pass  # Browser cancelled a long poll or went offline.

        elif path in ('/stream', '/video_feed'):
            self.send_response(200)
            self.send_header('Age', '0')
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()

            current_id = None
            last_sent = time.monotonic()
            try:
                while True:
                    frame, current_id = broadcaster.get_jpeg_wait(
                        last_seen_id=current_id, timeout=min(2.0, self.stream_idle_seconds))
                    if frame is not None:
                        self.wfile.write(b'--FRAME\r\n')
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(frame)))
                        self.end_headers()
                        self.wfile.write(frame)
                        self.wfile.write(b'\r\n')
                        self.wfile.flush()
                        last_sent = time.monotonic()
                    elif time.monotonic()-last_sent >= self.stream_idle_seconds:
                        self.wfile.write(b'--FRAME--\r\n')
                        break
            except (OSError, ConnectionError):
                pass

        elif path in ('/preview.jpg', '/latest.jpg', '/snapshot.jpg'):
            frame = broadcaster.get_jpeg()
            if frame is not None:
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(frame)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(frame)
            else:
                self.send_error(404, "No frame available yet")

        elif path == '/alert.jpg':
            if os.path.exists("ALERT.jpg"):
                with open("ALERT.jpg", "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404, "No alert triggered yet")
        else:
            self.send_error(404, "Not Found")

def start_preview_server(host="0.0.0.0", port=8080):
    """Starts the background threaded HTTP preview server."""
    try:
        server = ThreadedHTTPServer((host, port), StreamingHandler)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        print(f"[STREAMER] 🌐 Live monitor preview server running at http://{host}:{port}/")
        return server
    except Exception as e:
        print(f"[STREAMER] ⚠️ Could not start preview server on {host}:{port}: {e}")
        return None

if __name__ == "__main__":
    from camera import get_camera_manager
    print("[STREAMER] Starting standalone camera live preview server...")
    cam = get_camera_manager()
    cam.start()
    
    server = start_preview_server(host="0.0.0.0", port=8080)
    broadcaster = get_broadcaster()
    
    print("[STREAMER] Live camera feed available at: http://0.0.0.0:8080/")
    print("[STREAMER] Press Ctrl+C to stop.")
    
    try:
        while True:
            frame = cam.get_frame()
            if frame is not None:
                broadcaster.update_frame(frame, status_text="Live Camera Preview")
            time.sleep(0.03)  # ~30 FPS
    except KeyboardInterrupt:
        print("\n[STREAMER] Stopping stream server...")
    finally:
        cam.stop()
