import time
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_IDS, debug_print

def safe_media_error(exc):
    from media_transport import MediaDeliveryError
    return str(exc) if isinstance(exc, MediaDeliveryError) else type(exc).__name__


def initialize_bot():
    """Initializes and returns the Telegram bot object."""
    from media_transport import BoundedTelegramBot
    return BoundedTelegramBot(TELEGRAM_TOKEN)

def send_alert(bot, image_path='ALERT.jpg'):
    """Sends an image alert to the configured Telegram chats."""
    with open(image_path, 'rb') as alert_image:
        for chat_id in TELEGRAM_CHAT_IDS:
            try:
                bot.sendPhoto(chat_id, alert_image)
                alert_image.seek(0)
            except Exception as e:
                print(f"Failed to send photo to {chat_id}: {e}")


class AlertMediaSender:
    """One active clip, concurrent recipients; busy submissions are discarded."""
    def __init__(self, bot, media_config, chat_ids=None, health=None):
        import queue
        import threading
        self.health = health
        self.bot = bot
        self.config = media_config
        self.chat_ids = list(TELEGRAM_CHAT_IDS if chat_ids is None else chat_ids)
        self.queue = queue.Queue(maxsize=1)
        self.slot = threading.BoundedSemaphore(1)
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def submit(self, frames):
        import queue
        if not frames or not self.slot.acquire(blocking=False):
            return False
        try:
            self.queue.put_nowait(tuple(frames))
            debug_print(f"[MEDIA] queued frames={len(frames)} fps={self.config.playback_fps}")
            return True
        except queue.Full:
            self.slot.release()
            print('Alert media queue busy; inference continues without queuing another clip.')
            return False

    def _run(self):
        while True:
            frames = self.queue.get()
            try:
                self._health(media_busy_since=time.time())
                self.send_snapshot(frames)
            except Exception as exc:
                self._health(media_error='Worker failed: '+type(exc).__name__)
                print(f'Alert media failed: {safe_media_error(exc)}', flush=True)
            finally:
                self._health(media_busy_since=None)
                self.slot.release()
                self.queue.task_done()

    def _health(self, **values):
        if getattr(self, "health", None) is not None:
            self.health.update(**values)

    def _retry_upload(self, action, deadline, *, recipient=None, kind='media'):
        import subprocess
        from media_transport import MediaDeliveryError
        for attempt in range(self.config.upload_attempts):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Media delivery deadline reached')
            try:
                timeout = min(self.config.upload_timeout_seconds, remaining)
                debug_print(f'[MEDIA] upload recipient={recipient} kind={kind} '
                            f'attempt={attempt+1} timeout_seconds={timeout:.3f}')
                return action(timeout)
            except Exception as exc:
                retryable = isinstance(exc, (TimeoutError, subprocess.TimeoutExpired, OSError)) or (
                    isinstance(exc, MediaDeliveryError) and exc.retryable)
                if not retryable or attempt+1 >= self.config.upload_attempts:
                    raise
                delay = max(self.config.retry_backoff_seconds * 2**attempt,
                            getattr(exc, 'retry_after', 0))
                if delay >= deadline-time.monotonic():
                    raise TimeoutError('Media delivery deadline reached') from exc
                print(f'[MEDIA] retry recipient={recipient} kind={kind} attempt={attempt+2} '
                      f'delay_seconds={delay:g} reason={safe_media_error(exc)}', flush=True)
                time.sleep(delay)

    def _send_recipient(self, chat_id, recipient, frames, video, deadline, started):
        """Independent streams/retries, bounded by the clip's absolute deadline."""
        import io
        failures = []
        try:
            if video is not None:
                try:
                    def upload_video(timeout):
                        with video.open('rb') as clip:
                            self.bot.sendVideo(chat_id, clip, supports_streaming=True, timeout_seconds=timeout)
                    self._retry_upload(upload_video, deadline, recipient=recipient, kind='video')
                    delivered_at = time.time()
                    print(f'Telegram video delivered: {len(frames)} frames, {video.stat().st_size} bytes. '
                          f'recipient={recipient} elapsed_seconds={time.monotonic()-started:.3f}', flush=True)
                    return delivered_at, failures
                except Exception as exc:
                    failures.append('Video upload failed: '+safe_media_error(exc))
                    print(f'Video upload failed; using snapshot: {safe_media_error(exc)} '
                          f'recipient={recipient}', flush=True)
            def upload_photo(timeout):
                image = io.BytesIO(frames[-1].jpeg)
                image.name = 'person-alert.jpg'
                self.bot.sendPhoto(chat_id, image, timeout_seconds=timeout)
            self._retry_upload(upload_photo, deadline, recipient=recipient, kind='photo')
            delivered_at = time.time()
            print(f'[MEDIA] photo delivered recipient={recipient} '
                  f'elapsed_seconds={time.monotonic()-started:.3f}', flush=True)
            return delivered_at, failures
        except Exception as exc:
            failures.append('Alert delivery failed: '+safe_media_error(exc))
            print(f'Alert delivery failed: {safe_media_error(exc)} recipient={recipient}', flush=True)
            return None, failures

    def send_snapshot(self, frames):
        import queue
        import tempfile
        import threading
        from pathlib import Path
        from alert_media import encode_alert_video
        started = time.monotonic()
        deadline = started+self.config.delivery_timeout_seconds
        # Unique files and immutable JPEG bytes avoid concurrent ALERT.jpg races.
        with tempfile.TemporaryDirectory(prefix='compare-alert-') as directory:
            video = Path(directory) / 'trajectory.mp4'
            failures = []
            delivered = 0
            last_delivery_at = None
            have_video = False
            if self.config.video_enabled and frames:
                try:
                    debug_print(f"[MEDIA] encoding frames={len(frames)} fps={self.config.playback_fps}")
                    encode_alert_video(frames, video, self.config.playback_fps,
                                       timeout_seconds=max(0, deadline-time.monotonic()))
                    have_video = True
                    debug_print(f'[MEDIA] encoded frames={len(frames)} bytes={video.stat().st_size} '
                                f'elapsed_seconds={time.monotonic()-started:.3f}')
                except Exception as exc:
                    failures.append('Video encoding failed: '+type(exc).__name__)
                    print(f'Video encoding failed; using magnified snapshot: {safe_media_error(exc)}', flush=True)
            if self.chat_ids:
                # Encode once; independent uploads share an absolute wall-clock
                # deadline, not slices of it. Keep files alive until workers end.
                tasks, completed = queue.Queue(), queue.Queue()
                for index, chat_id in enumerate(self.chat_ids):
                    tasks.put((index+1, chat_id))

                def upload_recipients():
                    while True:
                        try:
                            recipient, chat_id = tasks.get_nowait()
                        except queue.Empty:
                            return
                        try:
                            result = self._send_recipient(chat_id, recipient, frames,
                                                          video if have_video else None, deadline, started)
                        except Exception as exc:
                            result = None, ['Recipient worker failed: '+type(exc).__name__]
                        completed.put(result)

                # Match the existing daemon media worker's shutdown behavior.
                # ThreadPoolExecutor would join at interpreter exit and hold up
                # service restarts while an upload retried its remaining budget.
                workers = [threading.Thread(target=upload_recipients, daemon=True,
                                            name=f'telegram-recipient-{index+1}')
                           for index in range(min(4, len(self.chat_ids)))]
                try:
                    for worker in workers:
                        worker.start()
                    for _ in self.chat_ids:
                        delivered_at, recipient_failures = completed.get()
                        failures.extend(recipient_failures)
                        if delivered_at is not None:
                            delivered += 1
                            last_delivery_at = max(last_delivery_at or delivered_at, delivered_at)
                            # A fast recipient's success is visible immediately,
                            # even while another recipient is retrying.
                            self._health(last_delivery_at=last_delivery_at,
                                         last_delivery_recipients=delivered, last_clip_frames=len(frames))
                finally:
                    for worker in workers:
                        if worker.ident is not None:
                            worker.join()

            status = {'media_error': '; '.join(sorted(set(failures))) or None,
                      'last_delivery_recipients': delivered, 'last_clip_frames': len(frames)}
            if delivered:
                status['last_delivery_at'] = last_delivery_at
            self._health(**status)
