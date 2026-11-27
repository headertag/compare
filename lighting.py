"""Scheduled Lutron sequences; inference writes only a coalesced event mailbox."""
from dataclasses import dataclass
from datetime import datetime, time as daytime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
import asyncio
import json
import logging
import math
import os
import random
import threading
import time


@lru_cache(maxsize=128)
def sunrise_timestamp(day, latitude, longitude, timezone):
    """Compute once per date/location. No sunrise means no activation window."""
    try:
        from astral import Observer
        from astral.sun import sunrise
        return sunrise(Observer(latitude, longitude), date=day,
                       tzinfo=ZoneInfo(timezone)).timestamp()
    except (ImportError, ValueError) as error:
        logging.getLogger(__name__).warning(
            '[LIGHTING] sunrise unavailable on %s (%s); activation disabled for this window',
            day, type(error).__name__)
        return None


@dataclass(frozen=True)
class Light:
    device_id: str
    name: str
    level: int = 75


@dataclass(frozen=True)
class LightingConfig:
    enabled: bool = False
    timezone: str = 'America/Toronto'
    start_time: str = '01:00'
    end_time: str = '06:00'
    latitude: float | None = None
    longitude: float | None = None
    bridge_host: str = ''
    credentials_dir: str = '.local/lighting/credentials'
    state_path: str = '.local/lighting/state.json'
    step_seconds: float = 3.0
    hold_seconds: float = 300.0
    jitter_seconds: float = 60.0
    event_max_age_seconds: float = 5.0
    command_timeout_seconds: float = 8.0
    retry_seconds: float = 5.0
    sequence: tuple = ()

    @classmethod
    def parse(cls, values):
        values = dict(values or {})
        values['sequence'] = tuple(Light(str(item['device_id']), item['name'], item.get('level', 75))
                                   for item in values.get('sequence', []))
        return cls(**values)

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError('lighting.enabled must be boolean')
        ZoneInfo(self.timezone)
        times = (self.start_time,) if self.end_time == 'sunrise' else (self.start_time, self.end_time)
        for value in times:
            if not isinstance(value, str) or len(value) != 5 or value[2] != ':':
                raise ValueError('lighting times must use HH:MM')
            daytime.fromisoformat(value)
        for name, limit in (('latitude', 90), ('longitude', 180)):
            value = getattr(self, name)
            if value is None and self.end_time != 'sunrise':
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not -limit <= value <= limit):
                raise ValueError(f'lighting.{name} must be a coordinate between {-limit} and {limit}')
        if self.start_time == self.end_time:
            raise ValueError('lighting start_time and end_time must differ')
        for name in ('step_seconds', 'hold_seconds', 'jitter_seconds', 'event_max_age_seconds',
                     'command_timeout_seconds', 'retry_seconds'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'lighting.{name} must be finite')
            if value < 0 or (name not in ('step_seconds', 'jitter_seconds') and value == 0):
                raise ValueError(f'lighting.{name} is out of range')
        if self.enabled and (not self.bridge_host or not self.sequence):
            raise ValueError('enabled lighting needs bridge_host and sequence')
        if len({light.device_id for light in self.sequence}) != len(self.sequence):
            raise ValueError('lighting sequence IDs must be unique')
        for light in self.sequence:
            if not light.name or not light.device_id:
                raise ValueError('lighting targets require device_id and name')
            if type(light.level) is not int or not 1 <= light.level <= 100:
                raise ValueError('lighting level must be an integer from 1 to 100')

    def in_window(self, wall_time):
        local = datetime.fromtimestamp(wall_time, ZoneInfo(self.timezone))
        if self.end_time == 'sunrise':
            start = datetime.combine(local.date(), daytime.fromisoformat(self.start_time), local.tzinfo)
            if wall_time < start.timestamp():
                start -= timedelta(days=1)
            end = sunrise_timestamp(start.date(), self.latitude, self.longitude, self.timezone)
            if end is None:
                return False
            if end <= start.timestamp():
                end = sunrise_timestamp(start.date() + timedelta(days=1), self.latitude,
                                        self.longitude, self.timezone)
            return end is not None and start.timestamp() <= wall_time < end
        current = local.time()
        start, end = daytime.fromisoformat(self.start_time), daytime.fromisoformat(self.end_time)
        return start <= current < end if start < end else current >= start or current < end


class SequenceState:
    """Clock-injected state logic, independent of the bridge and worker thread."""
    def __init__(self, config):
        self.config = config
        self.original, self.names, self.modified = {}, {}, []
        self.phase, self.index = 'idle', 0
        self.deadline = self.next_step = 0.0

    @property
    def active(self):
        return self.phase != 'idle'

    def trigger(self, levels, now, jitter):
        if not self.active:
            self.original = dict(levels)
            self.names = {light.device_id: light.name for light in self.config.sequence}
            self.modified = []
            self.phase, self.index, self.next_step = 'forward', 0, now
        elif self.phase == 'reverse':
            self.phase, self.index, self.next_step = 'forward', 0, now
        self.deadline = max(self.deadline, now + self.config.hold_seconds + jitter)

    def expire(self, now):
        if self.active and self.phase != 'reverse':
            self.phase, self.next_step = 'reverse', now

    def next_action(self, now):
        if not self.active:
            return None
        if now >= self.deadline:
            self.expire(now)
        if now < self.next_step:
            return None
        if self.phase == 'forward':
            if self.index >= len(self.config.sequence):
                self.phase = 'holding'
                return None
            light = self.config.sequence[self.index]
            return light.device_id, max(light.level, self.original[light.device_id])
        if self.phase == 'reverse':
            if not self.modified:
                self.phase, self.original, self.names = 'idle', {}, {}
                return None
            device_id = self.modified[-1]
            return device_id, self.original[device_id]
        return None

    def before_command(self, device_id):
        # A timed-out write may apply, so persist this before network activity.
        if self.phase == 'forward' and device_id not in self.modified:
            self.modified.append(device_id)

    def succeeded(self, device_id, now):
        if self.phase == 'forward':
            self.index += 1
        elif self.phase == 'reverse':
            self.modified.remove(device_id)
        self.next_step = now + self.config.step_seconds

    def payload(self, now, wall_time):
        return {'version': 1, 'bridge_host': self.config.bridge_host,
                'original': self.original, 'modified': self.modified, 'names': self.names,
                'expires_at': wall_time + max(0, self.deadline - now)}

    def recover(self, payload, now, wall_time):
        if payload.get('version') != 1 or payload.get('bridge_host') != self.config.bridge_host:
            raise ValueError('lighting recovery belongs to another bridge or version')
        original, names = payload['original'], payload['names']
        if not isinstance(original, dict) or not isinstance(names, dict):
            raise ValueError('invalid lighting restoration state')
        for key, value in original.items():
            if not isinstance(key, str) or not isinstance(names.get(key), str):
                raise ValueError('invalid lighting restoration identity')
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError('invalid lighting restoration level')
        if not isinstance(payload['modified'], list) or any(key not in original for key in payload['modified']):
            raise ValueError('invalid lighting restoration target')
        self.original, self.names = original, names
        self.modified = list(dict.fromkeys(payload['modified']))
        # Restart restores, rather than replaying a stale lights-on event.
        self.phase, self.deadline, self.next_step = 'reverse', now, now


class LutronClient:
    def __init__(self, config):
        self.config, self.bridge = config, None

    async def connect(self):
        from pylutron_caseta.smartbridge import Smartbridge
        path = Path(self.config.credentials_dir)
        if json.loads((path / 'bridge.json').read_text()).get('host') != self.config.bridge_host:
            raise ValueError('lighting credentials are for a different bridge')
        self.bridge = Smartbridge.create_tls(self.config.bridge_host,
                                            keyfile=str(path / 'client.key'),
                                            certfile=str(path / 'client.crt'),
                                            ca_certs=str(path / 'bridge.crt'))
        await self.bridge.connect()

    def levels(self, names):
        devices, levels = self.bridge.get_devices(), {}
        for device_id, name in names.items():
            device = devices[device_id]
            if device['name'] != name or device['type'] not in ('WallDimmer', 'PlugInDimmer', 'WallSwitch',
                                                               'DivaSmartDimmer', 'DivaSmartSwitch'):
                raise ValueError('lighting target identity or type changed')
            level = device.get('current_state')
            if isinstance(level, bool) or not isinstance(level, (int, float)) or not math.isfinite(level) or not 0 <= level <= 100:
                raise ValueError('lighting state unavailable')
            levels[device_id] = level
        return levels

    async def set_level(self, device_id, level):
        await self.bridge.set_value(device_id, level)

    async def close(self):
        if self.bridge is not None:
            await self.bridge.close()


class LightingService:
    def __init__(self, config=None, logger=print, client_factory=LutronClient,
                 monotonic=time.monotonic, wall_clock=time.time, rng=None):
        self.config = config if isinstance(config, LightingConfig) else LightingConfig.parse(config)
        self.log, self.client_factory = logger, client_factory
        self.monotonic, self.wall_clock = monotonic, wall_clock
        self.rng = rng or random.Random()
        self.state = SequenceState(self.config)
        self._lock = threading.Lock()
        self._pending = None
        self._stop = threading.Event()
        self._thread = None
        self._last_persist = 0.0
        self._last_log = {}
        self._startup_recovery = False

    def start(self):
        if self._thread is not None:
            return
        if not self.config.enabled and not Path(self.config.state_path).exists():
            return
        self._thread = threading.Thread(target=self._thread_main, name='lighting', daemon=True)
        self._thread.start()

    def offer(self):
        if not self.config.enabled or self._stop.is_set():
            return
        now, wall = self.monotonic(), self.wall_clock()
        if self.config.in_window(wall):
            with self._lock:
                self._pending = (now, wall)

    def close(self, timeout=10):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _message(self, text, throttle=0):
        now = self.monotonic()
        if now - self._last_log.get(text, -math.inf) >= throttle:
            self.log(f'[LIGHTING] {text}')
            self._last_log[text] = now

    def _persist(self):
        path = Path(self.config.state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.state.active:
            path.unlink(missing_ok=True)
            return
        data = json.dumps(self.state.payload(self.monotonic(), self.wall_clock()))
        temporary = path.with_name(path.name + '.tmp')
        fd = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'w') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        self._last_persist = self.monotonic()

    def _take_pending(self):
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None or self._stop.is_set():
            return None
        stamp, wall = pending
        if self.monotonic() - stamp > self.config.event_max_age_seconds:
            return None
        if not self.config.in_window(wall) or not self.config.in_window(self.wall_clock()):
            return None
        return stamp

    def _refresh(self, now):
        self.state.trigger(self.state.original, now, self.rng.uniform(0, self.config.jitter_seconds))
        if now - self._last_persist >= 5:
            self._persist()
            self._message('person still present; hold timer refreshed', 30)

    def _thread_main(self):
        try:
            asyncio.run(self._run())
        except Exception as error:
            self._message(f'worker stopped: {type(error).__name__}; retained recovery state')

    async def _run(self):
        path = Path(self.config.state_path)
        if path.exists():
            self.state.recover(json.loads(path.read_text()), self.monotonic(), self.wall_clock())
            self._startup_recovery = True
            self._message('restoring interrupted sequence before accepting new triggers')
        client, retry_at, stopping_at = None, 0.0, None
        try:
            while True:
                now = self.monotonic()
                if self._stop.is_set():
                    stopping_at = now if stopping_at is None else stopping_at
                    self.state.expire(now)
                    self.state.next_step = now
                    if not self.state.active or now - stopping_at >= 8:
                        break
                pending = None if self._startup_recovery else self._take_pending()
                if pending is not None and self.state.active:
                    self._refresh(now)
                    pending = None
                if client is None and (pending is not None or self.state.active):
                    if now < retry_at:
                        await asyncio.sleep(.1)
                        continue
                    candidate = self.client_factory(self.config)
                    try:
                        await asyncio.wait_for(candidate.connect(), self.config.command_timeout_seconds)
                        client = candidate
                    except Exception as error:
                        self._message(f'bridge unavailable: {type(error).__name__}', 60)
                        try:
                            await asyncio.wait_for(candidate.close(), 2)
                        except Exception:
                            pass
                        retry_at = self.monotonic() + self.config.retry_seconds
                        await asyncio.sleep(.1)
                        continue
                    if not self._startup_recovery:
                        latest = self._take_pending()
                        if latest is not None:
                            pending = latest
                    if pending is not None and (self.monotonic() - pending > self.config.event_max_age_seconds
                                                or not self.config.in_window(self.wall_clock())):
                        pending = None
                now = self.monotonic()
                if pending is not None and client is not None:
                    if self.state.active:
                        self._refresh(now)
                    else:
                        names = {light.device_id: light.name for light in self.config.sequence}
                        try:
                            levels = client.levels(names)
                        except (KeyError, ValueError, ConnectionError) as error:
                            self._message(f'cannot read safe baseline: {type(error).__name__}', 60)
                            try:
                                await asyncio.wait_for(client.close(), 2)
                            except Exception:
                                pass
                            client = None
                            retry_at = now + self.config.retry_seconds
                            continue
                        self.state.trigger(levels, now, self.rng.uniform(0, self.config.jitter_seconds))
                        self._persist()
                        self._message('person confirmed; starting sequence')
                if self.state.active and not self.config.in_window(self.wall_clock()):
                    self.state.expire(now)
                action = self.state.next_action(now)
                if action and client is not None:
                    device_id, level = action
                    try:
                        client.levels({device_id: self.state.names[device_id]})
                    except (KeyError, ValueError, ConnectionError) as error:
                        self._message(f'target unavailable device={device_id}: {type(error).__name__}; restoration retained', 60)
                        self.state.expire(now)
                        if device_id in self.state.modified:
                            self.state.modified.remove(device_id)
                            self.state.modified.insert(0, device_id)
                        self.state.next_step = now + self.config.retry_seconds
                        self._persist()
                        try:
                            await asyncio.wait_for(client.close(), 2)
                        except Exception:
                            pass
                        client = None
                        retry_at = now + self.config.retry_seconds
                        continue
                    self.state.before_command(device_id)
                    self._persist()
                    phase = self.state.phase
                    try:
                        await asyncio.wait_for(client.set_level(device_id, level), self.config.command_timeout_seconds)
                        self.state.succeeded(device_id, self.monotonic())
                        self._persist()
                        self._message(f'{phase} device={device_id} level={level:g}')
                    except Exception as error:
                        self.state.expire(self.monotonic())
                        if phase == 'reverse' and device_id in self.state.modified:
                            self.state.modified.remove(device_id)
                            self.state.modified.insert(0, device_id)
                        self._persist()
                        self._message(f'command failed: {type(error).__name__}; restoring originals', 60)
                        try:
                            await asyncio.wait_for(client.close(), 2)
                        except Exception:
                            pass
                        client = None
                        retry_at = self.monotonic() + self.config.retry_seconds
                if not self.state.active:
                    if path.exists():
                        self._persist()
                        self._message('sequence complete; original light levels restored')
                    if self._startup_recovery:
                        with self._lock:
                            self._pending = None
                    self._startup_recovery = False
                    if not self.config.enabled:
                        break
                await asyncio.sleep(.1)
        finally:
            if self.state.active:
                self._persist()
            if client is not None:
                try:
                    await asyncio.wait_for(client.close(), 2)
                except Exception:
                    pass
