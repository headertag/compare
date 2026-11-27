from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo
import pytest
from lighting import LightingConfig, LightingService, Light, SequenceState


def config(**overrides):
    return LightingConfig(enabled=True, bridge_host='fixture.invalid',
                          sequence=(Light('1', 'Hallway'), Light('2', 'Kitchen')), **overrides)


def wall(hour, minute=0):
    return datetime(2026, 11, 27, hour, minute, tzinfo=ZoneInfo('America/Toronto')).timestamp()


def apply(state, now):
    action = state.next_action(now)
    if action:
        state.before_command(action[0]); state.succeeded(action[0], now)
    return action


def test_window_boundaries_and_overnight():
    cfg = config()
    assert not cfg.in_window(wall(0, 59))
    assert cfg.in_window(wall(1))
    assert not cfg.in_window(wall(6))
    cfg = config(start_time='19:00', end_time='06:00')
    assert cfg.in_window(wall(23)) and cfg.in_window(wall(2))
    assert not cfg.in_window(wall(12))


@pytest.mark.parametrize('kwargs', [dict(start_time='1:00'), dict(start_time='06:00'),
                                   dict(hold_seconds=0), dict(jitter_seconds=-1),
                                   dict(step_seconds=float('nan')), dict(enabled='false')])
def test_bad_config(kwargs):
    base = dict(enabled=True, bridge_host='fixture', sequence=(Light('1', 'Hall'),))
    base.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        LightingConfig(**base)


def test_sequence_and_reverse_restore_originals():
    state = SequenceState(config(step_seconds=3, hold_seconds=10, jitter_seconds=0))
    state.trigger({'1': 100, '2': 20}, 0, 0)
    assert apply(state, 0) == ('1', 100)
    assert apply(state, 2) is None
    assert apply(state, 3) == ('2', 75)
    assert apply(state, 6) is None
    assert apply(state, 10) == ('2', 20)
    assert apply(state, 13) == ('1', 100)
    assert apply(state, 16) is None and not state.active


def test_new_person_extends_hold_without_restarting_sequence():
    state = SequenceState(config(hold_seconds=10))
    state.trigger({'1': 0, '2': 0}, 0, 4); apply(state, 0)
    state.trigger({}, 8, 0)
    assert state.index == 1 and state.deadline == 18


def test_reset_never_shortens_randomized_deadline():
    state = SequenceState(config(hold_seconds=10))
    state.trigger({'1': 0, '2': 0}, 0, 60); state.trigger({}, 1, 0)
    assert state.deadline == 70


def test_new_person_during_reverse_rearms_and_keeps_baseline():
    state = SequenceState(config(hold_seconds=10, step_seconds=1))
    state.trigger({'1': 0, '2': 30}, 0, 0)
    apply(state, 0); apply(state, 1)
    assert apply(state, 10) == ('2', 30)
    state.trigger({}, 11, 0)
    assert apply(state, 11) == ('1', 75)
    assert apply(state, 12) == ('2', 75)
    assert apply(state, 21) == ('2', 30)
    assert apply(state, 22) == ('1', 0)


def test_restart_restores_even_if_configuration_changes():
    original = SequenceState(config()); original.trigger({'1': 0, '2': 30}, 0, 0); apply(original, 0)
    recovered = SequenceState(LightingConfig(enabled=True, bridge_host='fixture.invalid', sequence=(Light('9', 'New'),)))
    recovered.recover(original.payload(1, wall(2)), 100, wall(2))
    assert recovered.names == {'1': 'Hallway', '2': 'Kitchen'}
    assert apply(recovered, 100) == ('1', 0)
    assert recovered.next_action(104) is None


def test_mailbox_coalesces_and_expires_without_replay(tmp_path):
    clock = [0.0]
    service = LightingService(config(state_path=str(tmp_path/'state.json')),
                              monotonic=lambda: clock[0], wall_clock=lambda: wall(2))
    for n in range(1000):
        clock[0] = n / 100; service.offer()
    assert service._take_pending() == 9.99
    assert service._take_pending() is None
    service.offer(); clock[0] += 6
    assert service._take_pending() is None


def test_outside_window_discarded(tmp_path):
    service = LightingService(config(state_path=str(tmp_path/'state.json')), wall_clock=lambda: wall(12))
    service.offer()
    assert service._take_pending() is None


class FakeClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = {'1': 0, '2': 25}
        self.commands, self.closed = [], False

    async def connect(self):
        pass

    def levels(self, names):
        return {key: self.data[key] for key in names}

    async def set_level(self, device_id, level):
        persisted = json.loads(Path(self.cfg.state_path).read_text())
        assert device_id in persisted['modified']
        self.commands.append((device_id, level)); self.data[device_id] = level

    async def close(self):
        self.closed = True


def wait_for(predicate, seconds=3):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    assert predicate()


def test_worker_runs_off_inference_thread_and_restores(tmp_path):
    cfg = config(state_path=str(tmp_path/'state.json'), step_seconds=.1, hold_seconds=.4, jitter_seconds=0)
    client = FakeClient(cfg)
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: wall(2), logger=lambda _: None)
    service.start()
    try:
        start = time.monotonic(); service.offer()
        assert time.monotonic() - start < .05
        wait_for(lambda: len(client.commands) == 4)
        wait_for(lambda: not service.state.active)
        assert client.commands == [('1', 75), ('2', 75), ('2', 25), ('1', 0)]
        assert not Path(cfg.state_path).exists()
    finally:
        service.close()


def test_disabled_service_recovers_persisted_lights(tmp_path):
    cfg = LightingConfig(enabled=False, bridge_host='fixture.invalid', state_path=str(tmp_path/'state.json'), step_seconds=0)
    state = SequenceState(config()); state.trigger({'1': 0, '2': 25}, 0, 0); apply(state, 0)
    Path(cfg.state_path).write_text(json.dumps(state.payload(0, wall(2))))
    client = FakeClient(cfg); client.data['1'] = 75
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: wall(2), logger=lambda _: None)
    service.start(); service._thread.join(2)
    assert not service._thread.is_alive()
    assert client.commands == [('1', 0)]
    assert not Path(cfg.state_path).exists()


def test_disabled_default_no_thread_or_dependency(tmp_path):
    service = LightingService({'state_path': str(tmp_path/'absent.json')})
    service.start(); service.offer(); service.close()
    assert service._thread is None


def test_connection_delay_drops_stale_trigger(tmp_path):
    import asyncio
    cfg = config(state_path=str(tmp_path/'state.json'), event_max_age_seconds=.02)
    client = FakeClient(cfg)
    async def delayed():
        await asyncio.sleep(.1)
    client.connect = delayed
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: wall(2), logger=lambda _: None)
    service.start(); service.offer()
    time.sleep(.3); service.close()
    assert client.commands == []
    assert not Path(cfg.state_path).exists()


def test_window_end_restores_without_waiting_for_hold(tmp_path):
    cfg = config(state_path=str(tmp_path/'state.json'), step_seconds=0, hold_seconds=999)
    clock = [wall(2)]
    client = FakeClient(cfg)
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: clock[0], logger=lambda _: None)
    service.start(); service.offer()
    try:
        wait_for(lambda: len(client.commands) == 2)
        clock[0] = wall(6)
        wait_for(lambda: len(client.commands) == 4)
        assert client.commands[-2:] == [('2', 25), ('1', 0)]
    finally:
        service.close()


def test_command_timeout_restores_possible_applied_write(tmp_path):
    import asyncio
    cfg = config(state_path=str(tmp_path/'state.json'), step_seconds=0, command_timeout_seconds=.02, retry_seconds=.02)
    client = FakeClient(cfg); ordinary = client.set_level
    async def delayed(device_id, level):
        await ordinary(device_id, level)
        if level == 75:
            await asyncio.sleep(.1)
    client.set_level = delayed
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: wall(2), logger=lambda _: None)
    service.start(); service.offer()
    try:
        wait_for(lambda: len(client.commands) >= 2)
        assert client.commands == [('1', 75), ('1', 0)]
    finally:
        service.close()


def test_shutdown_restores_without_waiting_for_hold(tmp_path):
    cfg = config(state_path=str(tmp_path/'state.json'), step_seconds=3, hold_seconds=999)
    client = FakeClient(cfg)
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: wall(2), logger=lambda _: None)
    service.start(); service.offer()
    wait_for(lambda: len(client.commands) == 1)
    service.close(timeout=2)
    assert client.commands == [('1', 75), ('1', 0)]
    assert not service._thread.is_alive()
    assert not Path(cfg.state_path).exists()


def test_worker_new_person_during_reverse_resumes_sequence(tmp_path):
    cfg = config(state_path=str(tmp_path/'state.json'), step_seconds=0, hold_seconds=.25, jitter_seconds=0)
    client = FakeClient(cfg); ordinary = client.set_level
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: wall(2), logger=lambda _: None)
    injected = []
    async def command(device_id, level):
        await ordinary(device_id, level)
        if (device_id, level) == ('2', 25) and not injected:
            injected.append(True); service.offer()
    client.set_level = command
    service.start(); service.offer()
    try:
        wait_for(lambda: len(client.commands) >= 5)
        assert client.commands[:5] == [('1', 75), ('2', 75), ('2', 25), ('1', 75), ('2', 75)]
    finally:
        service.close()
    assert client.data == {'1': 0, '2': 25}


def test_state_file_private_permissions(tmp_path):
    cfg = config(state_path=str(tmp_path/'state.json'))
    service = LightingService(cfg)
    service.state.trigger({'1': 0, '2': 0}, time.monotonic(), 0)
    service.state.before_command('1'); service._persist()
    assert Path(cfg.state_path).stat().st_mode & 0o777 == 0o600


def test_failed_restore_does_not_block_other_lights(tmp_path):
    cfg = config(state_path=str(tmp_path/'state.json'), step_seconds=0, hold_seconds=.25,
                 jitter_seconds=0, retry_seconds=.02)
    client = FakeClient(cfg); ordinary = client.set_level
    reject = [True]
    async def command(device_id, level):
        if (device_id, level) == ('2', 25) and reject[0]:
            raise ConnectionError('synthetic target failure')
        await ordinary(device_id, level)
    client.set_level = command
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: wall(2), logger=lambda _: None)
    service.start(); service.offer()
    try:
        wait_for(lambda: ('1', 0) in client.commands)
        assert client.data == {'1': 0, '2': 75}
        wait_for(lambda: json.loads(Path(cfg.state_path).read_text())['modified'] == ['2'])
    finally:
        reject[0] = False
        service.close()
    assert client.data == {'1': 0, '2': 25}
    assert not Path(cfg.state_path).exists()


def solar_config(**kwargs):
    return config(end_time='sunrise', latitude=43.6532, longitude=-79.3832, **kwargs)


def test_toronto_sunrise_boundary():
    from datetime import date
    from lighting import sunrise_timestamp
    cfg = solar_config()
    end = sunrise_timestamp(date(2026, 11, 27), cfg.latitude, cfg.longitude, cfg.timezone)
    # Astral 3.2, sea-level Toronto observer: 07:26:54 EST on this date.
    local_end = datetime.fromtimestamp(end, ZoneInfo(cfg.timezone))
    assert (local_end.hour, local_end.minute) == (7, 26)
    assert not cfg.in_window(wall(0, 59))
    assert cfg.in_window(wall(1))
    assert cfg.in_window(end - .001)
    assert not cfg.in_window(end)
    assert not cfg.in_window(wall(12))


def test_evening_test_window_continues_until_following_sunrise():
    cfg = solar_config(start_time='18:00')
    assert not cfg.in_window(wall(17, 59))
    assert cfg.in_window(wall(18))
    assert cfg.in_window(wall(23))
    assert cfg.in_window(wall(0))  # Continuation of the previous evening.
    assert cfg.in_window(wall(7))
    assert not cfg.in_window(wall(8))
    assert not cfg.in_window(wall(12))


@pytest.mark.parametrize('day,hour,minute,offset', [
    ((2026, 3, 7), 6, 43, -5), ((2026, 3, 8), 7, 42, -4),
    ((2026, 10, 31), 7, 52, -4), ((2026, 11, 1), 6, 53, -5)])
def test_sunrise_uses_local_dst(day, hour, minute, offset):
    from datetime import date
    from lighting import sunrise_timestamp
    cfg = solar_config()
    end = sunrise_timestamp(date(*day), cfg.latitude, cfg.longitude, cfg.timezone)
    local_end = datetime.fromtimestamp(end, ZoneInfo(cfg.timezone))
    assert (local_end.hour, local_end.minute) == (hour, minute)
    assert local_end.utcoffset().total_seconds() == offset * 3600
    assert cfg.in_window(end - 1)
    assert not cfg.in_window(end)


@pytest.mark.parametrize('kwargs', [dict(latitude=None, longitude=-79), dict(latitude=43, longitude=None),
                                   dict(latitude=91, longitude=0), dict(latitude=0, longitude=-181),
                                   dict(latitude=True, longitude=0), dict(latitude=float('nan'), longitude=0)])
def test_sunrise_requires_valid_coordinates(kwargs):
    with pytest.raises(ValueError):
        config(end_time='sunrise', **kwargs)


def test_sunrise_calculation_cached_per_day(monkeypatch):
    from lighting import sunrise_timestamp
    from astral import sun
    sunrise_timestamp.cache_clear()
    calls = []
    original = sun.sunrise
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(sun, 'sunrise', counted)
    cfg = solar_config()
    for _ in range(100):
        assert cfg.in_window(wall(2))
    assert len(calls) == 1
    sunrise_timestamp.cache_clear()


def test_no_sunrise_fails_closed_and_logs_once(caplog):
    from lighting import sunrise_timestamp
    sunrise_timestamp.cache_clear()
    cfg = config(end_time='sunrise', latitude=89, longitude=0, timezone='UTC')
    stamp = datetime(2026, 6, 21, 2, tzinfo=ZoneInfo('UTC')).timestamp()
    for _ in range(5):
        assert not cfg.in_window(stamp)
    assert sum('sunrise unavailable' in record.message for record in caplog.records) == 1
    sunrise_timestamp.cache_clear()


def test_sunrise_closes_worker_window_and_restores(tmp_path):
    from datetime import date
    from lighting import sunrise_timestamp
    cfg = solar_config(state_path=str(tmp_path/'state.json'), step_seconds=0, hold_seconds=999)
    end = sunrise_timestamp(date(2026, 11, 27), cfg.latitude, cfg.longitude, cfg.timezone)
    clock = [end - 1]
    client = FakeClient(cfg)
    service = LightingService(cfg, client_factory=lambda _: client, wall_clock=lambda: clock[0], logger=lambda _: None)
    service.start(); service.offer()
    try:
        wait_for(lambda: len(client.commands) == 2)
        clock[0] = end
        wait_for(lambda: len(client.commands) == 4)
        assert client.commands[-2:] == [('2', 25), ('1', 0)]
    finally:
        service.close()
