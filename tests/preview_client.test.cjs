'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {PreviewClient, paneGeometry} = require('../preview.js');
const settle = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
const deferred = () => { let resolve, reject; const promise = new Promise((a, b) => { resolve = a; reject = b; }); return {promise, resolve, reject}; };
class Events {
    constructor() { this.handlers = new Map(); }
    addEventListener(type, fn) { if (!this.handlers.has(type)) this.handlers.set(type, new Set()); this.handlers.get(type).add(fn); }
    removeEventListener(type, fn) { this.handlers.get(type)?.delete(fn); }
    emit(type, details = {}) { for (const fn of [...(this.handlers.get(type) || [])]) fn({type, ...details}); }
}
class Clock {
    constructor() { this.now = 0; this.serial = 0; this.pending = new Map(); }
    setTimeout(fn, ms) { const id = ++this.serial; this.pending.set(id, {id, fn, at: this.now + ms, period: 0}); return id; }
    clearTimeout(id) { this.pending.delete(id); }
    setInterval(fn, ms) { const id = this.setTimeout(fn, ms); this.pending.get(id).period = ms; return id; }
    clearInterval(id) { this.pending.delete(id); }
    async advance(ms) {
        const end = this.now + ms;
        for (let count = 0; count < 20000; count++) {
            const timer = [...this.pending.values()].filter(x => x.at <= end).sort((a, b) => a.at - b.at || a.id - b.id)[0];
            if (!timer) break;
            this.now = timer.at;
            if (timer.period) timer.at += timer.period; else this.pending.delete(timer.id);
            timer.fn(); await settle();
            if (count === 19999) throw new Error('Runaway polling');
        }
        this.now = end; await settle();
    }
}
function response(id = 1, age = 0, session = 'session-a', status = 200, extra = {}) {
    const values = {'x-frame-id': String(id), 'x-preview-session': session, 'content-type': 'image/jpeg'};
    if (age !== null) values['x-frame-age-ms'] = String(age);
    if (extra.grid) {
        values['x-grid-rows'] = String(extra.grid[0]);
        values['x-grid-columns'] = String(extra.grid[1]);
    }
    return {status, headers: {get: key => values[key.toLowerCase()] ?? null}, blob: () => Promise.resolve({size: 10}), ...extra};
}
function harness({withZoom = false} = {}) {
    const clock = new Clock(), doc = new Events(), win = new Events();
    const image = {src: '', style: {}, removeAttribute(key) { if (key === 'src') this.src = ''; }};
    const state = {textContent: ''}, notice = {hidden: true, dataset: {}}, dot = {dataset: {}}, button = new Events();
    const nodes = {'img.stream': image, '#preview-state': state, '#preview-notice': notice, '#preview-reconnect': button, '.live-dot': dot};
    class Element extends Events {
        constructor() { super(); this.style = {}; this.dataset = {}; this.children = []; this.attributes = {}; }
        setAttribute(key, value) { this.attributes[key] = value; }
        replaceChildren(...children) { this.children = children; }
        appendChild(child) { this.children.push(child); }
        focus() { doc.activeElement = this; }
    }
    const monitorSize = {width: 1280, height: 800};
    if (withZoom) {
        for (const selector of ['main.monitor', '#preview-viewport', '#pane-controls', '#preview-zoom-label']) nodes[selector] = new Element();
        nodes['main.monitor'].getBoundingClientRect = () => monitorSize;
        doc.createElement = () => new Element();
    }
    doc.hidden = false; doc.querySelector = name => nodes[name];
    win.document = doc; win.navigator = {onLine: true};
    const URLs = {serial: 0, active: new Set(), revoked: [], createObjectURL() { const url = `blob:fixture-${++this.serial}`; this.active.add(url); return url; }, revokeObjectURL(url) { this.active.delete(url); this.revoked.push(url); }};
    const decodePlans = [], decoded = [];
    class Image {
        constructor() { this.src = ''; this.naturalWidth = 1920; this.naturalHeight = 1080; decoded.push(this); }
        decode() { const next = decodePlans.shift(); return next ? next() : Promise.resolve(); }
    }
    const requests = [];
    let active = 0, maxActive = 0;
    const fetch = (url, options) => {
        const pending = deferred();
        const record = {url, options, pending, active: true, aborted: false};
        const finish = () => { if (record.active) { record.active = false; active--; } };
        options.signal.addEventListener('abort', () => { record.aborted = true; finish(); });
        record.resolve = value => { finish(); pending.resolve(value); };
        record.reject = error => { finish(); pending.reject(error); };
        requests.push(record); active++; maxActive = Math.max(maxActive, active);
        return pending.promise;
    };
    const client = new PreviewClient({window: win, document: doc, image, fetch, Image, URL: URLs,
                                      AbortController, now: () => clock.now, random: () => .5, timers: clock});
    return {clock, doc, win, image, state, notice, dot, button, URLs, requests, client, decoded, decodePlans, nodes, monitorSize,
            maxActive: () => maxActive, latest: () => requests.at(-1)};
}
async function initialFrame(h, id = 1, age = 0) {
    h.client.start(); h.latest().resolve(response(id, age)); await settle();
}

test('decodes before cursor advancement and keeps last good image on malformed JPEG', async () => {
    const h = harness(); await initialFrame(h);
    assert.equal(h.client.cursor, 1); assert.equal(h.dot.dataset.state, 'live');
    const old = h.image.src;
    await h.clock.advance(30);
    h.decodePlans.push(() => Promise.reject(new Error('bad JPEG')));
    h.latest().resolve(response(2)); await settle();
    assert.equal(h.client.cursor, 1); assert.equal(h.image.src, old);
    assert.equal(h.URLs.active.size, 1); assert.equal(h.client.failures, 1);
    assert.equal(h.dot.dataset.state, 'reconnecting');
    await h.clock.advance(1000);
    assert.match(h.latest().url, /after=1/);
    h.latest().resolve(response(3)); await settle();
    assert.equal(h.client.cursor, 3); assert.notEqual(h.image.src, old);
    assert.ok(h.URLs.revoked.includes(old)); assert.equal(h.client.failures, 0);
    h.client.destroy(); assert.equal(h.URLs.active.size, 0);
});

test('empty replies never refresh image freshness; watchdog marks frozen source stale', async () => {
    const h = harness(); await initialFrame(h);
    for (let n = 0; n < 6; n++) {
        await h.clock.advance(2000);
        h.latest().resolve(response(1, 0, 'session-a', 204)); await settle();
    }
    assert.equal(h.dot.dataset.state, 'stale'); assert.equal(h.notice.hidden, false);
    assert.equal(h.client.cursor, 1); assert.equal(h.URLs.active.size, 1);
    h.client.destroy();
});

test('old frame returned successfully is never labelled live', async () => {
    const h = harness(); await initialFrame(h, 1, 20000);
    assert.equal(h.dot.dataset.state, 'stale'); h.client.destroy();
});

test('absolute fetch timeout includes a stalled response body and rejects late body', async () => {
    const h = harness(), body = deferred(); h.client.start();
    const first = h.latest(); first.resolve(response(1, 0, 'session-a', 200, {blob: () => body.promise})); await settle();
    await h.clock.advance(7999); assert.equal(h.requests.length, 1); assert.equal(first.aborted, false);
    await h.clock.advance(1); assert.equal(first.aborted, true); assert.equal(h.client.failures, 1);
    await h.clock.advance(1000); assert.equal(h.requests.length, 2);
    body.resolve({size: 10}); await settle(); assert.equal(h.client.cursor, 0);
    h.latest().resolve(response(2)); await settle(); assert.equal(h.client.cursor, 2);
    h.client.destroy();
});

test('decode timeout preserves previous frame and revokes abandoned image URLs', async () => {
    const h = harness(); await initialFrame(h); const old = h.image.src;
    const decode = deferred(); h.decodePlans.push(() => decode.promise);
    await h.clock.advance(30); h.latest().resolve(response(2)); await settle();
    assert.equal(h.URLs.active.size, 2); assert.equal(h.client.cursor, 1);
    await h.clock.advance(5000); assert.equal(h.URLs.active.size, 1); assert.equal(h.image.src, old);
    await h.clock.advance(1000); h.latest().resolve(response(3)); await settle();
    const current = h.image.src; decode.resolve(); await settle();
    assert.equal(h.client.cursor, 3); assert.equal(h.image.src, current);
    assert.ok(h.decoded.every(image => image.src === ''));
    h.client.destroy();
});

test('manual reconnect serializes requests and ignores an older late response', async () => {
    const h = harness(); h.client.start(); const obsolete = h.latest();
    h.button.emit('click'); await settle();
    assert.equal(obsolete.aborted, true); assert.equal(h.requests.length, 2);
    obsolete.resolve(response(99)); await settle(); assert.equal(h.client.cursor, 0);
    h.latest().resolve(response(2)); await settle();
    assert.equal(h.client.cursor, 2); assert.equal(h.maxActive(), 1);
    h.client.destroy();
});

test('offline and hidden tabs stop requests, resume immediately, and pagehide cleans resources', async () => {
    const h = harness(); await initialFrame(h);
    await h.clock.advance(30);
    h.win.navigator.onLine = false; h.win.emit('offline'); await settle();
    assert.equal(h.dot.dataset.state, 'offline'); const offlineCount = h.requests.length;
    await h.clock.advance(30000); assert.equal(h.requests.length, offlineCount);
    h.win.navigator.onLine = true; h.win.emit('online'); await settle();
    assert.equal(h.requests.length, offlineCount + 1);
    h.doc.hidden = true; h.doc.emit('visibilitychange'); await settle();
    const hiddenCount = h.requests.length;
    await h.clock.advance(30000); assert.equal(h.requests.length, hiddenCount);
    h.doc.hidden = false; h.doc.emit('visibilitychange'); await settle();
    assert.equal(h.requests.length, hiddenCount + 1);
    h.latest().resolve(response(2)); await settle(); assert.equal(h.dot.dataset.state, 'live');
    h.win.emit('pagehide'); await settle();
    assert.equal(h.URLs.active.size, 0); assert.equal(h.clock.pending.size, 0);
    h.win.emit('pageshow'); await settle(); assert.match(h.latest().url, /after=0/);
    assert.equal(h.maxActive(), 1); h.client.destroy();
});

test('server restart with empty initial state resynchronizes without hiding the last good image', async () => {
    const h = harness(); await initialFrame(h, 120); const old = h.image.src;
    await h.clock.advance(30); h.latest().resolve(response(0, null, 'session-b', 204)); await settle();
    assert.equal(h.client.cursor, 0); assert.equal(h.image.src, old);
    await h.clock.advance(250); assert.match(h.latest().url, /session=session-b/);
    h.latest().resolve(response(1, 0, 'session-b')); await settle();
    assert.equal(h.client.cursor, 1); assert.notEqual(h.image.src, old);
    h.client.destroy();
});

test('startup empty replies are waiting, never live', async () => {
    const h = harness(); h.client.start();
    h.latest().resolve(response(0, null, 'session-a', 204)); await settle();
    assert.equal(h.client.imageAge, null); assert.notEqual(h.dot.dataset.state, 'live');
    assert.match(h.state.textContent, /first camera image/); h.client.destroy();
});

test('failure backoff increases to 15 seconds and resets only on a valid response', async () => {
    const h = harness(); h.client.start();
    for (const expected of [1000, 2000, 4000, 8000, 15000, 15000]) {
        const count = h.requests.length;
        h.latest().reject(new Error('network unavailable')); await settle();
        await h.clock.advance(expected - 1); assert.equal(h.requests.length, count);
        await h.clock.advance(1); assert.equal(h.requests.length, count + 1);
    }
    h.latest().resolve(response(1)); await settle(); assert.equal(h.client.failures, 0);
    await h.clock.advance(30); const count = h.requests.length;
    h.latest().reject(new Error('drop')); await settle();
    await h.clock.advance(1000); assert.equal(h.requests.length, count + 1);
    h.client.destroy();
});

test('malformed metadata and HTTP errors do not advance cursor or reset failure count', async () => {
    const h = harness(); h.client.start();
    h.latest().resolve(response(1, 0, 'session-a', 500)); await settle();
    assert.equal(h.client.failures, 1);
    await h.clock.advance(1000);
    h.latest().resolve(response(1, 0, '', 200)); await settle();
    assert.equal(h.client.failures, 2); assert.equal(h.client.cursor, 0);
    await h.clock.advance(2000);
    h.latest().resolve(response(1, 0, 'session-a', 200, {blob: () => Promise.resolve({size: 0})})); await settle();
    assert.equal(h.client.failures, 3); assert.equal(h.URLs.active.size, 0);
    h.client.destroy();
});

test('slow body and decoding time count toward source age', async () => {
    const h = harness(), body = deferred(), decode = deferred();
    h.decodePlans.push(() => decode.promise); h.client.start();
    h.latest().resolve(response(1, 4000, 'session-a', 200, {blob: () => body.promise})); await settle();
    await h.clock.advance(6000); body.resolve({size: 10}); await settle();
    await h.clock.advance(1000); decode.resolve(); await settle();
    assert.equal(h.client.imageAge, 11000); assert.equal(h.dot.dataset.state, 'stale');
    h.client.destroy();
});

test('pagehide remains stopped through stray lifecycle events until pageshow', async () => {
    const h = harness(); await initialFrame(h);
    h.win.emit('pagehide'); await settle(); const count = h.requests.length;
    h.win.emit('online'); h.doc.emit('visibilitychange'); h.button.emit('click'); await settle();
    await h.clock.advance(20000);
    assert.equal(h.requests.length, count); assert.equal(h.clock.pending.size, 0);
    h.win.emit('pageshow'); await settle();
    assert.equal(h.requests.length, count + 1); h.client.destroy();
});

test('HTTP and malformed metadata errors abort unread bodies before retry', async () => {
    const h = harness(); h.client.start(); const first = h.latest();
    first.resolve(response(1, 0, 'session-a', 503)); await settle();
    assert.equal(first.aborted, true);
    await h.clock.advance(1000); const second = h.latest();
    second.resolve(response(1, 0, '', 200)); await settle();
    assert.equal(second.aborted, true);
    await h.clock.advance(2000);
    h.latest().resolve(response(1)); await settle();
    assert.equal(h.client.cursor, 1); assert.equal(h.maxActive(), 1);
    h.client.destroy();
});

test('recent healthy source metadata identifies processing stall separately from lost connection', async () => {
    const h = harness(); await initialFrame(h);
    await h.clock.advance(30);
    h.latest().resolve(response(1, 20000, 'session-a', 204)); await settle();
    assert.equal(h.dot.dataset.state, 'stale'); assert.match(h.notice.textContent, /Camera processing/);
    await h.clock.advance(250); h.latest().reject(new Error('connection lost')); await settle();
    assert.match(h.notice.textContent, /connection interrupted/);
    assert.doesNotMatch(h.notice.textContent, /Camera processing/); h.client.destroy();
});

test('network delays alone never claim camera processing has stalled', async () => {
    const h = harness(); await initialFrame(h, 1, 9000);
    await h.clock.advance(2100);
    assert.equal(h.dot.dataset.state, 'stale'); assert.match(h.notice.textContent, /connection is delayed/);
    assert.doesNotMatch(h.notice.textContent, /Camera processing/); h.client.destroy();
});

test('pane geometry contains the whole tile in portrait and landscape without losing edge pixels', () => {
    for (const [availableWidth, availableHeight] of [[390, 844], [1440, 900], [844, 390]]) {
        for (let index = 0; index < 16; index++) {
            const geometry = paneGeometry(1921, 1081, 4, 4, index, availableWidth, availableHeight);
            const {bounds, viewport, image, scale} = geometry;
            assert.ok(viewport.width <= availableWidth + 1e-9);
            assert.ok(viewport.height <= availableHeight + 1e-9);
            assert.ok(Math.abs(viewport.width - availableWidth) < 1e-9 || Math.abs(viewport.height - availableHeight) < 1e-9);
            assert.equal(image.left + bounds.left * scale, 0);
            assert.equal(image.top + bounds.top * scale, 0);
            assert.ok(Math.abs(viewport.width / viewport.height - bounds.width / bounds.height) < 1e-9);
        }
        const last = paneGeometry(1921, 1081, 4, 4, 15, availableWidth, availableHeight);
        assert.deepEqual(last.bounds, {left: 1440, top: 810, width: 481, height: 271});
        assert.ok(Math.abs(last.image.left + last.image.width - last.viewport.width) < 1e-9);
        assert.ok(Math.abs(last.image.top + last.image.height - last.viewport.height) < 1e-9);
    }
    assert.deepEqual(paneGeometry(1920, 1080, 4, 4, null, 390, 844).viewport, {width: 390, height: 219.375});
});

test('tile buttons zoom and return, resize contains the tile, and Escape respects the menu', async () => {
    const h = harness({withZoom: true}); h.client.start();
    h.latest().resolve(response(1, 0, 'session-a', 200, {grid: [4, 4]})); await settle();
    const zoom = h.client.zoom;
    assert.equal(zoom.buttons.length, 16);
    assert.equal(h.nodes['#preview-viewport'].style.height, '720px');
    zoom.buttons[10].emit('click');
    assert.equal(zoom.selected, 10); assert.equal(zoom.buttons.length, 1);
    assert.equal(zoom.buttons[0].attributes['aria-label'], 'Show all camera panes');
    assert.equal(h.image.style.left, '-2560px');
    assert.equal(h.image.style.top, '-1440px');
    assert.equal(h.nodes['#preview-zoom-label'].hidden, false);
    h.monitorSize.width = 390; h.monitorSize.height = 844; h.win.emit('resize');
    assert.equal(h.nodes['#preview-viewport'].style.width, '390px');
    assert.equal(h.nodes['#preview-viewport'].style.height, '219.375px');
    assert.equal(h.image.style.left, '-780px');
    h.doc.emit('keydown', {key: 'Escape', defaultPrevented: true});
    assert.equal(zoom.selected, 10);
    h.doc.emit('keydown', {key: 'Escape', preventDefault() {}});
    assert.equal(zoom.selected, null); assert.equal(zoom.buttons.length, 16);
    assert.equal(h.doc.activeElement, zoom.buttons[10]);
    zoom.buttons[2].emit('click'); zoom.buttons[0].emit('click');
    assert.equal(zoom.selected, null); assert.equal(h.doc.activeElement, zoom.buttons[2]);
    h.client.destroy();
});

test('decoded grid and dimensions stay atomic with displayed frames and survive reconnects', async () => {
    const h = harness({withZoom: true}); h.client.start();
    h.latest().resolve(response(1, 0, 'session-a', 200, {grid: [4, 4]})); await settle();
    const zoom = h.client.zoom; zoom.buttons[10].emit('click');
    const selectedButton = zoom.buttons[0], oldImage = h.image.src;
    await h.clock.advance(30);
    h.decodePlans.push(() => Promise.reject(new Error('bad JPEG')));
    h.latest().resolve(response(2, 0, 'session-a', 200, {grid: [2, 2]})); await settle();
    assert.equal(zoom.selected, 10); assert.equal(zoom.frame.rows, 4); assert.equal(h.image.src, oldImage);
    await h.clock.advance(1000);
    h.latest().resolve(response(0, null, 'session-b', 204, {grid: [2, 2]})); await settle();
    assert.equal(zoom.selected, 10); assert.equal(zoom.frame.rows, 4);
    await h.clock.advance(250);
    h.decodePlans.push(() => {
        h.decoded.at(-1).naturalWidth = 1280; h.decoded.at(-1).naturalHeight = 720;
        return Promise.resolve();
    });
    h.latest().resolve(response(1, 0, 'session-b', 200, {grid: [4, 4]})); await settle();
    assert.equal(zoom.selected, 10); assert.equal(zoom.frame.width, 1280);
    assert.equal(zoom.buttons[0], selectedButton); assert.notEqual(h.image.src, oldImage);
    assert.equal(h.image.style.left, '-2560px');
    h.button.emit('click'); await settle();
    h.latest().resolve(response(2, 0, 'session-b', 200, {grid: [4, 4]})); await settle();
    assert.equal(zoom.selected, 10); assert.equal(zoom.buttons[0], selectedButton);
    await h.clock.advance(30);
    h.latest().resolve(response(3, 0, 'session-b', 200, {grid: [2, 2]})); await settle();
    assert.equal(zoom.selected, null); assert.equal(zoom.buttons.length, 4);
    assert.equal(h.nodes['#preview-zoom-label'].hidden, true);
    assert.equal(h.maxActive(), 1); h.client.destroy();
});

test('missing grid metadata uses one pane, malformed grid never replaces the current image', async () => {
    const h = harness({withZoom: true}); await initialFrame(h);
    assert.deepEqual(h.client.zoom.frame, {width: 1920, height: 1080, rows: 1, columns: 1});
    assert.equal(h.client.zoom.buttons.length, 0);
    const old = h.image.src;
    for (const grid of [[0, 4], [4, -1], [1000, 1000], [1081, 1]]) {
        h.button.emit('click'); await settle();
        h.latest().resolve(response(2, 0, 'session-a', 200, {grid})); await settle();
        assert.equal(h.image.src, old); assert.equal(h.client.cursor, 1);
        assert.equal(h.client.zoom.frame.rows, 1);
    }
    h.client.destroy();
});
