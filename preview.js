/* Latest-frame preview: bounded reads, decode-before-display, no page reloads. */
(function (root, factory) {
    const api = factory();
    if (typeof module === 'object' && module.exports) module.exports = api;
    else {
        root.PreviewClient = api.PreviewClient;
        const boot = () => {
            const image = document.querySelector('img.stream');
            if (image) {
                const client = new api.PreviewClient({image});
                root.cameraPreview = client;
                client.start();
            }
        };
        if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot, {once: true});
        else boot();
    }
})(typeof window !== 'undefined' ? window : globalThis, function () {
    'use strict';
    const abortError = () => Object.assign(new Error('Preview request cancelled'), {name: 'AbortError'});
    function abortable(promise, signal) {
        if (signal.aborted) return Promise.reject(abortError());
        return new Promise((resolve, reject) => {
            const abort = () => { cleanup(); reject(abortError()); };
            const cleanup = () => signal.removeEventListener('abort', abort);
            signal.addEventListener('abort', abort, {once: true});
            Promise.resolve(promise).then(value => { cleanup(); resolve(value); }, error => { cleanup(); reject(error); });
        });
    }
    function integerHeader(headers, name, optional = false) {
        const text = headers.get(name);
        if (optional && text === null) return null;
        if (!/^\d+$/.test(text || '')) throw new Error('Invalid preview metadata');
        const value = Number(text);
        if (!Number.isSafeInteger(value)) throw new Error('Invalid preview metadata');
        return value;
    }
    function metadata(response) {
        const session = response.headers.get('X-Preview-Session');
        if (!/^[a-zA-Z0-9-]{1,128}$/.test(session || '')) throw new Error('Missing preview session');
        const id = integerHeader(response.headers, 'X-Frame-Id');
        const age = integerHeader(response.headers, 'X-Frame-Age-Ms', id === 0);
        if (response.status === 200 && (id === 0 || age === null)) throw new Error('Missing preview frame');
        return {session, id, age};
    }

    class PreviewClient {
        constructor(options = {}) {
            this.window = options.window || window;
            this.document = options.document || this.window.document;
            this.image = options.image || this.document.querySelector('img.stream');
            this.stateNode = options.stateNode || this.document.querySelector('#preview-state');
            this.notice = options.notice || this.document.querySelector('#preview-notice');
            this.button = options.button || this.document.querySelector('#preview-reconnect');
            this.dot = options.dot || this.document.querySelector('.live-dot');
            this.fetch = options.fetch || this.window.fetch.bind(this.window);
            this.Image = options.Image || this.window.Image;
            this.URL = options.URL || this.window.URL;
            this.AbortController = options.AbortController || this.window.AbortController;
            this.now = options.now || (() => this.window.performance.now());
            this.random = options.random || Math.random;
            this.timers = options.timers || this.window;
            this.endpoint = options.endpoint || '/preview-frame';
            this.fetchTimeout = options.fetchTimeout || 8000;
            this.decodeTimeout = options.decodeTimeout || 5000;
            this.staleAfter = options.staleAfter || 10000;
            this.generation = 0;
            this.cursor = 0;
            this.session = '';
            this.currentURL = null;
            this.imageAge = null;
            this.ageObservedAt = 0;
            this.sourceObservation = null;
            this.failures = 0;
            this.transport = 'connecting';
            this.started = false;
            this.wanted = false;
            this.task = null;
            this.controller = null;
            this.watchdog = null;
            this.waitCancel = null;
            this.listeners = [];
            this._listen(this.document, 'visibilitychange', () => this._resume());
            this._listen(this.window, 'online', () => this._resume());
            this._listen(this.window, 'offline', () => this._resume());
            this._listen(this.window, 'pageshow', () => this.start());
            this._listen(this.window, 'pagehide', () => this.stop());
            if (this.button) this._listen(this.button, 'click', () => this._resume());
        }
        _listen(target, event, handler) {
            target.addEventListener(event, handler);
            this.listeners.push(() => target.removeEventListener(event, handler));
        }
        _available() { return !this.document.hidden && this.window.navigator.onLine !== false; }
        start() {
            this.started = true;
            if (this.watchdog === null) this.watchdog = this.timers.setInterval(() => this._render(), 1000);
            this._resume();
        }
        _resume() {
            this.generation++;
            this.wanted = this.started && this._available();
            if (this.controller) this.controller.abort();
            if (this.waitCancel) this.waitCancel();
            if (this.wanted) this.transport = 'connecting';
            this._render();
            this._pump();
        }
        stop() {
            this.started = false;
            this.wanted = false;
            this.generation++;
            if (this.controller) this.controller.abort();
            if (this.waitCancel) this.waitCancel();
            if (this.watchdog !== null) this.timers.clearInterval(this.watchdog);
            this.watchdog = null;
            if (this.currentURL) this.URL.revokeObjectURL(this.currentURL);
            this.currentURL = null;
            this.imageAge = null;
            this.sourceObservation = null;
            this.session = '';
            this.cursor = 0;
            this.image.removeAttribute('src');
        }
        destroy() { this.stop(); this.listeners.forEach(remove => remove()); this.listeners = []; }
        _valid(generation) { return this.wanted && generation === this.generation; }
        _pump() {
            if (this.task || !this.wanted) return;
            const generation = this.generation;
            this.task = this._loop(generation).finally(() => {
                this.task = null;
                if (this.wanted) this._pump();
            });
        }
        _wait(ms) {
            return new Promise(resolve => {
                const finish = () => { this.timers.clearTimeout(timer); this.waitCancel = null; resolve(); };
                const timer = this.timers.setTimeout(finish, ms);
                this.waitCancel = finish;
            });
        }
        async _loop(generation) {
            while (this._valid(generation)) {
                const began = this.now();
                try {
                    const changed = await this._frame(generation);
                    if (!this._valid(generation)) break;
                    this.failures = 0;
                    this.transport = changed ? 'ready' : 'waiting';
                    this._render();
                    // The server long-polls, but cap request rate if an intermediary
                    // returns an immediate empty response repeatedly.
                    const minimum = changed ? 30 : 250;
                    if (this.now() - began < minimum) await this._wait(minimum - (this.now() - began));
                } catch (_) {
                    if (!this._valid(generation)) break;
                    this.failures++;
                    this.transport = 'reconnecting';
                    this._render();
                    const delay = Math.min(15000, 1000 * 2 ** Math.min(this.failures - 1, 4) * (0.8 + 0.4 * this.random()));
                    await this._wait(delay);
                }
            }
        }
        async _frame(generation) {
            const controller = new this.AbortController();
            this.controller = controller;
            let timer = this.timers.setTimeout(() => controller.abort(), this.fetchTimeout);
            let candidateURL = null;
            let decoded = null;
            try {
                const query = new URLSearchParams({after: String(this.cursor), session: this.session});
                const response = await abortable(this.fetch(`${this.endpoint}?${query}`, {
                    signal: controller.signal, cache: 'no-store', credentials: 'same-origin'
                }), controller.signal);
                if (!this._valid(generation)) throw abortError();
                if (response.status !== 200 && response.status !== 204) throw new Error('Preview unavailable');
                const meta = metadata(response);
                const receivedAt = this.now();
                if (response.status === 204) {
                    this.sourceObservation = {age: meta.age, at: receivedAt};
                    if (meta.session !== this.session) {
                        // New server process: request its first frame, but keep
                        // the old displayed image and its advancing age.
                        this.session = meta.session;
                        this.cursor = 0;
                    } else if (this.imageAge !== null && meta.id === this.cursor && meta.age !== null) {
                        this.imageAge = Math.max(this.imageAge + this.now() - this.ageObservedAt, meta.age);
                        this.ageObservedAt = this.now();
                    }
                    return false;
                }
                const type = (response.headers.get('Content-Type') || '').split(';')[0].trim().toLowerCase();
                if (type !== 'image/jpeg') throw new Error('Invalid preview image');
                if (meta.session === this.session && meta.id <= this.cursor) throw new Error('Repeated preview image');
                const blob = await abortable(response.blob(), controller.signal);
                if (!this._valid(generation) || controller.signal.aborted) throw abortError();
                if (!blob || !blob.size) throw new Error('Empty preview image');
                this.timers.clearTimeout(timer);
                timer = this.timers.setTimeout(() => controller.abort(), this.decodeTimeout);
                candidateURL = this.URL.createObjectURL(blob);
                decoded = new this.Image();
                let decoding;
                if (typeof decoded.decode === 'function') {
                    decoded.src = candidateURL;
                    decoding = decoded.decode();
                } else {
                    decoding = new Promise((resolve, reject) => {
                        decoded.onload = resolve;
                        decoded.onerror = () => reject(new Error('Invalid preview image'));
                        decoded.src = candidateURL;
                    });
                }
                await abortable(decoding, controller.signal);
                if (!this._valid(generation) || controller.signal.aborted) throw abortError();
                if (!decoded.naturalWidth || !decoded.naturalHeight) throw new Error('Invalid preview image');
                const previousURL = this.currentURL;
                this.image.src = candidateURL;
                this.currentURL = candidateURL;
                candidateURL = null;
                this.session = meta.session;
                this.cursor = meta.id;
                this.imageAge = meta.age + this.now() - receivedAt;
                this.ageObservedAt = this.now();
                this.sourceObservation = {age: meta.age, at: receivedAt};
                if (previousURL) this.URL.revokeObjectURL(previousURL);
                return true;
            } finally {
                // Also cancel unread bodies after HTTP/header validation failures.
                controller.abort();
                this.timers.clearTimeout(timer);
                if (decoded) { decoded.onload = decoded.onerror = null; decoded.src = ''; }
                if (candidateURL) this.URL.revokeObjectURL(candidateURL);
                if (this.controller === controller) this.controller = null;
            }
        }
        _render() {
            const age = this.imageAge === null ? null : this.imageAge + Math.max(0, this.now() - this.ageObservedAt);
            let state, text;
            if (this.window.navigator.onLine === false) {
                state = 'offline'; text = 'You are offline. The preview will reconnect automatically.';
            } else if (this.document.hidden) {
                state = 'paused'; text = 'Preview paused while this tab is hidden.';
            } else if (this.transport === 'reconnecting') {
                state = 'reconnecting'; text = 'Preview connection interrupted. Reconnecting automatically…';
            } else if (age !== null && age > this.staleAfter) {
                state = 'stale';
                const observed = this.sourceObservation;
                const sourceStalled = this.transport !== 'connecting' && observed && observed.age !== null
                    && observed.age > this.staleAfter && this.now() - observed.at <= 5000;
                text = sourceStalled
                    ? 'Camera processing is not producing new preview frames. Waiting for recovery…'
                    : 'Preview connection is delayed. Waiting for a fresh image…';
            } else if (age === null) {
                state = 'connecting'; text = this.transport === 'waiting' ? 'Waiting for the first camera image…' : 'Connecting to the camera preview…';
            } else if (this.transport === 'connecting') {
                state = 'connecting'; text = 'Reconnecting to the camera preview…';
            } else {
                state = 'live'; text = 'Live preview — updating.';
            }
            if (this.stateNode && this.stateNode.textContent !== text) this.stateNode.textContent = text;
            if (this.notice) {
                if (this.notice.textContent !== text) this.notice.textContent = text;
                this.notice.hidden = state === 'live' || state === 'paused';
                this.notice.dataset.state = state;
            }
            if (this.dot) this.dot.dataset.state = state;
        }
    }
    return {PreviewClient};
});
