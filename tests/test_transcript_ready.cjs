const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function node() {
    return {
        hidden: true, checked: false, value: '', dataset: {}, listeners: {},
        addEventListener(name, callback) { this.listeners[name] = callback; },
    };
}
const preference = node(), detect = { disabled: false };
const nodes = { transcriptReadyAction: preference, detectScenesBtn: detect };
const listeners = {};
const doc = {
    getElementById: id => nodes[id],
    addEventListener: (name, callback) => { listeners[name] = callback; },
};
const values = new Map(), storage = {
    getItem: key => values.get(key),
    setItem: (key, value) => values.set(key, value),
};
values.set('lectureseek-transcript-ready-action', 'ask');
const timers = [];
const state = { currentVideoId: 'video', currentTranscriptSource: 'whisper',
    currentTranscript: [{ start: 0, text: 'First transcript' }], videoChapters: [], videoScenes: [] };
const calls = [], notices = [];
const context = vm.createContext({ setTimeout: callback => timers.push(callback) });
const source = fs.readFileSync(path.join(__dirname, '..', 'static', 'js', 'transcript-ready.js'), 'utf8')
    .replace(/^export /gm, '');
vm.runInContext(source, context);
context.initTranscriptReady({ state, doc, storage,
    chapters: async () => { calls.push('chapters'); },
    slides: async () => { calls.push('slides'); },
    notify: message => notices.push(message),
});
const ready = () => {
    listeners.newTranscriptReady({ detail: { videoId: state.currentVideoId } });
    while (timers.length) timers.shift()();
};
(async () => {
    assert.equal(preference.value, 'chapters', 'New transcripts default to automatic chapter generation');
    ready();
    await Promise.resolve();
    assert.deepEqual(calls, ['chapters'], 'Transcript readiness starts chapter creation automatically');
    ready();
    assert.equal(calls.length, 1, 'Duplicate ready notifications do not rerun processing');

    state.currentTranscript = [{ start: 0, text: 'Another new transcript' }];
    preference.value = 'both';
    preference.listeners.change();
    ready();
    await Promise.resolve();
    assert.deepEqual(calls.slice(-2), ['chapters', 'slides'], 'Both remains configurable in Settings');

    state.currentTranscript = [{ start: 0, text: 'With existing results' }];
    state.videoChapters = [{}];
    state.videoScenes = [{}];
    ready();
    assert.equal(calls.length, 3, 'Automatic processing never overwrites existing results');
    state.videoChapters = state.videoScenes = [];

    preference.value = 'none';
    preference.listeners.change();
    state.currentTranscript = [{ start: 0, text: 'Manual choice' }];
    ready();
    assert.equal(calls.length, 3, 'Manual processing can be selected in Settings');

    state.currentTranscript = [{ start: 0, text: 'Switching projects' }];
    listeners.newTranscriptReady({ detail: { videoId: state.currentVideoId } });
    state.currentVideoId = 'other';
    while (timers.length) timers.shift()();
    assert.equal(calls.length, 3, 'A stale transcript event cannot process another project');
    preference.value = 'slides';
    preference.listeners.change();
    state.currentTranscript = [{ start: 0, text: 'Busy' }];
    state.currentVideoId = 'video';
    ready();
    await Promise.resolve();
    assert.equal(calls.at(-1), 'slides');
    state.summaryGenerationInProgress = true;
    preference.value = 'chapters';
    preference.listeners.change();
    state.currentTranscript = [{ start: 0, text: 'Busy chapter run' }];
    ready();
    assert(/already running/.test(notices.at(-1)));
    assert.equal(calls.length, 4);

    const template = fs.readFileSync(path.join(__dirname, '..', 'templates', 'index.html'), 'utf8');
    assert(template.includes('id="transcriptReadyAction"'), 'Settings can reset a remembered choice');
    assert.match(template, /value="chapters">Automatically generate chapters/);
    assert(!template.includes('transcriptReadyPrompt'), 'Chapter generation starts without a prompt');
    console.log('PASS: automatic chapters on transcript readiness, configurable actions and deduplication');
})().catch(error => { console.error(error); process.exitCode = 1; });
