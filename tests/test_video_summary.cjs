const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '..', 'static', 'js', 'video-summary.js'), 'utf8')
    .replace(/^import .*;\r?$/gm, '').replace(/^export /gm, '');
const ids = {};
for (const id of [
    'generateVideoSummaryBtn', 'generateVideoSummaryTabBtn', 'videoSummaryNavBtn',
    'generateSummaryVideoBtn', 'videoSummaryText', 'videoSummaryStatus',
    'videoSummaryPanel', 'videoSummaryPreview', 'downloadSummaryVideoLink',
    'generateAiSummaryVideoBtn', 'aiSummaryExternalConsent', 'aiSummaryResult',
    'aiSummaryTitle', 'aiSummaryPreview', 'downloadAiSummaryVideoLink',
    'downloadAiSummaryManifest', 'aiSummaryManifestPanel', 'aiSummarySlideList',
]) {
    ids[id] = {
        textContent: '', children: [],
        addEventListener(name, callback) { this[name] = callback; },
        appendChild(child) { this.children.push(child); },
        replaceChildren() { this.children = []; },
        removeAttribute() {},
    };
}
ids.videoSummaryPreview.pause = () => {};
ids.videoSummaryPreview.removeAttribute = () => {};
ids.videoSummaryPreview.load = () => {};
ids.downloadSummaryVideoLink.removeAttribute = () => {};
ids.aiSummaryExternalConsent.checked = false;
ids.aiSummaryPreview.pause = () => {};
ids.aiSummaryPreview.load = () => {};
ids.aiSummaryPreview.play = () => Promise.resolve();
ids.aiSummaryPreview.addEventListener = function (name, callback) { this[name] = callback; };
ids.aiSummarySlideList.replaceChildren = function () { this.children = []; };
const events = {};
let summaryTabSelected = false;
let updatedSummary;
events.videoSummaryUpdated = event => { updatedSummary = event.detail; };
ids.videoSummaryNavBtn.click = () => { summaryTabSelected = true; };
class CustomEvent {
    constructor(type, options = {}) { this.type = type; this.detail = options.detail; }
}
const state = {currentVideoId: 'video', currentTranslationLanguage: 'en',
    currentTranscript: [{start: 0, text: 'First'}, {start: 1000, text: 'Last'}]};
const requests = [];
let deferred;
let fail = false;
let saved = true;
let loadFailed = false;
let aiStatus = false;
const context = vm.createContext({
    startProcessButton: require('./process_button_stub.cjs'),
    state, elements: {summaryModel: {value: 'groq:test'}}, startElapsedTimer: () => () => {},
    setTimeout: callback => { callback(); return 0; },
    document: {
        getElementById: id => ids[id],
        addEventListener(name, callback) { events[name] = callback; },
        dispatchEvent(event) { events[event.type]?.(event); },
        createElement(tagName) {
            return {
                tagName, children: [],
                addEventListener(name, callback) { this[name] = callback; },
                appendChild(child) { this.children.push(child); },
            };
        },
    },
    CustomEvent,
    fetch: async (url, options) => {
        requests.push({url, data: options && options.body ? JSON.parse(options.body) : null});
        if (url.endsWith('/generate-ai-slides-summary')) {
            return {ok: true, json: async () => ({
                success: true, status_url: '/ai-status',
                video_url: '/static/exports/summary.mp4',
                manifest_url: '/static/exports/manifest.json',
            })};
        }
        if (url === '/ai-status') {
            aiStatus = true;
            return {ok: true, json: async () => ({
                state: 'SUCCESS',
                video_url: '/static/exports/summary.mp4',
                manifest_url: '/static/exports/manifest.json',
                manifest: {
                    title: 'AI lecture recap', duration_seconds: 7,
                    slides: [{
                        index: 0, title: 'Main idea', start_seconds: 0, end_seconds: 7,
                        slide_image_url: '/static/slide.png', narration_script: 'The main idea.',
                    }],
                },
            })};
        }
        if (url.endsWith('/load')) return {ok: !loadFailed, json: async () =>
            loadFailed ? {detail: 'Could not load saved summary'} : {exists: saved, summary: saved ? 'Saved paragraph.' : ''}};
        if (deferred) await new Promise(resolve => { deferred.resolve = resolve; });
        return {ok: !fail, json: async () => fail ? {detail: 'Provider busy'} :
            {success: true, summary: 'The opening and ending together in one short paragraph.'}};
    },
});
vm.runInContext(source, context);
const tick = () => new Promise(resolve => setImmediate(resolve));
context.initVideoSummary();
(async () => {
    await tick();
    assert.equal(ids.videoSummaryText.textContent, 'Saved paragraph.');
    assert.equal(ids.videoSummaryPanel.hidden, false);
    assert.equal(ids.videoSummaryPanel.open, true, 'Saved summaries open in the dedicated summary tab');
    assert.equal(ids.videoSummaryStatus.hidden, true, 'No redundant saved-summary status');
    assert.equal(ids.generateVideoSummaryTabBtn.disabled, false);
    await ids.generateVideoSummaryTabBtn.click();
    assert.equal(summaryTabSelected, true, 'Starting summary generation opens its dedicated tab');
    assert.equal(requests[1].data.transcript.length, 2, 'Whole transcript is sent, including ending');
    assert.equal(requests[1].data.transcript_language, 'en');
    assert.equal(requests[1].data.model, 'groq:test');
    assert.match(ids.videoSummaryText.textContent, /opening and ending/);
    assert.equal(updatedSummary.videoId, 'video');
    assert.equal(updatedSummary.summary, 'The opening and ending together in one short paragraph.');
    assert.equal(ids.videoSummaryPanel.open, true, 'Show the summary when generation was explicitly requested');
    assert.equal(ids.videoSummaryStatus.hidden, true);
    assert.equal(ids.generateVideoSummaryBtn.textContent, 'Generate summary');
    assert.equal(ids.generateVideoSummaryTabBtn.disabled, false);
    const count = requests.length;
    state.currentTranscript[0].speaker_name = 'Alex';
    events.transcriptUpdated();
    await tick();
    assert.equal(requests.length, count, 'Speaker renaming does not hide or reload the same text summary');
    fail = true;
    await ids.generateVideoSummaryBtn.click();
    assert.match(ids.videoSummaryStatus.textContent, /Provider busy/);
    assert.equal(ids.videoSummaryStatus.hidden, false, 'Errors remain visible outside the disclosure');
    assert.match(ids.videoSummaryText.textContent, /opening and ending/, 'Failure preserves prior paragraph');
    fail = false;
    deferred = {};
    const generating = ids.generateVideoSummaryBtn.click();
    assert.equal(ids.generateVideoSummaryBtn.disabled, true);
    assert.equal(ids.generateVideoSummaryTabBtn.disabled, true);
    state.currentVideoId = 'other';
    events.videoSelectionChanged();
    await tick();
    assert.equal(ids.videoSummaryText.textContent, 'Saved paragraph.');
    assert.equal(ids.generateVideoSummaryBtn.disabled, true, 'An old generation cannot spawn duplicates after switching');
    assert.equal(ids.generateVideoSummaryTabBtn.disabled, true);
    deferred.resolve();
    await generating;
    assert.equal(ids.videoSummaryText.textContent, 'Saved paragraph.', 'Late generation cannot overwrite another video');
    assert.equal(ids.generateVideoSummaryBtn.disabled, false);
    assert.equal(ids.generateVideoSummaryTabBtn.disabled, false);
    state.currentVideoId = null;
    events.videoSelectionChanged();
    await tick();
    assert.equal(ids.videoSummaryText.textContent, '');
    assert.equal(ids.generateVideoSummaryBtn.disabled, true);
    assert.equal(ids.generateVideoSummaryTabBtn.disabled, true);
    assert.equal(ids.videoSummaryPanel.hidden, true, 'No empty summary card');
    assert.equal(ids.videoSummaryStatus.hidden, true, 'No empty-state instruction above chapters');
    saved = false;
    state.currentVideoId = 'no-summary';
    events.videoSelectionChanged();
    await tick();
    assert.equal(ids.videoSummaryPanel.hidden, true, 'An open transcript without a summary still has no summary card');
    assert.equal(ids.videoSummaryStatus.hidden, true);
    assert.equal(ids.generateVideoSummaryBtn.disabled, false, 'Generation remains available in Chapter actions');
    assert.equal(ids.generateVideoSummaryTabBtn.disabled, false);
    loadFailed = true;
    state.currentVideoId = 'load-error';
    events.videoSelectionChanged();
    await tick();
    assert.equal(ids.videoSummaryPanel.hidden, true);
    assert.equal(ids.videoSummaryStatus.hidden, false);
    assert.match(ids.videoSummaryStatus.textContent, /Could not load saved summary/);

    state.videoChapters = [{title: 'Chapter one', summary: 'The chapter summary.'}];
    events.chaptersUpdated();
    await tick();
    assert.equal(ids.generateAiSummaryVideoBtn.disabled, true, 'External processing requires explicit consent');
    ids.aiSummaryExternalConsent.checked = true;
    ids.aiSummaryExternalConsent.change();
    assert.equal(ids.generateAiSummaryVideoBtn.disabled, false);
    await ids.generateAiSummaryVideoBtn.click();
    const aiRequest = requests.find(request => request.url.endsWith('/generate-ai-slides-summary'));
    assert.equal(aiRequest.data.external_processing_consent, true);
    assert.equal(aiRequest.data.chapters[0].summary, 'The chapter summary.');
    assert.equal(aiStatus, true);
    assert.equal(ids.aiSummaryResult.hidden, false);
    assert.equal(ids.aiSummaryTitle.textContent, 'AI lecture recap');
    assert.equal(ids.downloadAiSummaryVideoLink.hidden, false);
    assert.equal(ids.aiSummarySlideList.children.length, 1, 'The returned manifest is interactive in the UI');
    console.log('PASS: saved summary, transcript handling, failures, consent, AI task polling and interactive slides');
})().catch(error => { console.error(error); process.exitCode = 1; });
