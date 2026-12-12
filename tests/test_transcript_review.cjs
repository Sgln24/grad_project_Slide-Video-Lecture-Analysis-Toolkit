const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class Element {
    constructor(tag = 'div') {
        this.tagName = tag;
        this.children = [];
        this.listeners = {};
        this.attributes = {};
        this.dataset = {};
        this.classNames = new Set();
        this.classList = {
            add: name => this.classNames.add(name),
            remove: name => this.classNames.delete(name),
            contains: name => this.classNames.has(name),
            toggle: (name, force) => {
                if (force === undefined ? !this.classNames.has(name) : force) this.classNames.add(name);
                else this.classNames.delete(name);
            },
        };
        this.hidden = false;
        this.value = '';
        this.textContent = '';
    }
    set className(value) {
        this._className = String(value || '');
        this.classNames = new Set(this._className.split(/\s+/).filter(Boolean));
    }
    get className() { return this._className || ''; }
    set innerHTML(value) {
        if (value === '') this.children = [];
        this._innerHTML = value;
    }
    get innerHTML() { return this._innerHTML || ''; }
    append(...items) {
        for (const item of items) {
            item.parentElement = this;
            this.children.push(item);
        }
    }
    appendChild(item) { this.append(item); return item; }
    replaceWith(item) {
        const index = this.parentElement.children.indexOf(this);
        item.parentElement = this.parentElement;
        this.parentElement.children[index] = item;
    }
    addEventListener(name, handler) {
        this.listeners[name] ||= [];
        this.listeners[name].push(handler);
    }
    setAttribute(name, value) { this.attributes[name] = value; }
    closest() { return null; }
    querySelector() { return null; }
    querySelectorAll(selector) {
        if (selector === '.transcript-line') return this.children.filter(item => item.classList.contains('transcript-line'));
        return [];
    }
    focus() {}
    select() {}
    scrollIntoView() {}
    async dispatch(name, event = {}) {
        let result;
        for (const handler of this.listeners[name] || []) {
            result = await handler({target: this, stopPropagation() {}, preventDefault() {}, ...event});
        }
        return result;
    }
}

const controls = new Map();
const autoFixButton = new Element('button');
const acceptAllButton = new Element('button');
acceptAllButton.hidden = true;
const thresholdInput = new Element('input');
thresholdInput.value = '0.75';
const confidenceFilter = new Element('input');
confidenceFilter.checked = false;
const autoFixStatus = new Element();
const confidenceStatus = new Element();
const codeSwitchButton = new Element('button');
const codeSwitchStatus = new Element('span');
codeSwitchStatus.hidden = true;
const cleanedStatus = new Element();
const cleanedButton = new Element('button');
cleanedButton.textContent = 'Cleaned analysis view';
controls.set('transcriptAutoFixBtn', autoFixButton);
controls.set('acceptAllTranscriptFixesBtn', acceptAllButton);
controls.set('transcriptConfidenceThreshold', thresholdInput);
controls.set('transcriptLowConfidenceFilter', confidenceFilter);
controls.set('transcriptAutoFixStatus', autoFixStatus);
controls.set('transcriptConfidenceStatus', confidenceStatus);
controls.set('transcriptCodeSwitchBtn', codeSwitchButton);
controls.set('transcriptCodeSwitchStatus', codeSwitchStatus);
controls.set('cleanedTranscriptStatus', cleanedStatus);
controls.set('transcriptCleanedViewBtn', cleanedButton);
const transcriptContainer = new Element();
const player = {
    currentTime: 0,
    playCalls: 0,
    play() { this.playCalls++; return Promise.resolve(); },
};
const documentListeners = {};
const document = {
    getElementById: id => controls.get(id) || null,
    createElement: tag => new Element(tag),
    createTextNode: text => {
        const node = new Element('#text');
        node.textContent = text;
        return node;
    },
    addEventListener: (name, handler) => { documentListeners[name] = handler; },
    dispatchEvent: event => { documentListeners[event.type]?.(event); },
};
const transcript = [
    {
        text: ' Neural net.',
        start: 5,
        duration: 2,
        words: [
            {word: ' Neural', start: 5, end: 5.6, probability: 0.4},
            {word: ' net.', start: 5.6, end: 7, probability: 0.95},
        ],
    },
    {text: ' High confidence.', start: 8, duration: 1, confidence: 0.95},
    {
        text: ' Recieve it.',
        start: 10,
        duration: 1,
        words: [{word: ' Recieve', start: 10, end: 10.5, probability: 0.3}],
    },
];
let savedTranscript = transcript.map(item => ({
    ...item,
    ...(Array.isArray(item.words) ? {words: item.words.map(word => ({...word}))} : {}),
}));
let versionNumber = 1;
const state = {
    currentTranscript: transcript,
    currentVideoId: 'lecture_1',
    currentTranscriptSource: 'whisper',
    currentTranslationLanguage: null,
    currentTranscriptVersionId: 'version-1',
    videoChapters: [],
    showTimestamps: true,
};
const elements = {transcriptContainer, videoPlayer: player};
const errors = [];
const notifications = [];
let fetchCall = 0;
const context = vm.createContext({
    document,
    state,
    elements,
    outlineRanges: () => [],
    scrollWithinContainer() {},
    showError: message => errors.push(message),
    showNotification: message => notifications.push(message),
    CustomEvent: class { constructor(type, options) { this.type = type; this.detail = options?.detail; } },
    URLSearchParams,
    fetch: async (_url, options = {}) => {
        fetchCall++;
        if (_url.endsWith('/transcript/auto-fix')) {
            const suggestions = [];
            const reviewTranscript = state.currentTranscript;
            const hasScores = reviewTranscript.some(segment =>
                segment.words?.some(word => Number.isFinite(word.probability))
                || Number.isFinite(segment.confidence)
            );
            if (!hasScores) {
                suggestions.push({
                    segment_index: 0,
                    word_index: null,
                    original: reviewTranscript[0].text,
                    replacement: 'No scores available, reviewed.',
                    reason: 'Contextual review',
                    confidence: null,
                });
                return {ok: true, json: async () => ({suggestions})};
            }
            savedTranscript.forEach((segment, segmentIndex) => {
                (segment.words || []).forEach((word, wordIndex) => {
                    if (word.probability < 0.75) {
                        const original = String(word.word).trim();
                        suggestions.push({
                            segment_index: segmentIndex,
                            word_index: wordIndex,
                            original,
                            replacement: original === 'Neuron' ? 'Natural' : 'Receive',
                            reason: 'Academic terminology and spelling context',
                            confidence: word.probability,
                        });
                    }
                });
            });
            return {ok: true, json: async () => ({suggestions})};
        }
        if (_url.endsWith('/transcript/normalize-code-switching')) {
            return {
                ok: false,
                status: 404,
                json: async () => ({detail: 'Not Found'}),
            };
        }
        if (_url.includes('/cleaned_transcript/lecture_1?')) {
            return {
                ok: true,
                status: 200,
                json: async () => ({
                    success: true,
                    transcript: [{
                        text: 'بنشوف gradient descent وبعدين example caveat.',
                        start: 30,
                        duration: 4,
                    }],
                    code_switching: {
                        active: true,
                        status: 'offline',
                        provider: 'deterministic',
                        message: 'Deterministic Arabic-English technical term normalization.',
                    },
                }),
            };
        }
        if (!options.method) {
            return {ok: true, json: async () => ({content: savedTranscript, revision: 'r1'})};
        }
        const body = JSON.parse(options.body);
        savedTranscript = body.edits.map((edit, index) => ({
            ...savedTranscript[index],
            text: edit.text,
            ...(Array.isArray(edit.words) ? {words: edit.words} : {}),
        }));
        versionNumber++;
        return {
            ok: true,
            json: async () => ({
                content: savedTranscript,
                version: {kind: 'transcript', source: 'whisper', id: `version-${versionNumber}`},
            }),
        };
    },
});
const source = fs.readFileSync(
    path.join(__dirname, '..', 'static', 'js', 'transcript.js'), 'utf8'
).replace(/^import .+;$/gm, '').replace(/^export /gm, '');
vm.runInContext(source, context);

async function run() {
    context.updateTranscriptDisplay();
    const line = transcriptContainer.children[0];
    assert.equal(line.classList.contains('low-confidence'), true);
    const text = line.children.find(child => child.classList.contains('transcript-text'));
    const wordNode = text.children[0];
    assert.equal(wordNode.classList.contains('low-confidence'), true);
    await wordNode.dispatch('click');
    assert.equal(player.currentTime, 5, 'Clicking a word seeks to its exact start');
    assert.equal(player.playCalls, 1, 'Clicking a word starts playback');

    await wordNode.dispatch('dblclick');
    const edit = text.children[0];
    const save = edit.children.find(child => child.tagName === 'button' && child.textContent === 'Save');
    const input = edit.children.find(child => child.tagName === 'input');
    input.value = 'Neuron';
    await save.dispatch('click');
    assert.equal(fetchCall, 2, 'Word correction reads a revision then persists it');
    assert.equal(state.currentTranscript[0].words[0].word, ' Neuron');
    assert.equal(state.currentTranscript[0].words[0].start, 5);
    assert.equal(state.currentTranscriptVersionId, 'version-2');
    assert.equal(notifications.length, 1);
    assert.deepEqual(errors, []);

    await autoFixButton.dispatch('click');
    await new Promise(resolve => setTimeout(resolve, 0));
    assert.equal(autoFixStatus.textContent.includes('2 suggestions ready'), true);
    assert.equal(acceptAllButton.hidden, false);
    const suggestionLine = transcriptContainer.children[0];
    const suggestionNode = suggestionLine.children.find(child => child.classList.contains('transcript-text'))
        .children.find(child => child.classList.contains('transcript-ai-suggestion'));
    assert.equal(suggestionNode.children[0].textContent, 'AI-Suggested');
    assert.equal(suggestionNode.children[1].textContent, 'Neuron → Natural');
    const otherSuggestion = transcriptContainer.children[2].children
        .find(child => child.classList.contains('transcript-text')).children
        .find(child => child.classList.contains('transcript-ai-suggestion'));
    const reject = otherSuggestion.children.find(child => child.textContent === 'Reject');
    await reject.dispatch('click');
    const rejectedProposal = transcriptContainer.children[2].children
        .find(child => child.classList.contains('transcript-text')).children
        .find(child => child.classList.contains('transcript-ai-suggestion'));
    assert.equal(rejectedProposal.children.at(-1).textContent, 'Rejected');

    await acceptAllButton.dispatch('click');
    await new Promise(resolve => setTimeout(resolve, 0));
    assert.equal(state.currentTranscript[0].words[0].word, ' Natural');
    assert.equal(state.currentTranscript[2].words[0].word, ' Recieve');
    assert.equal(state.currentTranscriptVersionId, 'version-3');
    assert.equal(savedTranscript[0].text, 'Natural net.');
    assert.equal(savedTranscript[2].text, ' Recieve it.');

    state.currentTranscript = [{text: 'No scores available.', start: 20}];
    context.updateTranscriptDisplay();
    assert.equal(confidenceStatus.textContent.includes('Use Auto-Fix'), true);
    assert.equal(transcriptContainer.children[0].classList.contains('low-confidence'), false);
    await autoFixButton.dispatch('click');
    await new Promise(resolve => setTimeout(resolve, 0));
    const contextualSuggestion = transcriptContainer.children[0].children
        .find(child => child.classList.contains('transcript-text')).children
        .find(child => child.classList.contains('transcript-ai-suggestion'));
    assert.equal(contextualSuggestion.children[0].textContent, 'AI-Suggested');

    context.loadTranscript([{
        text: 'يعني جريديانت ديسنت.',
        start: 30,
        duration: 4,
    }]);
    await codeSwitchButton.dispatch('click');
    await new Promise(resolve => setTimeout(resolve, 0));
    assert.equal(codeSwitchButton.attributes['aria-pressed'], 'true');
    assert.equal(codeSwitchStatus.hidden, false);
    assert.equal(codeSwitchStatus.textContent.includes('offline fallback'), true);
    assert.equal(errors.some(message => message.includes('Code-switch normalization could not complete')), false);
    const normalizedLine = transcriptContainer.children[0];
    const normalizedText = normalizedLine.children.find(child => child.classList.contains('transcript-text'));
    assert.equal(normalizedText.attributes.dir, 'auto');
    const englishRuns = normalizedText.children.filter(child => child.tagName === 'bdi');
    assert.equal(englishRuns.length > 0, true);
    assert.equal(englishRuns[0].attributes.dir, 'ltr');
    const playCount = player.playCalls;
    await normalizedLine.dispatch('click', {target: normalizedLine});
    assert.equal(player.currentTime, 30, 'Normalized segment retains click-to-seek timing');
    assert.equal(player.playCalls, playCount + 1);
    console.log('PASS: confidence review, contextual correction, AR/EN normalization, bidi rendering and seek');
}

run().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
