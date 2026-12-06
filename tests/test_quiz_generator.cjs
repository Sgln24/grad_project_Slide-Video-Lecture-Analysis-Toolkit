const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '..', 'static', 'js', 'quiz-generator.js'), 'utf8')
    .replace(/^import .*;\r?$/gm, '').replace(/^export /gm, '');

class Element {
    constructor(tagName = 'div') {
        this.tagName = tagName;
        this.children = [];
        this.attributes = {};
        this.dataset = {};
        this.hidden = false;
        this.disabled = false;
        this.value = '';
        this._textContent = '';
    }

    set textContent(value) {
        this._textContent = String(value);
        this.children = [];
    }

    get textContent() {
        return this._textContent || this.children.map(child => child.textContent || '').join('');
    }

    setAttribute(name, value) { this.attributes[name] = value; }
    addEventListener(name, callback) { this[name] = callback; }
    append(...children) { this.children.push(...children); }
    appendChild(child) { this.children.push(child); }
    replaceChildren(...children) { this.children = children; }
    querySelectorAll() { return []; }
}

const ids = {};
for (const id of [
    'quizGeneratorForm', 'quizGenerateBtn', 'quizGeneratorStatus',
    'quizGeneratorResult', 'quizChapterOptions', 'quizChapterSummary',
    'quizQuestionCount', 'quizDifficulty', 'quizLanguage',
]) ids[id] = new Element(id);
ids.quizGeneratorForm.addEventListener = Element.prototype.addEventListener;
ids.quizGeneratorResult.replaceChildren = Element.prototype.replaceChildren;

const documentEvents = {};
const state = {
    currentVideoId: 'video',
    currentTranscript: [{start: 0, text: 'Lecture transcript'}],
    currentTranslationLanguage: 'en',
    videoChapters: [],
    videoScenes: [],
};
const quiz = {
    questions: [
        {
            question: 'First question?',
            timestamp_formatted: '00:01',
            timestamp_start: 1,
            source_type: 'transcript',
            options: [],
            correct_answer: 'First answer',
            explanation: 'First explanation.',
        },
        {
            question: 'Second question?',
            timestamp_formatted: '00:02',
            timestamp_start: 2,
            source_type: 'transcript',
            options: [],
            correct_answer: 'Second answer',
            explanation: 'Second explanation.',
        },
    ],
    difficulty: 'easy',
    language: 'en',
    provider: 'test',
    model: 'test-model',
};
const requests = [];
const context = vm.createContext({
    state,
    elements: {videoPlayer: {currentTime: 0}},
    document: {
        getElementById: id => ids[id],
        querySelectorAll: () => [],
        addEventListener(name, callback) { documentEvents[name] = callback; },
        createElement: tagName => new Element(tagName),
        createTextNode: text => ({textContent: text}),
    },
    fetch: async (url, options) => {
        requests.push({url, options});
        if (url === '/quiz/video') return {ok: true, json: async () => quiz};
        if (url === '/video_summary/video/load') {
            return {ok: true, json: async () => ({exists: true, summary: 'A short video summary.'})};
        }
        throw new Error(`Unexpected request: ${url}`);
    },
});

vm.runInContext(source, context);

(async () => {
    context.initQuizGenerator();
    await new Promise(resolve => setImmediate(resolve));
    await new Promise(resolve => setImmediate(resolve));

    const result = ids.quizGeneratorResult;
    assert.equal(result.children[2].className, 'quiz-generator-carousel');
    const carousel = result.children[2];
    const viewport = carousel.children[0];
    const controls = carousel.children[1];
    assert.equal(viewport.children.length, 3, 'The summary and every question are carousel slides');
    assert.equal(viewport.children[0].children[0].textContent, 'Video summary');
    assert.equal(viewport.children[0].children[1].textContent, 'A short video summary.');
    assert.equal(viewport.children[0].hidden, false);
    assert.equal(viewport.children[1].hidden, true);
    assert.equal(controls.children[0].disabled, true);
    assert.equal(controls.children[1].textContent, '1 of 3');
    assert.equal(requests[0].options.method, 'POST');
    assert.deepEqual(JSON.parse(requests[0].options.body).transcript, state.currentTranscript);

    controls.children[2].click();
    assert.equal(viewport.children[1].hidden, false, 'Next shows the first question');
    controls.children[2].click();
    assert.equal(viewport.children[2].hidden, false, 'Next reaches the final question');
    assert.equal(controls.children[2].disabled, true, 'Next is disabled on the final slide');
    controls.children[0].click();
    assert.equal(viewport.children[1].hidden, false, 'Previous returns to the preceding question');

    documentEvents.videoSummaryUpdated({detail: {videoId: 'video', summary: 'Updated summary.'}});
    const updatedSlides = result.children[2].children[0].children;
    assert.equal(updatedSlides[0].children[1].textContent, 'Updated summary.');
    console.log('PASS: quiz carousel navigation and saved video summary slide');
})().catch(error => { console.error(error); process.exitCode = 1; });
