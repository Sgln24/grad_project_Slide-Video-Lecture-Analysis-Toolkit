const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class Element {
    constructor() {
        this.listeners = {};
        this.dataset = {};
        this.value = '';
        this.textContent = '';
        this.disabled = false;
    }
    addEventListener(name, handler) {
        this.listeners[name] ||= [];
        this.listeners[name].push(handler);
    }
    async dispatch(name) {
        for (const handler of this.listeners[name] || []) await handler({target: this});
    }
}

const controls = new Map([
    ['transcriptionGlossaryTerms', new Element()],
    ['transcriptionGlossarySource', new Element()],
    ['transcriptionGlossaryStatus', new Element()],
    ['saveTranscriptionGlossaryBtn', new Element()],
    ['refreshTranscriptionGlossaryBtn', new Element()],
    ['regenerateTranscriptAction', new Element()],
]);
const requests = [];
const state = {currentVideoId: 'lecture-1'};
const errors = [];
const notifications = [];
const document = {getElementById: id => controls.get(id) || null};
const context = vm.createContext({
    document,
    state,
    window: {confirm: () => true},
    showError: message => errors.push(message),
    showNotification: message => notifications.push(message),
    fetch: async (url, options) => {
        requests.push({url, options});
        if (options.method === 'POST') {
            return {
                ok: true,
                json: async () => ({
                    terms: ['golden-section method', 'gradient descent'],
                    source: 'auto_ai',
                    message: 'Terms were suggested from slide OCR by AI.',
                }),
            };
        }
        return {
            ok: true,
            json: async () => ({
                terms: JSON.parse(options.body).terms,
                source: 'auto_ai_edited',
            }),
        };
    },
});
const source = fs.readFileSync(
    path.join(__dirname, '..', 'static', 'js', 'transcription-glossary.js'), 'utf8',
).replace(/^import .*;\r?$/gm, '').replace(/^export /gm, '');
vm.runInContext(source, context);

async function run() {
    context.initTranscriptionGlossary();
    await context.loadTranscriptionGlossary('lecture-1');
    const terms = controls.get('transcriptionGlossaryTerms');
    assert.equal(terms.value, 'golden-section method\ngradient descent');
    assert.equal(controls.get('transcriptionGlossarySource').textContent, 'Auto-AI');

    terms.value = 'golden-section method\ngradient descent\ngolden-section method';
    await terms.dispatch('input');
    await controls.get('saveTranscriptionGlossaryBtn').dispatch('click');
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(requests.length, 2);
    assert.deepEqual(JSON.parse(requests[1].options.body).terms, [
        'golden-section method', 'gradient descent',
    ]);
    assert.equal(terms.dataset.dirty, 'false');
    assert.equal(controls.get('transcriptionGlossarySource').textContent, 'Auto-AI · edited');
    await context.prepareTranscriptionGlossary('lecture-1');
    assert.equal(requests.length, 2, 'Saved suggestions are reused for the next transcription');
    assert.deepEqual(errors, []);
    assert.deepEqual(notifications, []);
    console.log('PASS: auto-AI glossary loading, editable terms, persisted corrections and reuse');
}

run().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
