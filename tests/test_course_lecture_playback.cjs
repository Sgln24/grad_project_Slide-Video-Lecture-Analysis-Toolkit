const assert = require('node:assert/strict');

class FakeElement {
    constructor(tagName) {
        this.tagName = tagName.toLowerCase();
        this.children = [];
        this.listeners = new Map();
        this.attributes = {};
        this.textContent = '';
        this.type = '';
        this.value = '';
        this.disabled = false;
    }

    append(...children) { this.children.push(...children); }
    appendChild(child) { this.children.push(child); return child; }
    replaceChildren(...children) { this.children = children; }
    setAttribute(name, value) { this.attributes[name] = value; }
    addEventListener(name, callback) {
        const listeners = this.listeners.get(name) || [];
        listeners.push(callback);
        this.listeners.set(name, listeners);
    }
    removeEventListener(name, callback) {
        this.listeners.set(name, (this.listeners.get(name) || []).filter(item => item !== callback));
    }
    async dispatch(name, event = {}) {
        for (const callback of this.listeners.get(name) || []) await callback(event);
    }
    querySelector(selector) {
        if (selector === 'input[type="radio"]') {
            return this.find(child => child.tagName === 'input' && child.type === 'radio');
        }
        return null;
    }
    find(predicate) {
        for (const child of this.children) {
            if (predicate(child)) return child;
            const nested = child.find?.(predicate);
            if (nested) return nested;
        }
        return null;
    }
    focus() {}
}

class FakeVideo extends FakeElement {
    constructor() {
        super('video');
        this.paused = false;
        this.currentTime = 0;
    }
    pause() { this.paused = true; }
    async play() {
        this.paused = false;
        await this.dispatch('play');
    }
}

async function main() {
    const previousDocument = global.document;
    const previousFormData = global.FormData;
    global.document = {
        createElement: tagName => new FakeElement(tagName),
        createTextNode: text => ({ textContent: text }),
    };
    global.FormData = class {
        constructor(form) { this.form = form; }
        get() { return this.form.answer; }
    };

    try {
        const { attachCheckpointQuestions } = await import('../static/js/course-lecture-playback.js');
        const video = new FakeVideo();
        const prompt = new FakeElement('div');
        const recorded = [];
        const controller = attachCheckpointQuestions({
            video,
            lectureId: 'lecture-1',
            checkpoints: [{
                id: 'checkpoint-1',
                position_seconds: 4.5,
                prompt: 'Choose an answer',
                options: ['A', 'B'],
                allow_skip: false,
                response: null,
            }],
            tracker: { recordCheckpoint: id => recorded.push(id) },
            prompt,
            request: async () => ({ is_correct: true }),
        });

        video.currentTime = 5;
        await video.dispatch('timeupdate');
        assert.equal(video.paused, true, 'the video pauses when it reaches the checkpoint');
        assert.equal(prompt.children[0].attributes.role, 'dialog');
        assert.deepEqual(recorded, ['checkpoint-1']);

        await video.play();
        assert.equal(video.paused, true, 'the video cannot resume before the question is answered');

        const form = prompt.children[0].find(child => child.tagName === 'form');
        form.answer = 'A';
        await form.dispatch('submit', { preventDefault() {} });
        const continueButton = prompt.children[0].find(
            child => child.tagName === 'button' && child.textContent === 'Continue video',
        );
        assert.ok(continueButton, 'answering displays a continue button');
        await continueButton.dispatch('click');
        assert.equal(video.paused, false, 'answering allows playback to resume');
        controller.dispose();
    } finally {
        global.document = previousDocument;
        global.FormData = previousFormData;
    }
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
