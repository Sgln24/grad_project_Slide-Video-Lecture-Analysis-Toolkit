const PREFERENCE_KEY = 'lectureseek-transcript-ready-action';
const ACTIONS = ['chapters', 'slides', 'both', 'none'];

export function initTranscriptReady({ state, chapters, slides, notify, doc = document, storage = localStorage }) {
    const preference = doc.getElementById('transcriptReadyAction');
    if (!preference) return;
    const seen = new Map();
    const read = () => {
        try {
            const value = storage.getItem(PREFERENCE_KEY) || 'chapters';
            return ACTIONS.includes(value) ? value : 'chapters';
        } catch (error) {
            notify(`Could not read the transcript-ready preference: ${error.message}`, 'error');
            return 'chapters';
        }
    };
    const save = value => {
        try {
            storage.setItem(PREFERENCE_KEY, value);
            preference.value = value;
        } catch (error) {
            notify(`Could not save the transcript-ready preference: ${error.message}`, 'error');
        }
    };
    const key = () => JSON.stringify([state.currentVideoId, state.currentTranscriptSource,
        state.currentTranscript.map(cue => [cue.start, cue.text])]);
    const current = item => item && item.videoId === state.currentVideoId
        && state.currentTranscript?.length && item.key === key();
    const run = async (action, item, automatic = false) => {
        if (!current(item)) return;
        const wantChapters = action === 'chapters' || action === 'both';
        const wantSlides = action === 'slides' || action === 'both';
        if ((wantChapters && (state.summaryGenerationInProgress || state.outlineRowEditing))
            || (wantSlides && doc.getElementById('detectScenesBtn')?.disabled)) {
            notify('Processing or editing is already running. Start the remaining action from its controls when ready.', 'info');
            return;
        }
        const tasks = [];
        if (wantChapters && !(automatic && state.videoChapters?.length)) tasks.push(chapters());
        if (wantSlides && !(automatic && state.videoScenes?.length)) tasks.push(slides());
        const results = await Promise.allSettled(tasks);
        for (const result of results) {
            if (result.status === 'rejected') notify(`Could not start processing: ${result.reason?.message || result.reason}`, 'error');
        }
    };
    preference.value = read();
    preference.addEventListener('change', () => save(preference.value));
    doc.addEventListener('newTranscriptReady', event => {
        // Let the loading flow finish installing the transcript and slide controls first.
        setTimeout(() => {
            const videoId = event.detail?.videoId;
            if (videoId !== state.currentVideoId || !state.currentTranscript?.length) return;
            const signature = key();
            if (seen.get(videoId) === signature) return;
            seen.set(videoId, signature);
            const item = { videoId, key: signature };
            void run(read(), item, true);
        }, 0);
    });
}
