import { state } from './main.js';
import { showError, showNotification } from './ui.js';

function glossaryElements() {
    return {
        terms: document.getElementById('transcriptionGlossaryTerms'),
        source: document.getElementById('transcriptionGlossarySource'),
        status: document.getElementById('transcriptionGlossaryStatus'),
        save: document.getElementById('saveTranscriptionGlossaryBtn'),
        refresh: document.getElementById('refreshTranscriptionGlossaryBtn'),
    };
}

async function readResponse(response, operation) {
    let data;
    try {
        data = await response.json();
    } catch (error) {
        throw new Error(`${operation} returned invalid JSON: ${error.message}`);
    }
    if (!response.ok) {
        throw new Error(data.detail || data.error || `${operation} failed.`);
    }
    return data;
}

function glossaryTermsFromInput(value) {
    const seen = new Set();
    return String(value || '').split(/\r?\n/)
        .map(term => term.trim())
        .filter(term => {
            const key = term.toLocaleLowerCase();
            if (!term || seen.has(key)) return false;
            seen.add(key);
            return true;
        });
}

function setGlossarySource(source) {
    const element = glossaryElements().source;
    if (!element) return;
    const labels = {
        auto_ai: 'Auto-AI',
        auto_ai_edited: 'Auto-AI · edited',
        ocr_fallback: 'Auto-AI · OCR fallback',
        manual: 'Saved terms',
        none: 'No terms found',
    };
    element.textContent = labels[source] || 'Auto-AI';
}

export async function loadTranscriptionGlossary(videoId, {refresh = false} = {}) {
    const {terms, status, save, refresh: refreshButton} = glossaryElements();
    if (!videoId || !terms) return;
    if (refresh && terms.dataset.dirty === 'true'
        && !window.confirm('Replace your unsaved glossary edits with new AI suggestions?')) {
        return;
    }
    terms.disabled = true;
    if (save) save.disabled = true;
    if (refreshButton) refreshButton.disabled = true;
    const generateButton = document.getElementById('regenerateTranscriptAction');
    const generateWasDisabled = Boolean(generateButton?.disabled);
    if (generateButton) generateButton.disabled = true;
    if (status) status.textContent = refresh
        ? 'Refreshing AI term suggestions from slide OCR…'
        : 'Loading automatic term suggestions from slide OCR…';
    try {
        const response = await fetch(
            `/transcription_glossary/${encodeURIComponent(videoId)}/suggest`,
            {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({refresh}),
            },
        );
        const data = await readResponse(response, 'Automatic glossary');
        if (state.currentVideoId !== videoId) return;
        terms.value = (data.terms || []).join('\n');
        terms.dataset.videoId = videoId;
        terms.dataset.dirty = 'false';
        setGlossarySource(data.source);
        if (status) status.textContent = data.message || 'Automatic glossary loaded.';
    } finally {
        terms.disabled = false;
        if (save) save.disabled = false;
        if (refreshButton) refreshButton.disabled = false;
        if (generateButton) generateButton.disabled = generateWasDisabled;
    }
}

export async function saveTranscriptionGlossary(videoId = state.currentVideoId) {
    const {terms, status, save, refresh} = glossaryElements();
    if (!videoId || !terms || terms.dataset.dirty !== 'true') return;
    if (save) save.disabled = true;
    if (refresh) refresh.disabled = true;
    if (status) status.textContent = 'Saving glossary edits…';
    try {
        const response = await fetch(
            `/transcription_glossary/${encodeURIComponent(videoId)}`,
            {
                method: 'PUT',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({terms: glossaryTermsFromInput(terms.value)}),
            },
        );
        const data = await readResponse(response, 'Saving glossary');
        if (state.currentVideoId !== videoId) return;
        terms.value = (data.terms || []).join('\n');
        terms.dataset.dirty = 'false';
        terms.dataset.videoId = videoId;
        setGlossarySource(data.source);
        if (status) status.textContent = 'Glossary edits saved and will be used in the next transcription.';
    } finally {
        if (save) save.disabled = false;
        if (refresh) refresh.disabled = false;
    }
}

export async function prepareTranscriptionGlossary(videoId) {
    const {terms} = glossaryElements();
    if (!terms) return;
    if (terms.dataset.dirty === 'true') {
        await saveTranscriptionGlossary(videoId);
        return;
    }
    if (terms.dataset.videoId === videoId) return;
    try {
        await loadTranscriptionGlossary(videoId);
    } catch (error) {
        showNotification(
            `Automatic glossary unavailable; continuing with slide OCR vocabulary. ${error.message}`,
            'info',
        );
    }
}

export function initTranscriptionGlossary() {
    const {terms, save, refresh} = glossaryElements();
    terms?.addEventListener('input', () => {
        terms.dataset.dirty = 'true';
        const {status} = glossaryElements();
        if (status) status.textContent = 'Glossary edits are not saved yet.';
    });
    save?.addEventListener('click', () => {
        void saveTranscriptionGlossary().catch(error => showError(error.message));
    });
    refresh?.addEventListener('click', () => {
        void loadTranscriptionGlossary(state.currentVideoId, {refresh: true})
            .catch(error => showError(error.message));
    });
}
