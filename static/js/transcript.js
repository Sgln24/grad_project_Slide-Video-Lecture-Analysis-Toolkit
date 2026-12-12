// transcript.js - Transcript-related functionality

import { elements } from './elements.js';
import { state } from './main.js';
import { scrollWithinContainer } from './scroll-utils.js';
import { outlineRanges } from './outline-ranges.js';
import { showError, showNotification } from './ui.js';

let cleanedTranscript = null;
let cleanedViewEnabled = false;
let autoFixSuggestions = [];
let autoFixBusy = false;
let codeSwitchBusy = false;
let codeSwitchNormalizationActive = false;

function transcriptSourceOptions() {
    const currentSource = state.currentTranscriptSource || 'whisper';
    const translated = currentSource.startsWith('translation:');
    return {
        source: translated ? 'whisper'
            : currentSource === 'uploaded' || currentSource === 'youtube' ? currentSource : 'whisper',
        language: translated ? (state.currentTranslationLanguage || currentSource.slice('translation:'.length)) : '',
    };
}

function confidenceThreshold() {
    const value = Number(document.getElementById('transcriptConfidenceThreshold')?.value || 0.75);
    return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0.75;
}

function confidenceValue(item, word) {
    const raw = typeof word?.probability === 'number' ? word.probability : item?.confidence;
    const value = typeof raw === 'number' ? raw : Number.NaN;
    return Number.isFinite(value) && value >= 0 && value <= 1 ? value : null;
}

function isLowConfidence(item, word) {
    const value = confidenceValue(item, word);
    return value !== null && value < confidenceThreshold();
}

function updateTranscriptConfidenceStatus() {
    const status = document.getElementById('transcriptConfidenceStatus');
    if (!status) return;
    let scored = 0;
    let total = 0;
    for (const item of state.currentTranscript || []) {
        const words = Array.isArray(item.words) ? item.words : [];
        if (words.length) {
            for (const word of words) {
                total++;
                if (confidenceValue(item, word) !== null) scored++;
            }
        } else {
            total++;
            if (confidenceValue(item) !== null) scored++;
        }
    }
    if (!total || scored === total) {
        status.textContent = '';
    } else if (!scored) {
        status.textContent = (
            'No ASR confidence scores are stored for this transcript. Use Auto-Fix to run a contextual '
            + 'AI review of the transcript segments.'
        );
    } else {
        status.textContent = (
            `Confidence scores are available for ${scored} of ${total} words or segments; `
            + 'unscored items cannot be flagged as low confidence.'
        );
    }
}

function updateAutoFixControls() {
    const pending = autoFixSuggestions.some(item => item.status === 'pending');
    const acceptAll = document.getElementById('acceptAllTranscriptFixesBtn');
    const autoFix = document.getElementById('transcriptAutoFixBtn');
    if (acceptAll) acceptAll.hidden = !pending;
    if (autoFix) {
        autoFix.disabled = autoFixBusy || cleanedViewEnabled || !state.currentTranscript?.length;
        autoFix.textContent = autoFixBusy ? 'Finding suggestions…' : 'Auto-Fix Low Confidence';
    }
    const normalize = document.getElementById('transcriptCodeSwitchBtn');
    if (normalize) {
        normalize.disabled = codeSwitchBusy || !state.currentTranscript?.length;
        normalize.textContent = codeSwitchBusy ? 'Normalizing AR/EN…' : 'Code-Switch Normalize (AR/EN)';
        normalize.setAttribute('aria-pressed', String(codeSwitchNormalizationActive));
    }
}

export function replaceTranscriptWord(transcript, segmentIndex, wordIndex, value) {
    const updated = transcript.map(item => ({
        ...item,
        ...(Array.isArray(item.words) ? {words: item.words.map(word => ({...word}))} : {}),
    }));
    const item = updated[segmentIndex];
    if (!item?.words?.[wordIndex]) throw new Error('The selected transcript word is no longer available.');
    const replacement = String(value || '').trim();
    if (!replacement) throw new Error('A transcript word cannot be empty.');
    const original = item.words[wordIndex].word || '';
    const leadingSpace = original.match(/^\s*/)?.[0] || '';
    item.words[wordIndex] = {...item.words[wordIndex], word: `${leadingSpace}${replacement}`};
    item.text = item.words.map(word => word.word || '').join('').trim();
    return updated;
}

function seekAndReplay(time) {
    const player = elements.videoPlayer;
    const timestamp = Number(time);
    if (!player || !Number.isFinite(timestamp)) return;
    player.currentTime = timestamp;
    if (typeof player.play === 'function') {
        const playback = player.play();
        if (playback?.catch) playback.catch(error => showError(`Could not play the lecture: ${error.message}`));
    }
}

async function persistWordEdit(segmentIndex, wordIndex, value, {preserveAutoFix = false} = {}) {
    const videoId = state.currentVideoId;
    const transcript = state.currentTranscript;
    if (!videoId || !transcript?.[segmentIndex]?.words?.[wordIndex]) {
        throw new Error('The transcript changed. Reload it before editing.');
    }
    const language = state.currentTranslationLanguage || '';
    const source = state.currentTranscriptSource === 'uploaded' ? 'uploaded'
        : state.currentTranscriptSource === 'youtube' ? 'youtube' : 'whisper';
    const context = {
        kind: 'transcript',
        language,
        transcript_language: language,
        source,
        version_id: state.currentTranscriptVersionId || '',
    };
    const query = new URLSearchParams(context);
    const response = await fetch(`/editable_content/${encodeURIComponent(videoId)}?${query}`);
    const snapshot = await response.json();
    if (!response.ok) throw new Error(snapshot.detail || 'Could not load the saved transcript for editing.');
    const content = replaceTranscriptWord(snapshot.content, segmentIndex, wordIndex, value);
    const edits = content.map(item => ({
        text: item.text,
        ...(Array.isArray(item.words) ? {words: item.words} : {}),
    }));
    const savedResponse = await fetch(`/editable_content/${encodeURIComponent(videoId)}`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({...context, revision: snapshot.revision, edits}),
    });
    const saved = await savedResponse.json();
    if (!savedResponse.ok) throw new Error(saved.detail || 'Could not save the transcript correction.');
    if (state.currentVideoId !== videoId || state.currentTranscript !== transcript) return;
    state.currentTranscriptSource = saved.version?.kind === 'translation'
        ? `translation:${saved.version.language}`
        : saved.version?.source === 'uploaded' ? 'uploaded' : 'whisper';
    state.currentTranscriptVersionId = saved.version?.id || null;
    loadTranscript(saved.content, {preserveAutoFix});
    showNotification('Word correction saved.', 'success');
}

export function updateTranscriptReviewMarks() {
    const ranges = outlineRanges(state.videoChapters);
    elements.transcriptContainer.querySelectorAll('.transcript-line').forEach((row, index) => {
        const time = state.currentTranscript[index]?.start;
        const range = ranges.find(part => time >= part.start && time < part.end);
        row.classList.toggle('outline-muted', Boolean(range?.flagged || range?.skipped));
        row.title = range?.skippedByAi ? 'Automatically skipped during playback by AI'
            : range?.skipped ? 'Skipped during playback'
            : range?.flagged ? `Review suggested: ${range.reason || 'Check this part'}` : '';
    });
}

document.addEventListener('chaptersUpdated', updateTranscriptReviewMarks);

/**
 * Loads the transcript data into the application
 * @param {Array} transcript - The transcript data
 */
export function loadTranscript(transcript, {preserveAutoFix = false} = {}) {
    state.currentTranscript = Array.isArray(transcript)
        ? transcript
        : (Array.isArray(transcript?.segments) ? transcript.segments : []);
    cleanedTranscript = null;
    cleanedViewEnabled = false;
    codeSwitchNormalizationActive = false;
    updateCodeSwitchStatus(null);
    if (!preserveAutoFix) autoFixSuggestions = [];
    if (!preserveAutoFix) {
        const autoFixStatus = document.getElementById('transcriptAutoFixStatus');
        const mathStatus = document.getElementById('cleanedTranscriptStatus');
        if (autoFixStatus) autoFixStatus.textContent = '';
        if (mathStatus) mathStatus.textContent = '';
    }
    const cleanedButton = document.getElementById('transcriptCleanedViewBtn');
    if (cleanedButton) {
        cleanedButton.setAttribute('aria-pressed', 'false');
        cleanedButton.textContent = 'Cleaned analysis view';
    }
    if (elements.generateSummaryBtn) {
        elements.generateSummaryBtn.disabled =
            (state.summaryGenerationInProgress && elements.generateSummaryBtn.getAttribute('aria-busy') !== 'true')
            || state.currentTranscript.length === 0;
    }
    updateTranscriptDisplay();
    updateAutoFixControls();
    
    // Dispatch event that transcript is loaded
    const event = new CustomEvent('transcriptUpdated', { detail: transcript });
    document.dispatchEvent(event);
}

/**
 * Updates the transcript display based on current settings
 */
export function updateTranscriptDisplay() {
    const transcriptContainer = elements.transcriptContainer;
    transcriptContainer.innerHTML = '';
    const displayedTranscript = cleanedViewEnabled && cleanedTranscript
        ? cleanedTranscript : state.currentTranscript;
    const lowConfidenceOnly = Boolean(
        document.getElementById('transcriptLowConfidenceFilter')?.checked
    ) && !cleanedViewEnabled;
    
    // Clear any existing search
    if (elements.transcriptSearch) {
        elements.transcriptSearch.value = '';
        elements.clearSearchBtn.classList.remove('visible');
        // Clear search results
        state.searchResults = [];
        state.currentSearchIndex = -1;
        elements.searchResultsCount.textContent = '0/0';
        elements.prevSearchBtn.disabled = true;
        elements.nextSearchBtn.disabled = true;
    }
    
    displayedTranscript.forEach((displayItem, index) => {
        const item = state.currentTranscript[index];
        if (!item) return;
        const words = Array.isArray(item.words) ? item.words : [];
        const hasSegmentSuggestion = autoFixSuggestions.some(
            suggestion => suggestion.segment_index === index && suggestion.word_index === null
        );
        const hasLowConfidence = words.some(word => isLowConfidence(item, word))
            || (!words.length && isLowConfidence(item));
        if (lowConfidenceOnly && !hasLowConfidence && !hasSegmentSuggestion) return;
        const div = document.createElement('div');
        div.className = 'transcript-line';
        div.dataset.segmentIndex = String(index);
        if (hasLowConfidence) div.classList.add('low-confidence');
        
        // Format timestamp
        const minutes = Math.floor(item.start / 60);
        const seconds = Math.floor(item.start % 60);
        const timestamp = `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
        
        const speaker = item.speaker_name || item.speaker;
        const timestampNode = document.createElement('span');
        timestampNode.className = 'transcript-timestamp';
        timestampNode.textContent = timestamp;
        const speakerNode = document.createElement('span');
        speakerNode.className = 'transcript-speaker';
        speakerNode.textContent = speaker || '';
        speakerNode.hidden = !speaker;
        const textNode = document.createElement('span');
        textNode.className = 'transcript-text';
        textNode.setAttribute('dir', 'auto');
        if (cleanedViewEnabled && cleanedTranscript) {
            renderCleanedMath(textNode, displayItem.text || '');
        } else if (Array.isArray(item.words) && item.words.length) {
            item.words.forEach((word, wordIndex) => {
                const wordNode = document.createElement('span');
                wordNode.className = 'transcript-word';
                wordNode.textContent = word.word || '';
                wordNode.setAttribute('dir', /[A-Za-z]/.test(word.word || '') ? 'ltr' : 'auto');
                wordNode.dataset.wordStart = String(word.start);
                if (isLowConfidence(item, word)) {
                    wordNode.classList.add('low-confidence');
                    wordNode.title = `Low ASR confidence (${confidenceValue(item, word).toFixed(2)})`;
                } else {
                    wordNode.title = 'Click to replay this word; double-click to edit';
                }
                wordNode.tabIndex = 0;
                wordNode.setAttribute('role', 'button');
                wordNode.addEventListener('click', event => {
                    event.stopPropagation();
                    seekAndReplay(word.start);
                });
                wordNode.addEventListener('keydown', event => {
                    if (event.key === 'Enter' || event.key === ' ') {
                        event.preventDefault();
                        event.stopPropagation();
                        seekAndReplay(word.start);
                    } else if (event.key === 'F2') {
                        event.preventDefault();
                        beginWordEdit(wordNode, index, wordIndex, word.word || '');
                    }
                });
                wordNode.addEventListener('dblclick', event => {
                    event.preventDefault();
                    event.stopPropagation();
                    beginWordEdit(wordNode, index, wordIndex, word.word || '');
                });
                textNode.appendChild(wordNode);
                const suggestion = autoFixSuggestions.find(entry =>
                    entry.segment_index === index && entry.word_index === wordIndex
                );
                if (suggestion) textNode.appendChild(renderSuggestion(suggestion));
            });
        } else {
            appendBidirectionalText(textNode, item.text || '');
        }
        const segmentSuggestion = autoFixSuggestions.find(entry =>
            entry.segment_index === index && entry.word_index === null
        );
        if (segmentSuggestion) textNode.appendChild(renderSuggestion(segmentSuggestion));
        if (state.showTimestamps) {
            div.append(timestampNode, speakerNode, textNode);
        } else {
            div.append(speakerNode, textNode);
            div.dataset.timestamp = timestamp;
            div.dataset.time = item.start;
        }
        
        div.addEventListener('click', event => {
            if (div.closest('.is-inline-editing')
                    || event.target.closest('textarea, input, button, .transcript-word')) return;
            seekAndReplay(item.start);
        });
        
        transcriptContainer.appendChild(div);
    });
    updateTranscriptReviewMarks();
    updateAutoFixControls();
    updateTranscriptConfidenceStatus();
}

function renderSuggestion(suggestion) {
    const proposal = document.createElement('span');
    proposal.className = 'transcript-ai-suggestion';
    const badge = document.createElement('strong');
    badge.className = 'ai-suggested-badge';
    badge.textContent = 'AI-Suggested';
    const text = document.createElement('span');
    text.className = 'transcript-ai-suggestion-text';
    text.textContent = `${suggestion.original} → ${suggestion.replacement}`;
    proposal.append(badge, text);
    if (suggestion.reason) proposal.title = suggestion.reason;

    if (suggestion.status === 'accepted' || suggestion.status === 'rejected') {
        const state = document.createElement('span');
        state.className = 'transcript-ai-suggestion-state';
        state.textContent = suggestion.status === 'accepted' ? 'Accepted' : 'Rejected';
        proposal.appendChild(state);
        return proposal;
    }

    const accept = document.createElement('button');
    accept.type = 'button';
    accept.className = 'btn btn-secondary btn-action';
    accept.textContent = 'Accept';
    accept.addEventListener('click', event => {
        event.stopPropagation();
        void acceptTranscriptSuggestion(suggestion);
    });
    const reject = document.createElement('button');
    reject.type = 'button';
    reject.className = 'btn btn-secondary btn-action';
    reject.textContent = 'Reject';
    reject.addEventListener('click', event => {
        event.stopPropagation();
        suggestion.status = 'rejected';
        updateTranscriptDisplay();
    });
    proposal.append(accept, reject);
    return proposal;
}

async function persistSegmentEdit(segmentIndex, value, {preserveAutoFix = false} = {}) {
    const videoId = state.currentVideoId;
    const transcript = state.currentTranscript;
    if (!videoId || !transcript?.[segmentIndex]) {
        throw new Error('The transcript changed. Reload it before editing.');
    }
    const {source, language} = transcriptSourceOptions();
    const context = {
        kind: 'transcript',
        language,
        transcript_language: language,
        source,
        version_id: state.currentTranscriptVersionId || '',
    };
    const query = new URLSearchParams(context);
    const response = await fetch(`/editable_content/${encodeURIComponent(videoId)}?${query}`);
    const snapshot = await response.json();
    if (!response.ok) throw new Error(snapshot.detail || 'Could not load the saved transcript for editing.');
    const replacement = String(value || '').trim();
    if (!replacement) throw new Error('A transcript segment cannot be empty.');
    const edits = snapshot.content.map((item, index) => index === segmentIndex
        ? {text: replacement} : {text: item.text, ...(Array.isArray(item.words) ? {words: item.words} : {})});
    const savedResponse = await fetch(`/editable_content/${encodeURIComponent(videoId)}`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({...context, revision: snapshot.revision, edits}),
    });
    const saved = await savedResponse.json();
    if (!savedResponse.ok) throw new Error(saved.detail || 'Could not save the transcript correction.');
    if (state.currentVideoId !== videoId || state.currentTranscript !== transcript) return;
    state.currentTranscriptVersionId = saved.version?.id || null;
    loadTranscript(saved.content, {preserveAutoFix});
    showNotification('Transcript correction saved.', 'success');
}

async function acceptTranscriptSuggestion(suggestion) {
    if (suggestion.status !== 'pending') return;
    const segment = state.currentTranscript?.[suggestion.segment_index];
    if (!segment) {
        showError('The transcript changed. Reload it before accepting this suggestion.');
        return;
    }
    try {
        if (suggestion.word_index === null) {
            if (String(segment.text || '').trim() !== suggestion.original) {
                throw new Error('This suggestion is stale; generate it again for the current transcript.');
            }
            await persistSegmentEdit(
                suggestion.segment_index, suggestion.replacement, {preserveAutoFix: true},
            );
        } else {
            const word = segment.words?.[suggestion.word_index];
            if (!word || String(word.word || '').trim() !== suggestion.original) {
                throw new Error('This suggestion is stale; generate it again for the current transcript.');
            }
            await persistWordEdit(
                suggestion.segment_index, suggestion.word_index, suggestion.replacement,
                {preserveAutoFix: true},
            );
        }
        suggestion.status = 'accepted';
        updateTranscriptDisplay();
    } catch (error) {
        showError(`Could not accept AI suggestion: ${error.message}`);
    }
}

async function autoFixLowConfidenceWords() {
    if (!state.currentVideoId || !state.currentTranscript?.length || autoFixBusy) return;
    autoFixBusy = true;
    autoFixSuggestions = [];
    const status = document.getElementById('transcriptAutoFixStatus');
    if (status) status.textContent = 'Reviewing low-confidence words with slide and transcript context…';
    updateAutoFixControls();
    try {
        const videoId = state.currentVideoId;
        const {source, language} = transcriptSourceOptions();
        const response = await fetch(
            `/api/lectures/${encodeURIComponent(videoId)}/transcript/auto-fix`,
            {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    threshold: confidenceThreshold(),
                    source,
                    language,
                    transcript_language: language,
                    version_id: state.currentTranscriptVersionId || '',
                }),
            },
        );
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Could not generate transcript suggestions.');
        if (state.currentVideoId !== videoId) return;
        autoFixSuggestions = (data.suggestions || []).map(item => ({...item, status: 'pending'}));
        if (status) {
            status.textContent = autoFixSuggestions.length
                ? `${autoFixSuggestions.length} suggestion${autoFixSuggestions.length === 1 ? '' : 's'} ready. Review each before applying.`
                : 'No supported corrections were found for low-confidence words.';
        }
        updateTranscriptDisplay();
    } catch (error) {
        if (status) status.textContent = error.message;
        showError(`Auto-fix could not complete: ${error.message}`);
    } finally {
        autoFixBusy = false;
        updateAutoFixControls();
    }
}

async function acceptAllTranscriptSuggestions() {
    for (const suggestion of [...autoFixSuggestions]) {
        if (suggestion.status === 'pending') {
            await acceptTranscriptSuggestion(suggestion);
            if (suggestion.status !== 'accepted') break;
        }
    }
}

function jumpToNextLowConfidenceWord() {
    const nodes = [...elements.transcriptContainer.querySelectorAll('.transcript-word.low-confidence')];
    if (!nodes.length) {
        showNotification('No low-confidence words are visible. Check the threshold or filter.', 'info');
        return;
    }
    const next = nodes.find(node => Number(node.dataset.wordStart || 0) > elements.videoPlayer.currentTime)
        || nodes[0];
    next.scrollIntoView({block: 'center', behavior: 'smooth'});
    next.focus();
}

function renderCleanedMath(target, text) {
    const katex = typeof window !== 'undefined' ? window.katex : null;
    if (!katex?.renderToString) {
        appendBidirectionalText(target, text);
        return;
    }
    const expression = /\$\$([\s\S]+?)\$\$|\$(?!\$)([^$\n]+?)\$/g;
    let offset = 0;
    let match;
    while ((match = expression.exec(text)) !== null) {
        if (match.index > offset) {
            appendBidirectionalText(target, text.slice(offset, match.index));
        }
        const displayMode = Boolean(match[1]);
        const math = document.createElement(displayMode ? 'div' : 'span');
        math.className = 'transcript-math';
        try {
            math.innerHTML = katex.renderToString(match[1] || match[2], {
                displayMode,
                throwOnError: false,
                trust: false,
            });
        } catch (_error) {
            math.textContent = match[0];
        }
        target.appendChild(math);
        offset = expression.lastIndex;
    }
    if (offset < text.length || offset === 0) {
        appendBidirectionalText(target, text.slice(offset));
    }
}

function appendBidirectionalText(target, text) {
    const expression = /[A-Za-z][A-Za-z0-9+#./_-]*(?:\s+[A-Za-z][A-Za-z0-9+#./_-]*)*/g;
    let offset = 0;
    let match;
    while ((match = expression.exec(text)) !== null) {
        if (match.index > offset) {
            target.appendChild(document.createTextNode(text.slice(offset, match.index)));
        }
        const isolated = document.createElement('bdi');
        isolated.className = 'transcript-ltr-term';
        isolated.setAttribute('dir', 'ltr');
        isolated.textContent = match[0];
        target.appendChild(isolated);
        offset = expression.lastIndex;
    }
    if (offset < text.length || offset === 0) {
        target.appendChild(document.createTextNode(text.slice(offset)));
    }
}

function updateCodeSwitchStatus(metadata) {
    const badge = document.getElementById('transcriptCodeSwitchStatus');
    if (!badge) return;
    codeSwitchNormalizationActive = Boolean(metadata?.active);
    badge.hidden = !codeSwitchNormalizationActive;
    if (codeSwitchNormalizationActive) {
        badge.textContent = metadata.status === 'offline' || metadata.status === 'fallback'
            ? 'AR/EN normalized · offline fallback'
            : 'AR/EN normalized · Groq';
        badge.title = metadata.message || '';
    }
}

async function normalizeCodeSwitching() {
    if (!state.currentVideoId || !state.currentTranscript?.length || codeSwitchBusy) return;
    codeSwitchBusy = true;
    const {source, language} = transcriptSourceOptions();
    const status = document.getElementById('cleanedTranscriptStatus');
    if (status) status.textContent = 'Normalizing Arabic-English technical terms and fillers…';
    updateAutoFixControls();
    try {
        const videoId = state.currentVideoId;
        let response = await fetch(
            `/api/lectures/${encodeURIComponent(videoId)}/transcript/normalize-code-switching`,
            {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    source,
                    language,
                    transcript_language: language,
                    version_id: state.currentTranscriptVersionId || '',
                }),
            },
        );
        let data = await response.json();
        if (response.status === 404) {
            const params = new URLSearchParams({
                source: language ? 'translation' : source,
                language: language || '',
            });
            response = await fetch(
                `/cleaned_transcript/${encodeURIComponent(videoId)}?${params}`,
            );
            data = await response.json();
        }
        if (!response.ok) throw new Error(data.detail || 'Could not normalize the transcript.');
        if (state.currentVideoId !== videoId) return;
        cleanedTranscript = data.transcript || [];
        cleanedViewEnabled = true;
        updateCodeSwitchStatus(data.code_switching);
        if (status) status.textContent = data.code_switching?.message || 'AR/EN normalization is active.';
        const button = document.getElementById('transcriptCleanedViewBtn');
        if (button) {
            button.setAttribute('aria-pressed', 'true');
            button.textContent = 'Show verbatim transcript';
        }
        updateTranscriptDisplay();
    } catch (error) {
        if (status) status.textContent = error.message;
        showError(`Code-switch normalization could not complete: ${error.message}`);
    } finally {
        codeSwitchBusy = false;
        updateAutoFixControls();
    }
}

export function transcriptForAnalysis() {
    return cleanedViewEnabled && cleanedTranscript
        ? cleanedTranscript
        : state.currentTranscript;
}

document.getElementById('transcriptAutoFixBtn')?.addEventListener(
    'click', () => void autoFixLowConfidenceWords(),
);
document.getElementById('acceptAllTranscriptFixesBtn')?.addEventListener(
    'click', () => void acceptAllTranscriptSuggestions(),
);
document.getElementById('transcriptLowConfidenceFilter')?.addEventListener(
    'change', updateTranscriptDisplay,
);
document.getElementById('transcriptConfidenceThreshold')?.addEventListener(
    'change', updateTranscriptDisplay,
);
document.getElementById('nextLowConfidenceBtn')?.addEventListener(
    'click', jumpToNextLowConfidenceWord,
);
document.getElementById('transcriptCodeSwitchBtn')?.addEventListener(
    'click', () => void normalizeCodeSwitching(),
);

function beginWordEdit(wordNode, segmentIndex, wordIndex, original) {
    if (cleanedViewEnabled || wordNode.closest('.transcript-inline-word-edit')) return;
    const wrapper = document.createElement('span');
    wrapper.className = 'transcript-inline-word-edit';
    const input = document.createElement('input');
    input.type = 'text';
    input.value = String(original).trim();
    input.maxLength = 200;
    input.setAttribute('aria-label', 'Correct transcript word');
    const save = document.createElement('button');
    save.type = 'button';
    save.textContent = 'Save';
    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.textContent = 'Cancel';
    wrapper.append(input, save, cancel);
    wordNode.replaceWith(wrapper);
    input.focus();
    input.select();
    const close = () => updateTranscriptDisplay();
    cancel.addEventListener('click', event => {
        event.stopPropagation();
        close();
    });
    save.addEventListener('click', async event => {
        event.stopPropagation();
        save.disabled = true;
        try {
            await persistWordEdit(segmentIndex, wordIndex, input.value);
        } catch (error) {
            showError(`Could not save word correction: ${error.message}`);
            save.disabled = false;
        }
    });
    input.addEventListener('keydown', event => {
        if (event.key === 'Enter') {
            event.preventDefault();
            save.click();
        } else if (event.key === 'Escape') {
            event.preventDefault();
            close();
        }
    });
    for (const control of [input, save, cancel]) {
        control.addEventListener('click', event => event.stopPropagation());
    }
}

async function toggleCleanedView() {
    if (cleanedViewEnabled) {
        cleanedViewEnabled = false;
    } else {
        const videoId = state.currentVideoId;
        if (!videoId) {
            showError('Load a lecture before opening its cleaned transcript view.');
            return;
        }
        const source = state.currentTranscriptSource || 'whisper';
        const isTranslation = source.startsWith('translation:');
        const transcriptSource = isTranslation ? 'translation'
            : source === 'uploaded' || source === 'youtube' ? source : 'whisper';
        const params = new URLSearchParams({
            source: transcriptSource,
            language: isTranslation ? source.slice('translation:'.length) : '',
        });
        try {
            const response = await fetch(
                `/cleaned_transcript/${encodeURIComponent(videoId)}?${params}`
            );
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'Could not load cleaned transcript.');
            if (state.currentVideoId !== videoId) return;
            cleanedTranscript = data.transcript || [];
            cleanedViewEnabled = true;
            updateCodeSwitchStatus(data.code_switching);
            const mathStatus = document.getElementById('cleanedTranscriptStatus');
            if (mathStatus) {
                mathStatus.textContent = data.math_conversion?.status === 'unavailable'
                    ? `Spoken math was not converted: ${data.math_conversion.message}`
                    : data.math_conversion?.converted
                        ? `Converted ${data.math_conversion.converted} spoken math expression(s) to LaTeX.`
                        : 'No spoken math expressions needed conversion.';
            }
            if (data.math_conversion?.status === 'unavailable') {
                showNotification(data.math_conversion.message, 'error');
            } else if (typeof window !== 'undefined' && !window.katex && data.math_conversion?.converted) {
                showNotification('LaTeX was returned, but KaTeX did not load; displaying the source notation.', 'error');
            }
        } catch (error) {
            showError(`Could not load cleaned transcript: ${error.message}`);
            return;
        }
    }
    const button = document.getElementById('transcriptCleanedViewBtn');
    if (button) {
        button.setAttribute('aria-pressed', String(cleanedViewEnabled));
        button.textContent = cleanedViewEnabled ? 'Show verbatim transcript' : 'Cleaned analysis view';
    }
    updateTranscriptDisplay();
}

document.getElementById('transcriptCleanedViewBtn')?.addEventListener(
    'click', () => void toggleCleanedView()
);

/**
 * Updates the active transcript line based on current video time
 */
export function updateActiveTranscript() {
    if (elements.transcriptContainer?.classList.contains('is-inline-editing')) return;
    const videoPlayer = elements.videoPlayer;
    const currentTime = videoPlayer.currentTime;
    
    if (isNaN(currentTime) || !state.currentTranscript || state.currentTranscript.length === 0) {
        return;
    }

    // Find the appropriate transcript line
    let activeIndex = state.currentTranscript.findIndex((item, index) => {
        const currentStart = item.start;
        const nextStart = index < state.currentTranscript.length - 1 
            ? state.currentTranscript[index + 1].start 
            : currentStart + item.duration;
        return currentTime >= currentStart && currentTime < nextStart;
    });

    // If no exact match found, find the closest previous transcript line
    if (activeIndex === -1) {
        activeIndex = state.currentTranscript.reduce((closest, item, index) => {
            if (item.start <= currentTime && 
                (closest === -1 || item.start > state.currentTranscript[closest].start)) {
                return index;
            }
            return closest;
        }, -1);
    }

    const transcriptLines = document.querySelectorAll('.transcript-line');
    
    // Remove all active classes first
    transcriptLines.forEach(line => line.classList.remove('active'));

    // Add active class to current line if found
    if (activeIndex !== -1 && transcriptLines[activeIndex]) {
        const activeLine = transcriptLines[activeIndex];
        activeLine.classList.add('active');

        // Only scroll if not visible
        const container = elements.transcriptContainer;
        scrollWithinContainer(container, activeLine);
    }
} 