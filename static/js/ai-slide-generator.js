import { state } from './main.js';

export function initAiSlideGenerator() {
    const form = document.getElementById('aiSlideGeneratorForm');
    const button = document.getElementById('aiSlideGenerateBtn');
    const consent = document.getElementById('aiSlideExternalConsent');
    const includeFrames = document.getElementById('aiSlideIncludeFrames');
    const status = document.getElementById('aiSlideGeneratorStatus');
    const result = document.getElementById('aiSlideGeneratorResult');
    const pdfLink = document.getElementById('aiSlidePdfDownload');
    if (!form || !button || !consent || !includeFrames || !status || !result || !pdfLink) return;

    let generating = false;
    const clearResult = () => {
        result.replaceChildren();
        pdfLink.removeAttribute('href');
        pdfLink.hidden = true;
    };
    const updateAvailability = () => {
        button.disabled = generating || !state.currentVideoId || !consent.checked;
        if (!state.currentVideoId) {
            status.textContent = 'Load a video before creating a slide deck.';
        } else if (!consent.checked && !generating) {
            status.textContent = 'Consent is required before transcript, chapter summaries, and slide text are sent to the configured AI provider.';
        } else if (status.textContent.startsWith('Load a video')
            || status.textContent.startsWith('Consent is required')) {
            status.textContent = '';
        }
    };

    form.addEventListener('submit', async event => {
        event.preventDefault();
        const videoId = state.currentVideoId;
        if (!videoId || !consent.checked || generating) {
            updateAvailability();
            return;
        }
        generating = true;
        button.textContent = 'Generating slides...';
        clearResult();
        status.textContent = 'Building an evidence-backed deck from the video. This may take a little while.';
        updateAvailability();
        try {
            const response = await fetch(
                `/lectures/${encodeURIComponent(videoId)}/generate-ai-slide-deck`,
                {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        slide_count: Number(document.getElementById('aiSlideCount').value),
                        language: document.getElementById('aiSlideLanguage').value,
                        include_video_frames: includeFrames.checked,
                        external_processing_consent: consent.checked,
                        transcript_segments: state.currentTranscript || [],
                        chapters: state.videoChapters || [],
                        ocr_data: state.ocrResults || [],
                    }),
                },
            );
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || `Slide generation failed (${response.status}).`);
            if (state.currentVideoId !== videoId) return;

            const heading = document.createElement('h3');
            heading.textContent = data.title;
            const summary = document.createElement('p');
            summary.textContent = `${data.slide_count} slides · ${data.frame_count} video frames · ${data.provider} / ${data.model}`;
            result.replaceChildren(heading, summary);
            pdfLink.href = data.pdf_url;
            pdfLink.hidden = false;
            status.textContent = data.notice || 'Your slide deck is generated and saved.';
        } catch (error) {
            if (state.currentVideoId === videoId) status.textContent = error.message;
        } finally {
            generating = false;
            button.textContent = 'Generate slide deck';
            updateAvailability();
        }
    });

    document.addEventListener('videoSelectionChanged', () => {
        consent.checked = false;
        clearResult();
        updateAvailability();
    });
    document.addEventListener('projectOpened', () => {
        consent.checked = false;
        clearResult();
        updateAvailability();
    });
    document.addEventListener('transcriptUpdated', updateAvailability);
    document.addEventListener('chaptersUpdated', updateAvailability);
    document.addEventListener('slidesUpdated', updateAvailability);
    consent.addEventListener('change', updateAvailability);
    updateAvailability();
}
