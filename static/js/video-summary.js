import { state } from './main.js';
import { elements } from './elements.js';
import { startElapsedTimer, startProcessButton } from './progress-time.js';

export function initVideoSummary() {
    const button = document.getElementById('generateVideoSummaryBtn');
    const tabButton = document.getElementById('generateVideoSummaryTabBtn');
    const summaryNavButton = document.getElementById('videoSummaryNavBtn');
    const videoButton = document.getElementById('generateSummaryVideoBtn');
    const paragraph = document.getElementById('videoSummaryText');
    const status = document.getElementById('videoSummaryStatus');
    const panel = document.getElementById('videoSummaryPanel');
    const preview = document.getElementById('videoSummaryPreview');
    const download = document.getElementById('downloadSummaryVideoLink');
    const aiButton = document.getElementById('generateAiSummaryVideoBtn');
    const aiConsent = document.getElementById('aiSummaryExternalConsent');
    const aiResult = document.getElementById('aiSummaryResult');
    const aiTitle = document.getElementById('aiSummaryTitle');
    const aiPreview = document.getElementById('aiSummaryPreview');
    const aiDownload = document.getElementById('downloadAiSummaryVideoLink');
    const manifestDownload = document.getElementById('downloadAiSummaryManifest');
    const manifestPanel = document.getElementById('aiSummaryManifestPanel');
    const slideList = document.getElementById('aiSummarySlideList');
    const setStatus = message => {
        status.textContent = message;
        status.hidden = !message;
    };
    const clearVideo = () => {
        preview.pause();
        preview.removeAttribute('src');
        preview.load();
        preview.hidden = true;
        download.removeAttribute('href');
        download.hidden = true;
    };
    const showVideo = url => {
        const separator = url.includes('?') ? '&' : '?';
        preview.src = `${url}${separator}v=${Date.now()}`;
        preview.hidden = false;
        download.href = preview.src;
        download.hidden = false;
        videoButton.textContent = 'Regenerate short video';
    };
    const clearAiResult = () => {
        if (aiPreview) {
            aiPreview.pause();
            aiPreview.removeAttribute('src');
            aiPreview.load();
        }
        if (aiResult) aiResult.hidden = true;
        if (aiDownload) {
            aiDownload.removeAttribute('href');
            aiDownload.hidden = true;
        }
        if (manifestDownload) {
            manifestDownload.removeAttribute('href');
            manifestDownload.hidden = true;
        }
        if (manifestPanel) manifestPanel.hidden = true;
        slideList?.replaceChildren();
    };
    const renderManifest = manifest => {
        if (!manifest || !Array.isArray(manifest.slides) || !slideList || !manifestPanel) return;
        slideList.replaceChildren();
        manifest.slides.forEach(slide => {
            const card = document.createElement('article');
            card.className = 'ai-summary-slide';
            const seek = document.createElement('button');
            seek.type = 'button';
            seek.className = 'ai-summary-slide-seek';
            seek.textContent = `${slide.index + 1}. ${slide.title} (${Number(slide.start_seconds).toFixed(1)}–${Number(slide.end_seconds).toFixed(1)}s)`;
            seek.addEventListener('click', () => {
                if (!aiPreview) return;
                const seekToSlide = () => {
                    aiPreview.currentTime = Number(slide.start_seconds) || 0;
                    void aiPreview.play();
                };
                if (Number.isFinite(aiPreview.duration)) seekToSlide();
                else aiPreview.addEventListener('loadedmetadata', seekToSlide, {once: true});
            });
            card.appendChild(seek);
            if (slide.slide_image_url) {
                const image = document.createElement('img');
                image.src = slide.slide_image_url;
                image.alt = `Generated slide: ${slide.title}`;
                image.loading = 'lazy';
                card.appendChild(image);
            }
            if (slide.narration_script) {
                const narration = document.createElement('p');
                narration.textContent = slide.narration_script;
                card.appendChild(narration);
            }
            slideList.appendChild(card);
        });
        manifestPanel.hidden = manifest.slides.length === 0;
    };
    const showAiVideo = data => {
        if (!aiPreview || !aiResult) return;
        const separator = data.video_url.includes('?') ? '&' : '?';
        aiPreview.src = `${data.video_url}${separator}v=${Date.now()}`;
        aiResult.hidden = false;
        if (aiTitle) aiTitle.textContent = data.manifest?.title || 'Teacher-style AI summary';
        aiDownload.href = data.video_url;
        aiDownload.hidden = false;
        manifestDownload.href = data.manifest_url;
        manifestDownload.hidden = false;
        renderManifest(data.manifest);
    };
    let selection = 0;
    let aiGeneration = 0;
    let currentKey = '';
    let currentAiKey = '';
    let busyKey = '';
    let summaryAvailable = false;
    let videoBusy = false;
    let aiBusy = false;
    const snapshot = () => ({
        videoId: state.currentVideoId, transcript: state.currentTranscript || [],
        transcript_language: state.currentTranslationLanguage || '',
        chapters: (state.videoChapters || []).map(chapter => ({
            title: chapter.title || '', summary: chapter.summary || '',
        })),
    });
    const summaryKey = value => JSON.stringify([value.videoId, value.transcript_language,
        value.transcript.map(item => item.text)]);
    const key = value => JSON.stringify([summaryKey(value), value.chapters]);
    const setSummaryButtonDisabled = disabled => {
        button.disabled = disabled;
        tabButton.disabled = disabled;
    };
    const updateVideoButton = () => {
        videoButton.disabled = !summaryAvailable || videoBusy || Boolean(busyKey);
    };
    const updateAiButton = () => {
        if (!aiButton) return;
        const current = snapshot();
        aiButton.disabled = !current.videoId || !current.transcript.length
            || !aiConsent?.checked || aiBusy;
    };
    const refresh = async () => {
        const current = snapshot();
        const nextKey = summaryKey(current);
        const nextAiKey = key(current);
        setSummaryButtonDisabled(!current.videoId || !current.transcript.length || Boolean(busyKey));
        if (nextAiKey !== currentAiKey) {
            const staleAiResult = aiBusy || (aiResult && !aiResult.hidden);
            currentAiKey = nextAiKey;
            ++aiGeneration;
            aiBusy = false;
            if (aiConsent) aiConsent.checked = false;
            clearAiResult();
            if (staleAiResult) setStatus('');
            updateAiButton();
        }
        if (nextKey === currentKey) return;
        currentKey = nextKey;
        const generation = ++selection;
        paragraph.textContent = '';
        panel.hidden = true;
        panel.open = false;
        summaryAvailable = false;
        videoButton.textContent = 'Generate short video';
        clearVideo();
        updateVideoButton();
        setStatus('');
        if (!current.videoId || !current.transcript.length) {
            return;
        }
        try {
            const response = await fetch(`/video_summary/${encodeURIComponent(current.videoId)}/load`, {
                method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(current),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || `Could not load summary (${response.status})`);
            if (generation !== selection || nextKey !== summaryKey(snapshot())) return;
            paragraph.textContent = data.summary || '';
            panel.hidden = !paragraph.textContent;
            panel.open = Boolean(paragraph.textContent);
            summaryAvailable = Boolean(paragraph.textContent);
            if (data.video_url) showVideo(data.video_url);
            updateVideoButton();
        } catch (error) {
            if (generation === selection) setStatus(error.message);
        }
    };
    button.addEventListener('click', async () => {
        const current = snapshot();
        const requestKey = summaryKey(current);
        if (!current.videoId || !current.transcript.length || busyKey) return;
        summaryNavButton?.click?.();
        busyKey = requestKey;
        updateVideoButton();
        ++selection;
        setSummaryButtonDisabled(true);
        button.textContent = 'Generating summary...';
        setStatus('Reading the whole transcript and writing one short paragraph...');
        const stopElapsed = startElapsedTimer(status);
        const stopButtonElapsed = startProcessButton(button, 'Generating summary');
        try {
            const response = await fetch(`/video_summary/${encodeURIComponent(current.videoId)}/generate`, {
                method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({...current, model: elements.summaryModel?.value || null}),
            });
            const data = await response.json();
            if (!response.ok || !data.success) throw new Error(data.detail || data.error || 'Summary generation failed.');
            if (requestKey !== summaryKey(snapshot())) return;
            ++selection;
            paragraph.textContent = data.summary;
            panel.hidden = false;
            panel.open = true;
            summaryAvailable = Boolean(data.summary);
            document.dispatchEvent(new CustomEvent('videoSummaryUpdated', {
                detail: {videoId: current.videoId, summary: data.summary},
            }));
            clearVideo();
            updateVideoButton();
            setStatus('');
        } catch (error) {
            if (requestKey === summaryKey(snapshot())) setStatus(`${error.message} Any previously saved summary was kept.`);
        } finally {
            stopElapsed();
            stopButtonElapsed();
            busyKey = '';
            button.textContent = 'Generate summary';
            setSummaryButtonDisabled(!state.currentVideoId || !state.currentTranscript?.length);
            updateVideoButton();
        }
    });
    tabButton.addEventListener('click', () => button.click());
    videoButton.addEventListener('click', async () => {
        const current = snapshot();
        const requestKey = key(current);
        if (!summaryAvailable || videoBusy || !current.videoId) return;
        videoBusy = true;
        updateVideoButton();
        videoButton.textContent = 'Creating short video...';
        setStatus('Composing a silent, captioned video from the saved overview, chapter summaries, and detected slides...');
        const stopElapsed = startElapsedTimer(status);
        const stopButtonElapsed = startProcessButton(videoButton, 'Creating short video');
        try {
            const response = await fetch(`/video_summary/${encodeURIComponent(current.videoId)}/render`, {
                method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(current),
            });
            const data = await response.json();
            if (!response.ok || !data.success) throw new Error(data.detail || data.error || 'Summary video creation failed.');
            if (requestKey !== key(snapshot())) return;
            showVideo(data.video_url);
            setStatus(`Short video ready (${data.duration_seconds} seconds). This video has captions, not narration.`);
        } catch (error) {
            if (requestKey === key(snapshot())) setStatus(`${error.message} Any previously generated video was kept.`);
        } finally {
            stopElapsed();
            stopButtonElapsed();
            videoBusy = false;
            videoButton.textContent = download.hidden ? 'Generate short video' : 'Regenerate short video';
            updateVideoButton();
        }
    });
    if (aiConsent) aiConsent.addEventListener('change', updateAiButton);
    if (aiButton) aiButton.addEventListener('click', async () => {
        const current = snapshot();
        const requestKey = key(current);
        if (!current.videoId || !current.transcript.length || !aiConsent?.checked || aiBusy) return;
        const generation = ++aiGeneration;
        aiBusy = true;
        updateAiButton();
        aiButton.textContent = 'Queueing narrated video...';
        setStatus('Submitting transcript and chapter summaries to the local worker. External processing was approved.');
        const stopElapsed = startElapsedTimer(status);
        const stopButtonElapsed = startProcessButton(aiButton, 'Generating narrated video');
        try {
            const response = await fetch(
                `/lectures/${encodeURIComponent(current.videoId)}/generate-ai-slides-summary`,
                {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        transcript: current.transcript,
                        transcript_language: current.transcript_language,
                        chapters: current.chapters,
                        external_processing_consent: true,
                    }),
                },
            );
            const data = await response.json();
            if (!response.ok || !data.success) {
                throw new Error(data.detail || data.error || 'Could not queue teacher-style narrated video.');
            }
            const pollingStarted = Date.now();
            while (generation === aiGeneration && requestKey === key(snapshot())) {
                if (Date.now() - pollingStarted > 30 * 60 * 1000) {
                    throw new Error('Teacher-style narration is taking too long. Check the task status later.');
                }
                await new Promise(resolve => setTimeout(resolve, 1800));
                const statusResponse = await fetch(data.status_url);
                const statusData = await statusResponse.json();
                if (!statusResponse.ok) {
                    throw new Error(statusData.detail || 'Could not read narrated summary task status.');
                }
                if (generation !== aiGeneration || requestKey !== key(snapshot())) break;
                if (statusData.state === 'SUCCESS') {
                    showAiVideo(statusData);
                    setStatus(`Narrated summary video ready (${statusData.duration_seconds || statusData.manifest?.duration_seconds || '—'} seconds).`);
                    break;
                }
                if (statusData.state === 'FAILURE') {
                    throw new Error(statusData.error || 'Teacher-style narrated video generation failed.');
                }
                setStatus(statusData.progress?.message || 'Narrated summary is queued and processing in the background...');
            }
        } catch (error) {
            if (generation === aiGeneration && requestKey === key(snapshot())) {
                setStatus(`${error.message} Any previously generated video was kept.`);
            }
        } finally {
            stopElapsed();
            stopButtonElapsed();
            if (generation === aiGeneration) {
                aiBusy = false;
                aiButton.textContent = 'Generate teacher-style narrated video';
                updateAiButton();
            }
        }
    });
    for (const event of ['transcriptUpdated', 'videoSelectionChanged', 'chaptersUpdated']) {
        document.addEventListener(event, () => void refresh());
    }
    void refresh();
}
