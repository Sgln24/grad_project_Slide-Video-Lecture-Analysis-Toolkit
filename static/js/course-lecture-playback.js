function makeElement(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
}

export function trackLectureVideo(video, lectureId, request, status) {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, value => value.toString(16).padStart(2, '0')).join('');
    const sessionId = `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
    let played = false;
    let seeking = false;
    let lastProgressSentAt = 0;
    let eventChain = Promise.resolve();
    const controller = new AbortController();
    const options = { signal: controller.signal };
    const send = (eventType, checkpointId = null) => {
        const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : null;
        const position = Number.isFinite(video.currentTime) ? video.currentTime : 0;
        eventChain = eventChain.then(() => request(`/lectures/${lectureId}/video-events`, {
            method: 'POST',
            keepalive: eventType === 'interrupted',
            body: JSON.stringify({
                session_id: sessionId,
                event_type: eventType,
                position_seconds: position,
                duration_seconds: duration,
                ...(checkpointId ? { checkpoint_id: checkpointId } : {}),
            }),
        })).then(() => {
            if (status) {
                status.textContent = 'Playback progress saved. This is approximate activity, not a measure of attention.';
            }
        }).catch(error => {
            if (status) status.textContent = `Playback tracking could not be saved: ${error.message}`;
        });
        return eventChain;
    };
    const sendProgress = () => {
        if (played && !seeking) {
            lastProgressSentAt = Date.now();
            return send('progress');
        }
    };
    void send('access');
    video.addEventListener('play', () => {
        void send(played ? 'resume' : 'play');
        played = true;
    }, options);
    video.addEventListener('pause', () => {
        if (!video.ended) {
            void sendProgress();
            void send('pause');
        }
    }, options);
    video.addEventListener('seeking', () => { seeking = true; }, options);
    video.addEventListener('seeked', () => {
        seeking = false;
        void send('seek');
    }, options);
    video.addEventListener('timeupdate', () => {
        const now = Date.now();
        if (!video.paused && !seeking && now - lastProgressSentAt >= 10000) {
            void sendProgress();
        }
    }, options);
    video.addEventListener('ended', () => {
        void sendProgress();
        void send('ended');
    }, options);
    document.addEventListener('visibilitychange', () => {
        if (document.hidden && !video.paused) {
            void sendProgress();
            void send('interrupted');
        } else if (!document.hidden && !video.paused) {
            void send('resume');
        }
    }, options);
    window.addEventListener('pagehide', () => {
        if (!video.paused && !video.ended) {
            void sendProgress();
            void send('interrupted');
        }
    }, { once: true, signal: controller.signal });

    return {
        recordCheckpoint: checkpointId => send('checkpoint', checkpointId),
        recordCheckpointSkipped: checkpointId => send('checkpoint_skipped', checkpointId),
        stop: () => {
            if (!video.paused && !video.ended) {
                void sendProgress();
                void send('interrupted');
            }
            controller.abort();
        },
    };
}

export function attachCheckpointQuestions({
    video,
    lectureId,
    checkpoints,
    tracker,
    prompt,
    request,
    preview = false,
    notify = () => {},
}) {
    const answered = new Set(preview
        ? []
        : checkpoints.filter(item => item.response).map(item => item.id));
    const skipped = new Set();
    let active = null;

    const resume = () => {
        prompt.replaceChildren();
        active = null;
        video.play().catch(error => notify(`Video could not resume: ${error.message}`, 'error'));
    };
    const renderCompletion = (checkpoint, text) => {
        const section = makeElement('section', 'course-checkpoint-card');
        section.setAttribute('role', 'status');
        section.appendChild(makeElement('p', '', text));
        if (preview) {
            section.appendChild(makeElement('p', 'muted small', 'Preview only. No student response was saved.'));
        } else {
            section.appendChild(makeElement('p', 'muted small', 'Your answer is stored for course learning analytics.'));
        }
        const continueButton = makeElement('button', 'button', 'Continue video');
        continueButton.type = 'button';
        continueButton.addEventListener('click', resume);
        section.appendChild(continueButton);
        prompt.replaceChildren(section);
        continueButton.focus();
        answered.add(checkpoint.id);
    };
    const activate = checkpoint => {
        if (!checkpoint || active) return;
        active = checkpoint.id;
        if (!preview) void tracker.recordCheckpoint(checkpoint.id);
        video.pause();

        const section = makeElement('section', 'course-checkpoint-card');
        section.setAttribute('role', preview ? 'group' : 'dialog');
        if (!preview) section.setAttribute('aria-modal', 'true');
        const headingId = `course-checkpoint-title-${checkpoint.id}`;
        section.setAttribute('aria-labelledby', headingId);
        const heading = makeElement(
            'h3',
            '',
            `Quick question · ${Math.floor(checkpoint.position_seconds)}s`,
        );
        heading.id = headingId;
        section.append(heading, makeElement('p', '', checkpoint.prompt));

        const form = document.createElement('form');
        const fieldset = document.createElement('fieldset');
        fieldset.appendChild(makeElement('legend', '', 'Choose one answer'));
        checkpoint.options.forEach((option, index) => {
            const label = makeElement('label', 'choice-row');
            const radio = document.createElement('input');
            radio.type = 'radio';
            radio.name = `checkpoint-answer-${checkpoint.id}`;
            radio.value = option;
            radio.required = true;
            label.append(radio, document.createTextNode(option));
            fieldset.appendChild(label);
        });
        form.appendChild(fieldset);

        const buttons = makeElement('div', 'row');
        const submit = makeElement('button', 'button primary', 'Submit response');
        submit.type = 'submit';
        buttons.appendChild(submit);
        if (checkpoint.allow_skip) {
            const skip = makeElement('button', 'button', 'Skip and continue');
            skip.type = 'button';
            skip.addEventListener('click', async () => {
                skip.disabled = true;
                if (!preview) await tracker.recordCheckpointSkipped(checkpoint.id);
                skipped.add(checkpoint.id);
                resume();
            });
            buttons.appendChild(skip);
        }
        form.appendChild(buttons);
        form.addEventListener('submit', async event => {
            event.preventDefault();
            const answer = new FormData(form).get(`checkpoint-answer-${checkpoint.id}`);
            submit.disabled = true;
            if (preview) {
                renderCompletion(checkpoint, 'Preview response selected.');
                return;
            }
            try {
                const result = await request(
                    `/lectures/${lectureId}/checkpoints/${checkpoint.id}/responses`,
                    { method: 'POST', body: JSON.stringify({ answer }) },
                );
                renderCompletion(
                    checkpoint,
                    result.is_correct ? 'Correct response.' : 'Response recorded; review this concept if needed.',
                );
            } catch (error) {
                submit.disabled = false;
                notify(error.message, 'error');
            }
        });
        section.appendChild(form);
        prompt.replaceChildren(section);
        if (!preview) section.querySelector('input[type="radio"]')?.focus();
    };
    const checkTimestamp = () => {
        if (active) return;
        const checkpoint = checkpoints.find(item =>
            !answered.has(item.id)
            && !skipped.has(item.id)
            && video.currentTime >= item.position_seconds,
        );
        if (checkpoint) activate(checkpoint);
    };
    const preventPlaybackWhileQuestionIsActive = () => {
        if (active) video.pause();
    };
    video.addEventListener('timeupdate', checkTimestamp);
    video.addEventListener('seeked', checkTimestamp);
    video.addEventListener('play', preventPlaybackWhileQuestionIsActive);

    return {
        show: checkpointId => {
            if (!preview) return;
            const checkpoint = checkpoints.find(item => item.id === checkpointId);
            if (!checkpoint) return;
            active = null;
            answered.delete(checkpoint.id);
            skipped.delete(checkpoint.id);
            prompt.replaceChildren();
            video.pause();
            video.currentTime = checkpoint.position_seconds;
            activate(checkpoint);
        },
        dispose: () => {
            video.removeEventListener('timeupdate', checkTimestamp);
            video.removeEventListener('seeked', checkTimestamp);
            video.removeEventListener('play', preventPlaybackWhileQuestionIsActive);
            prompt.replaceChildren();
        },
    };
}
