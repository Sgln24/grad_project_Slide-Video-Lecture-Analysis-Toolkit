import { state } from './main.js';
import { elements } from './elements.js';

function selectedQuestionTypes() {
    return [...document.querySelectorAll('input[name="quizQuestionType"]:checked')]
        .map(input => input.value);
}

function renderQuiz(quiz, container, videoSummary = '') {
    const heading = document.createElement('h3');
    heading.textContent = `Saved quiz · ${quiz.questions.length} questions`;
    const metadata = document.createElement('p');
    metadata.className = 'quiz-generator-metadata';
    metadata.textContent = `${quiz.difficulty} · ${quiz.language.toUpperCase()} · ${quiz.provider} / ${quiz.model}`;
    const carousel = document.createElement('section');
    carousel.className = 'quiz-generator-carousel';
    carousel.setAttribute('role', 'region');
    carousel.setAttribute('aria-roledescription', 'carousel');
    carousel.setAttribute('aria-label', 'Quiz questions and video summary');
    const slides = [];

    if (videoSummary) {
        const slide = document.createElement('article');
        slide.className = 'quiz-generator-slide quiz-generator-summary-slide';
        slide.setAttribute('role', 'group');
        slide.setAttribute('aria-roledescription', 'slide');
        slide.setAttribute('aria-label', 'Video summary');
        const summaryHeading = document.createElement('h4');
        summaryHeading.textContent = 'Video summary';
        const summary = document.createElement('p');
        summary.textContent = videoSummary;
        slide.append(summaryHeading, summary);
        slides.push(slide);
    }

    quiz.questions.forEach((question, index) => {
        const item = document.createElement('article');
        item.className = 'quiz-generator-slide';
        item.setAttribute('role', 'group');
        item.setAttribute('aria-roledescription', 'slide');
        item.setAttribute('aria-label', `Question ${index + 1} of ${quiz.questions.length}`);
        const title = document.createElement('p');
        title.className = 'quiz-generator-question';
        title.textContent = question.question;
        const timestamp = document.createElement('button');
        timestamp.type = 'button';
        timestamp.className = 'quiz-generator-timestamp';
        timestamp.textContent = `Jump to ${question.timestamp_formatted}`;
        timestamp.addEventListener('click', () => {
            if (elements.videoPlayer) {
                elements.videoPlayer.currentTime = Number(question.timestamp_start) || 0;
            }
        });
        const evidence = document.createElement('small');
        evidence.textContent = `Source: ${question.source_type.replace('_', ' ')}`;
        item.append(title, timestamp, document.createTextNode(' '), evidence);

        if (question.options?.length) {
            const options = document.createElement('ul');
            for (const option of question.options) {
                const row = document.createElement('li');
                row.textContent = `${option.option_id}. ${option.text}`;
                options.appendChild(row);
            }
            item.appendChild(options);
        }

        const answer = document.createElement('p');
        answer.className = 'quiz-generator-answer';
        answer.textContent = `Answer: ${question.correct_answer}`;
        const explanation = document.createElement('p');
        explanation.textContent = question.explanation;
        item.append(answer, explanation);
        slides.push(item);
    });

    const viewport = document.createElement('div');
    viewport.className = 'quiz-generator-viewport';
    viewport.append(...slides);
    const controls = document.createElement('div');
    controls.className = 'quiz-generator-carousel-controls';
    const previous = document.createElement('button');
    previous.type = 'button';
    previous.className = 'btn btn-secondary';
    previous.textContent = 'Previous';
    previous.setAttribute('aria-label', 'Previous quiz item');
    const position = document.createElement('span');
    position.className = 'quiz-generator-carousel-position';
    position.setAttribute('aria-live', 'polite');
    const next = document.createElement('button');
    next.type = 'button';
    next.className = 'btn btn-secondary';
    next.textContent = 'Next';
    next.setAttribute('aria-label', 'Next quiz item');

    let activeSlide = 0;
    const updateCarousel = () => {
        slides.forEach((slide, index) => { slide.hidden = index !== activeSlide; });
        previous.disabled = activeSlide === 0;
        next.disabled = activeSlide === slides.length - 1;
        position.textContent = `${activeSlide + 1} of ${slides.length}`;
    };
    previous.addEventListener('click', () => {
        if (activeSlide > 0) {
            activeSlide -= 1;
            updateCarousel();
        }
    });
    next.addEventListener('click', () => {
        if (activeSlide < slides.length - 1) {
            activeSlide += 1;
            updateCarousel();
        }
    });
    controls.append(previous, position, next);
    carousel.append(viewport, controls);
    updateCarousel();
    container.replaceChildren(heading, metadata, carousel);
}

export function initQuizGenerator() {
    const form = document.getElementById('quizGeneratorForm');
    const generateButton = document.getElementById('quizGenerateBtn');
    const status = document.getElementById('quizGeneratorStatus');
    const result = document.getElementById('quizGeneratorResult');
    const chapterOptions = document.getElementById('quizChapterOptions');
    const chapterSummary = document.getElementById('quizChapterSummary');
    if (!form || !generateButton || !status || !result || !chapterOptions || !chapterSummary) return;

    let activeVideoId = null;
    let loadGeneration = 0;
    let summaryLoadGeneration = 0;
    let activeQuiz = null;
    let activeSummary = '';
    let activeSummaryKey = null;

    const selectedChapters = () => [...chapterOptions.querySelectorAll('.quiz-chapter-choice:checked')];
    const summaryContext = () => ({
        video_id: state.currentVideoId,
        transcript: state.currentTranscript || [],
        transcript_language: state.currentTranslationLanguage || '',
    });
    const summaryContextKey = context => JSON.stringify([
        context.video_id,
        context.transcript_language,
        context.transcript.map(item => item?.text || ''),
    ]);
    const renderActiveQuiz = () => {
        if (activeQuiz) renderQuiz(activeQuiz, result, activeSummary);
    };

    const loadSavedSummary = async () => {
        const context = summaryContext();
        const key = summaryContextKey(context);
        if (key === activeSummaryKey) return;
        activeSummaryKey = key;
        activeSummary = '';
        renderActiveQuiz();
        const generation = ++summaryLoadGeneration;
        if (!context.video_id || !context.transcript.some(
            item => typeof item?.text === 'string' && item.text.trim(),
        )) return;
        try {
            const response = await fetch(
                `/video_summary/${encodeURIComponent(context.video_id)}/load`,
                {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(context),
                },
            );
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || `Could not load video summary (${response.status}).`);
            if (generation !== summaryLoadGeneration || key !== summaryContextKey(summaryContext())) return;
            activeSummary = data.exists ? String(data.summary || '') : '';
            renderActiveQuiz();
        } catch (error) {
            if (generation === summaryLoadGeneration && key === summaryContextKey(summaryContext())) {
                status.textContent = `Could not load the video summary: ${error.message}`;
            }
        }
    };

    const updateChapterSummary = () => {
        const selected = selectedChapters();
        chapterSummary.textContent = selected.length === 0
            ? 'All chapters'
            : selected.length === 1
                ? selected[0].dataset.title
                : `${selected.length} chapters selected`;
    };

    const updateChapters = () => {
        const chapters = Array.isArray(state.videoChapters) ? state.videoChapters : [];
        const previous = new Set(selectedChapters().map(input => input.value));
        chapterOptions.replaceChildren();

        const allLabel = document.createElement('label');
        allLabel.className = 'quiz-generator-chapter-option';
        const allCheckbox = document.createElement('input');
        allCheckbox.type = 'checkbox';
        allCheckbox.className = 'quiz-chapter-all';
        allCheckbox.checked = previous.size === 0;
        allLabel.append(allCheckbox, document.createTextNode('All chapters'));
        allCheckbox.addEventListener('change', () => {
            if (allCheckbox.checked) {
                selectedChapters().forEach(input => { input.checked = false; });
            } else if (selectedChapters().length === 0) allCheckbox.checked = true;
            updateChapterSummary();
        });
        chapterOptions.appendChild(allLabel);

        chapters.forEach((chapter, index) => {
            const title = String(chapter.title || chapter.name || `Chapter ${index + 1}`);
            const value = String(chapter.id ?? title);
            const label = document.createElement('label');
            label.className = 'quiz-generator-chapter-option';
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.className = 'quiz-chapter-choice';
            checkbox.value = value;
            checkbox.dataset.title = title;
            checkbox.checked = previous.has(value);
            const chapterLabel = chapter.timestamp ? `${chapter.timestamp} · ${title}` : title;
            label.append(checkbox, document.createTextNode(chapterLabel));
            checkbox.addEventListener('change', () => {
                if (checkbox.checked) allCheckbox.checked = false;
                else if (selectedChapters().length === 0) allCheckbox.checked = true;
                updateChapterSummary();
            });
            chapterOptions.appendChild(label);
        });
        allCheckbox.checked = selectedChapters().length === 0;
        updateChapterSummary();
    };

    const updateAvailability = () => {
        const hasVideo = Boolean(state.currentVideoId);
        const hasContext = Boolean(state.currentTranscript?.length || state.videoScenes?.length);
        generateButton.disabled = !hasVideo || !hasContext;
        if (!hasVideo) status.textContent = 'Load a video to generate and save its quiz.';
        else if (!hasContext) status.textContent = 'Load a transcript or slide analysis before generating questions.';
        else if ([
            'Load a video to generate and save its quiz.',
            'Load a transcript or slide analysis before generating questions.',
        ].includes(status.textContent)) status.textContent = '';
    };

    const loadSavedQuiz = async () => {
        const videoId = state.currentVideoId;
        activeVideoId = videoId;
        const generation = ++loadGeneration;
        result.replaceChildren();
        activeQuiz = null;
        activeSummary = '';
        activeSummaryKey = null;
        void loadSavedSummary();
        if (!videoId) {
            status.textContent = 'Load a video to generate and save its quiz.';
            return;
        }
        status.textContent = 'Checking for a saved quiz...';
        try {
            const response = await fetch(`/quiz/${encodeURIComponent(videoId)}`);
            if (generation !== loadGeneration || state.currentVideoId !== videoId) return;
            if (response.status === 404) {
                status.textContent = 'No saved quiz for this video yet.';
                return;
            }
            if (!response.ok) {
                const data = await response.json().catch(() => ({}));
                throw new Error(data.detail || `Could not load saved quiz (${response.status}).`);
            }
            activeQuiz = await response.json();
            renderActiveQuiz();
            status.textContent = 'Saved quiz loaded.';
        } catch (error) {
            if (generation === loadGeneration && state.currentVideoId === videoId) {
                status.textContent = error.message;
            }
        }
        updateAvailability();
    };

    form.addEventListener('submit', async event => {
        event.preventDefault();
        const videoId = state.currentVideoId;
        const questionTypes = selectedQuestionTypes();
        if (!videoId) {
            status.textContent = 'Load a video before generating a quiz.';
            return;
        }
        if (!questionTypes.length) {
            status.textContent = 'Choose at least one question type.';
            return;
        }

        const previousQuiz = result.firstElementChild ? result.cloneNode(true) : null;
        generateButton.disabled = true;
        status.textContent = 'Generating questions from transcript and slide evidence...';
        try {
            const response = await fetch('/quiz/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    video_id: videoId,
                    question_count: Number(document.getElementById('quizQuestionCount').value),
                    question_types: questionTypes,
                    difficulty: document.getElementById('quizDifficulty').value,
                    language: document.getElementById('quizLanguage').value,
                    chapter_scope: selectedChapters().map(input => input.value),
                    transcript_segments: state.currentTranscript || [],
                    chapters: state.videoChapters || [],
                }),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || `Quiz generation failed (${response.status}).`);
            if (state.currentVideoId !== videoId) return;
            activeQuiz = data;
            renderActiveQuiz();
            status.textContent = `Quiz generated and saved for this video (${data.provider} / ${data.model}).`;
        } catch (error) {
            if (state.currentVideoId === videoId) {
                status.textContent = error.message;
                if (previousQuiz) result.replaceChildren(...previousQuiz.childNodes);
            }
        } finally {
            updateAvailability();
        }
    });

    document.addEventListener('videoSelectionChanged', () => {
        chapterOptions.replaceChildren();
        updateChapters();
        void loadSavedQuiz();
        updateAvailability();
    });
    document.addEventListener('transcriptUpdated', () => {
        void loadSavedSummary();
        updateAvailability();
    });
    document.addEventListener('videoSummaryUpdated', event => {
        if (event.detail?.videoId !== state.currentVideoId) return;
        ++summaryLoadGeneration;
        activeSummaryKey = summaryContextKey(summaryContext());
        activeSummary = String(event.detail.summary || '');
        renderActiveQuiz();
    });
    document.addEventListener('chaptersUpdated', updateChapters);
    document.addEventListener('slidesUpdated', updateAvailability);
    updateChapters();
    if (state.currentVideoId !== activeVideoId) void loadSavedQuiz();
    updateAvailability();
}
