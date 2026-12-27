// The ClipperVX page. One screen at a time: pick a video, set it up, watch it work, take the clips.
(function () {
    'use strict';

    const $ = (id) => document.getElementById(id);
    const VIDEO_ENDINGS = ['.mp4', '.mkv', '.mov', '.webm', '.avi', '.m4v'];
    const MAX_UPLOAD = 2 * 1024 ** 3;
    const HISTORY_SHOWN = 5;
    const PROVIDER_NAMES = { gemini: 'Google Gemini', openai: 'OpenAI', antigravity: 'Antigravity' };

    // Saved between visits. A browser can refuse storage, and the page has to work anyway.
    const saved = {
        get(key, usual = '') {
            try { return localStorage.getItem(key) ?? usual; } catch { return usual; }
        },
        set(key, value) {
            try { localStorage.setItem(key, value); } catch { /* not kept, that is all */ }
        }
    };

    // Saved until the tab is closed, so a reload comes back to the same place
    const here = {
        get() {
            try { return JSON.parse(sessionStorage.getItem('clipper_here')) || {}; } catch { return {}; }
        },
        set(place) {
            try { sessionStorage.setItem('clipper_here', JSON.stringify(place)); } catch { /* not kept */ }
        }
    };

    const state = {
        video: null,      // { isLocal, url, path, video_id, title, duration, thumbnail, formats }
        screen: 'pick',
        jobId: null,      // the job on screen
        pollTimer: null,
        upload: null,
        captionTimer: null,
        antigravityAuth: false,
        youtubeAuth: false,
        youtubeChannel: null,
        settings: {
            geminiKey: saved.get('gemini_key'),
            openaiKey: saved.get('openai_key'),
            llmProvider: saved.get('llm_provider', 'antigravity'),
            llmModel: saved.get('llm_model', 'claude-sonnet-4-5-thinking')
        }
    };

    // Titles come from YouTube and from the AI, so they are never put in the page as code
    function esc(text) {
        return String(text ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
    }

    // ---------- Small helpers ----------

    async function api(path, options) {
        let response;
        try {
            response = await fetch(path, options);
        } catch {
            throw new Error('ClipperVX is not answering. Check that it is still running in the terminal.');
        }
        let data = {};
        try { data = await response.json(); } catch { /* not every error is JSON */ }
        if (!response.ok) {
            const error = new Error(data.error || `ClipperVX answered with error ${response.status}.`);
            error.status = response.status;
            throw error;
        }
        return data;
    }

    const send = (path, body) => api(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    });

    const show = (id, visible) => $(id).classList.toggle('hidden', !visible);

    function sayError(id, message) {
        $(id).textContent = message || '';
        show(id, Boolean(message));
    }

    function clock(seconds) {
        const all = Math.max(0, Math.round(seconds || 0));
        const h = Math.floor(all / 3600), m = Math.floor(all / 60) % 60, s = String(all % 60).padStart(2, '0');
        return h ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`;
    }

    const isRunning = (job) => job.status === 'started' || job.status === 'processing';

    const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;

    // The long answers of yt-dlp and FFmpeg start with parts that help nobody
    function readable(message) {
        return String(message || 'Something went wrong.')
            .replace(/\u001b\[[0-9;]*m/g, '')
            .replace(/^yt-dlp error:\s*/i, '')
            .replace(/^(WARNING:.*\n)+/, '')
            .replace(/^ERROR:\s*(\[[^\]]+\]\s*[\w-]+:\s*)?/, '')
            .replace(/(\S)\s+\[[^\]]+ @ [0-9a-f]+\][^]*$/i, '$1')
            .trim();
    }

    function thumbnailOf(video) {
        if (video.thumbnail) return video.thumbnail;
        return /^local_\w+$/.test(video.video_id || '') ? `/thumbnails/${video.video_id}/thumbnail.jpg` : '';
    }

    // ---------- Screens ----------

    const SCREENS = {
        pick: ['source-section', 'history-section'],
        ready: ['video-info', 'options-section'],
        busy: ['video-info', 'progress-section', 'history-section'],
        failed: ['video-info', 'progress-section', 'history-section'],
        done: ['results-section', 'history-section']
    };

    function go(screen, focusOn) {
        const visible = SCREENS[screen];
        state.screen = screen;
        for (const id of new Set(Object.values(SCREENS).flat())) show(id, visible.includes(id));
        if (!$('history-list').children.length) show('history-section', false);

        document.querySelectorAll('.clip-video').forEach(video => video.pause());
        show('change-video-btn', screen === 'ready');
        show('progress-running', screen === 'busy');
        show('stop-btn', screen === 'busy');
        show('progress-failed', screen === 'failed');
        moveCaption(screen === 'ready');
        if (screen !== 'busy') stopPolling();
        document.title = 'ClipperVX';

        if (focusOn) {
            window.scrollTo(0, 0);
            $(focusOn).focus({ preventScroll: true });
        }
    }

    function startOver() {
        state.video = null;
        state.jobId = null;
        here.set({});
        sayError('url-error');
        sayError('upload-error');
        go('pick');
        window.scrollTo(0, 0);
        const isLocal = $('tab-local').getAttribute('aria-selected') === 'true';
        $(isLocal ? 'file-input' : 'url-input').focus({ preventScroll: true });
        loadHistory();
    }

    // ---------- 1. Pick a video ----------

    function switchTab(name, focus) {
        for (const tab of document.querySelectorAll('.tab')) {
            const active = tab.dataset.tab === name;
            tab.classList.toggle('active', active);
            tab.setAttribute('aria-selected', active);
            tab.tabIndex = active ? 0 : -1;
            $(`${tab.dataset.tab}-tab`).classList.toggle('active', active);
            if (active && focus) tab.focus();
        }
        saved.set('source_tab', name);
    }

    async function fetchVideo(event) {
        event.preventDefault();
        const button = $('fetch-btn');
        const url = $('url-input').value.trim();
        if (button.disabled) return;
        if (!url) {
            sayError('url-error', 'Paste a YouTube link first.');
            $('url-input').focus();
            return;
        }

        sayError('url-error');
        button.disabled = true;
        button.textContent = 'Looking...';
        $('url-status').textContent = 'Asking YouTube about this video. It can take half a minute.';
        try {
            const video = await send('/api/video-info', { url });
            useVideo({ ...video, isLocal: false, url }, true);
        } catch (error) {
            const wrongLink = error.status === 400;
            const reason = readable(error.message);
            sayError('url-error', wrongLink ? 'This does not look like a link to a YouTube video.'
                : reason === 'Failed to fetch video info' ? 'YouTube gave no answer. Check your internet connection and try again.' : reason);
            $('url-input').focus();
        } finally {
            button.disabled = false;
            button.textContent = 'Get video';
            $('url-status').textContent = '';
        }
    }

    function uploadFile(file) {
        if (!file || state.upload) return;
        const isVideo = VIDEO_ENDINGS.some(ending => file.name.toLowerCase().endsWith(ending));
        if (!isVideo) return sayError('upload-error', `${file.name} is not a video ClipperVX can open. Use MP4, MKV, MOV, WebM, AVI or M4V.`);
        if (file.size > MAX_UPLOAD) return sayError('upload-error', `${file.name} is larger than 2 GB.`);
        if (!file.size) return sayError('upload-error', `${file.name} is empty.`);

        sayError('upload-error');
        show('upload-zone', false);
        show('upload-progress', true);
        uploadPercent(0);

        const form = new FormData();
        form.append('video', file);
        const request = state.upload = new XMLHttpRequest();

        const finish = (message) => {
            state.upload = null;
            show('upload-zone', true);
            show('upload-progress', false);
            sayError('upload-error', message);
        };

        request.upload.addEventListener('progress', (event) => {
            if (event.lengthComputable) uploadPercent(event.loaded / event.total * 100);
        });
        request.addEventListener('load', () => {
            let data = {};
            try { data = JSON.parse(request.responseText); } catch { /* not every error is JSON */ }
            if (request.status !== 200) return finish(data.error || `The upload failed with error ${request.status}.`);
            if (!data.duration) return finish(`${file.name} could not be read. It may be damaged, or FFmpeg is not installed.`);
            finish();
            useVideo({ ...data, isLocal: true }, true);
        });
        request.addEventListener('error', () => finish('The upload was cut off. Check that ClipperVX is still running in the terminal.'));
        request.addEventListener('abort', () => finish());

        request.open('POST', '/api/upload');
        request.send(form);
    }

    function uploadPercent(percent) {
        const whole = Math.round(percent);
        $('upload-fill').style.width = `${whole}%`;
        $('upload-bar').setAttribute('aria-valuenow', whole);
        const words = whole < 100 ? 'Copying the video' : 'Reading the video';
        if ($('upload-status').textContent !== words) $('upload-status').textContent = words;
    }

    // ---------- 2. Options ----------

    function useVideo(video, focus) {
        state.video = video;
        state.jobId = null;
        here.set({ video });
        fillVideoCard(video);
        fillQuality(video);
        sayError('options-error');
        showPicker();
        go('ready', focus && 'video-title');
    }

    function fillQuality(video) {
        const formats = video.isLocal ? [] : video.formats || [];
        show('quality-option', formats.length > 0);
        $('quality-select').replaceChildren(new Option('Best available', 'best'),
            ...formats.map(format => new Option(`${format.resolution} (${format.ext})`, format.format_id)));
    }

    function fillVideoCard(video) {
        const thumbnail = thumbnailOf(video);
        show('video-preview', Boolean(thumbnail));
        for (const id of ['video-thumbnail', 'frame-back', 'frame-front']) {
            if (thumbnail) $(id).src = thumbnail;
            else $(id).removeAttribute('src');
        }
        $('video-title').textContent = video.title || 'Video';
        $('video-duration').textContent = video.duration ? clock(video.duration) : '';
        show('video-duration', Boolean(video.duration));
        $('video-source').textContent = video.isLocal ? 'Video file' : 'YouTube';
    }

    function showPicker() {
        const { llmProvider: provider, geminiKey, openaiKey } = state.settings;
        const key = { gemini: geminiKey, openai: openaiKey }[provider];
        let words = 'Built-in rules pick the moments.';
        if (provider === 'antigravity') {
            words = state.antigravityAuth
                ? 'Antigravity picks the moments. It is sent the words of the video.'
                : 'No AI is connected, so built-in rules pick the moments.';
        } else if (key) {
            words = `${PROVIDER_NAMES[provider]} picks the moments. It is sent the words of the video.`;
        } else if (provider !== 'none') {
            words = `No ${PROVIDER_NAMES[provider]} key is saved here. Unless one is set in the terminal, built-in rules pick the moments.`;
        }
        $('picker-note').textContent = words;
    }

    function checkLengths() {
        const shortest = Number($('min-length').value), longest = Number($('max-length').value);
        $('max-length').setCustomValidity(longest && longest < shortest ? 'The longest length cannot be less than the shortest.' : '');
    }

    async function loadFonts() {
        let fonts = [];
        try {
            fonts = (await api('/api/fonts')).fonts.filter(font => font.available);
        } catch (error) {
            console.error('Fonts could not be loaded:', error);
        }
        if (!fonts.length) return;

        const names = fonts.map(font => font.name);
        const wanted = saved.get('caption_font');
        const chosen = [wanted, 'Komika Axis', names[0]].find(name => names.includes(name));

        $('font-list').replaceChildren(...fonts.map(font => {
            const face = new FontFace(font.name, `url("${encodeURI(font.path)}")`);
            document.fonts.add(face);
            face.load().then(() => {
                if (document.querySelector('[name=font]:checked')?.value === font.name) useFont(font.name);
            }, () => { /* the name is then shown in the usual font */ });

            const label = document.createElement('label');
            label.className = 'font-choice';
            const input = Object.assign(document.createElement('input'), {
                type: 'radio', name: 'font', value: font.name, checked: font.name === chosen
            });
            input.addEventListener('change', () => useFont(font.name));
            const name = document.createElement('span');
            name.textContent = font.name;
            name.style.fontFamily = `"${font.name}", sans-serif`;
            label.append(input, name);
            return label;
        }));
        useFont(chosen);
    }

    function useFont(name) {
        saved.set('caption_font', name);
        const caption = $('frame-caption');
        caption.style.fontFamily = `"${name}", sans-serif`;
        // FFmpeg measures a font from its top to its bottom and a browser does not, so make up for it
        const pen = document.createElement('canvas').getContext('2d');
        pen.font = `100px "${name}"`;
        const { fontBoundingBoxAscent: up, fontBoundingBoxDescent: down } = pen.measureText('A');
        if (up + down > 0) caption.style.setProperty('--scale', 100 / (up + down));
    }

    // Lights up one word after another, the way the finished captions do
    function moveCaption(on) {
        clearInterval(state.captionTimer);
        const words = [...$('frame-caption').children];
        let now = 1;
        const light = () => words.forEach((word, i) => word.classList.toggle('said', i === now));
        light();
        if (!on || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
        state.captionTimer = setInterval(() => { now = (now + 1) % words.length; light(); }, 550);
    }

    async function makeClips(event) {
        event.preventDefault();
        const button = $('process-btn');
        if (!state.video || button.disabled) return;

        const { video, settings } = state;
        // Without a connected account the engine would open a sign-in page and wait, so use the rules
        const provider = settings.llmProvider === 'antigravity' && !state.antigravityAuth ? 'none' : settings.llmProvider;
        const options = {
            clips: Number($('clips-count').value),
            min_length: Number($('min-length').value),
            max_length: Number($('max-length').value)
        };
        saved.set('clip_options', JSON.stringify(options));

        sayError('options-error');
        button.disabled = true;
        button.textContent = 'Starting...';
        try {
            const { job_id } = await send('/api/process', {
                ...options,
                gemini_key: settings.geminiKey,
                openai_key: settings.openaiKey,
                llm_provider: provider,
                llm_model: settings.llmModel,
                video_id: video.video_id,
                title: video.title || 'Video',
                font: document.querySelector('[name=font]:checked')?.value || 'Komika Axis',
                ...(video.isLocal ? { local_path: video.path } : { url: video.url, quality: $('quality-select').value })
            });
            watch({ id: job_id, created: Date.now() / 1000, stage: 'Starting', progress: 0 }, true);
        } catch (error) {
            sayError('options-error', error.message === 'Upload the video first'
                ? 'The copy of this video is gone. Choose the file again.' : readable(error.message));
        } finally {
            button.disabled = false;
            button.textContent = 'Make clips';
        }
    }

    // ---------- 3. Progress ----------

    function watch(job, focus) {
        state.jobId = job.id;
        here.set({ video: state.video, job: job.id });
        showProgress(job);
        go('busy', focus && 'progress-stage');
        poll(0);
        loadHistory();
    }

    function stopPolling() {
        clearTimeout(state.pollTimer);
        state.pollTimer = null;
        show('connection-status', false);
    }

    function poll(wait = 1000) {
        clearTimeout(state.pollTimer);
        const jobId = state.jobId;
        state.pollTimer = setTimeout(async () => {
            let job;
            try {
                job = await api(`/api/job/${encodeURIComponent(jobId)}`);
            } catch (error) {
                if (jobId !== state.jobId || !state.pollTimer) return;
                if (error.status === 404) return fail('This job is no longer in the list', 'The list was cleared, so the page cannot follow it. Finished clips are still in the output folder.');
                show('connection-status', true);
                return poll(3000);
            }
            if (jobId !== state.jobId || !state.pollTimer) return;
            show('connection-status', false);
            if (isRunning(job)) {
                showProgress(job);
                poll();
            } else {
                showFinished(job, true);
                loadHistory();
            }
        }, wait);
    }

    function showProgress(job) {
        const percent = Math.max(0, Math.min(100, Math.round(job.progress || 0)));
        const stage = String(job.stage || 'Starting').replace(/\.+$/, '');
        if ($('progress-stage').textContent !== stage) $('progress-stage').textContent = stage;
        $('progress-fill').style.width = `${percent}%`;
        $('progress-bar').setAttribute('aria-valuenow', percent);
        $('progress-percent').textContent = `${percent}%`;
        $('progress-elapsed').textContent = clock(Date.now() / 1000 - job.created);
        $('progress-hint').textContent = /^transcribing/i.test(stage)
            ? 'Writing down every word. The first time, this also downloads the speech model (about 150 MB).' : '';
        document.title = `${percent}% - ClipperVX`;
    }

    function fail(heading, reason) {
        $('progress-stage').textContent = heading;
        $('failed-reason').textContent = reason;
        show('failed-reason', Boolean(reason));
        show('retry-btn', Boolean(state.video?.path || state.video?.url));
        go('failed', 'progress-stage');
    }

    // Opens a job that is over, whichever way it ended
    function showFinished(job, focus) {
        state.jobId = job.id;
        here.set({ video: state.video, job: job.id });
        if (job.status === 'complete' && job.clips?.length) return showResults(job, focus);
        if (job.status === 'stopped') return fail('Stopped', '');
        fail('No clips were made', readable(job.error));
    }

    async function stopJob() {
        const button = $('stop-btn');
        button.disabled = true;
        try {
            await api(`/api/job/${encodeURIComponent(state.jobId)}/stop`, { method: 'POST' });
            fail('Stopped', '');
            loadHistory();
        } catch (error) {
            // It ended in the same moment: the next look at the job shows how
            if (error.status !== 400) $('progress-hint').textContent = error.message;
        } finally {
            button.disabled = false;
        }
    }

    // ---------- 4. The clips ----------

    function showResults(job, focus) {
        const { clips } = job;
        $('results-title').textContent = plural(clips.length, 'clip');
        $('results-source').textContent = 'from ' + (job.title || job.video_id);
        show('again-btn', Boolean(state.video));

        const notes = [...(job.errors || [])];
        if (!notes.length && clips.length < job.wanted) {
            notes.push(`You asked for ${job.wanted} clips, but only ${clips.length} fit this video. A lower “Longest” can give more.`);
        }
        $('results-notes').replaceChildren(...notes.map(note => {
            const item = document.createElement('li');
            item.textContent = readable(note);
            return item;
        }));
        show('results-notes', notes.length > 0);

        $('clips-grid').replaceChildren(...clips.map((clip, index) => clipCard(job, clip, index)));
        const postAll = $('post-all-youtube-btn');
        postAll.disabled = false;
        postAll.textContent = 'Schedule all on YouTube';
        showYouTube();
        go('done', focus && 'results-title');
    }

    function clipCard(job, clip, index) {
        const path = clip.relative_path || `${job.video_id}/${clip.filename}`;
        // The number makes the browser fetch a clip again after the same video was cut a second time
        const link = esc(`/output/${path.split('/').map(encodeURIComponent).join('/')}?v=${Math.round(job.created || 0)}`);
        const text = postText(clip);
        const name = text.title || `Clip ${index + 1}`;
        const card = document.createElement('article');
        card.className = 'clip-card';
        card.innerHTML = `
            <video class="clip-video" controls playsinline preload="metadata" src="${link}" aria-label="${esc(name)}"></video>
            <div class="clip-info">
                <h3 class="clip-name">${esc(name)}</h3>
                <p class="clip-meta">${esc(clock(clip.duration))}</p>
                <p class="clip-hook">${name.includes(clip.hook) ? '' : esc(clip.hook)}</p>
                <p class="form-error hidden" role="alert"></p>
            </div>
            <div class="clip-actions">
                <a href="${link}" download="${esc(clip.filename)}" class="btn-primary">Download</a>
                <button type="button" class="btn-secondary clip-details">Post text</button>
                <button type="button" class="btn-secondary clip-post">Post to YouTube</button>
            </div>`;

        const details = card.querySelector('.clip-details');
        details.classList.toggle('hidden', !text.description && !text.hashtags);
        details.addEventListener('click', () => showDetails(text));
        card.querySelector('.clip-post').addEventListener('click', event => postClip(job.id, index, event.currentTarget));
        card.querySelector('video').addEventListener('error', () => {
            const error = card.querySelector('.form-error');
            error.textContent = 'This clip is not in the output folder any more.';
            error.classList.remove('hidden');
        });
        return card;
    }

    // Without an AI the engine only fills in placeholders, and those are not worth posting
    function postText(clip) {
        const byRules = /^Engaging segment from /.test(clip.description || '');
        return {
            title: (clip.title || '').replace(/^Clip: /, ''),
            description: byRules ? '' : clip.description || '',
            hashtags: byRules ? '' : [].concat(clip.hashtags || []).join(' ')
        };
    }

    function showDetails(text) {
        for (const field of document.querySelectorAll('[data-detail]')) {
            const value = text[field.dataset.detail];
            field.classList.toggle('hidden', !value);
            field.querySelector('input, textarea').value = value;
        }
        $('copy-status').textContent = '';
        $('details-modal').showModal();
    }

    async function copyField(button) {
        const field = $(button.dataset.copy);
        const icon = button.querySelector('use');
        try {
            if (navigator.clipboard) await navigator.clipboard.writeText(field.value);
            else {
                // Without https a browser only allows the old way
                field.select();
                if (!document.execCommand('copy')) throw new Error('refused');
            }
            icon.setAttribute('href', '#i-check');
            $('copy-status').textContent = 'Copied.';
            setTimeout(() => icon.setAttribute('href', '#i-copy'), 1500);
        } catch {
            field.select();
            $('copy-status').textContent = 'The browser did not allow copying. The text is selected, so press Ctrl+C or Cmd+C.';
        }
    }

    // ---------- History ----------

    async function loadHistory(all = false) {
        let jobs;
        try {
            jobs = (await api('/api/jobs')).jobs || [];
        } catch (error) {
            console.error('The list of earlier jobs could not be loaded:', error);
            return [];
        }
        jobs.sort((a, b) => (b.created || 0) - (a.created || 0));
        // The job that is being watched is already on screen
        const listed = state.screen === 'busy' ? jobs.filter(job => job.id !== state.jobId) : jobs;
        const shown = all ? listed : listed.slice(0, HISTORY_SHOWN);
        $('history-list').replaceChildren(...shown.map(historyItem));
        $('history-more').textContent = `Show all ${listed.length}`;
        show('history-more', shown.length < listed.length);
        show('clear-history-btn', !jobs.some(isRunning));
        show('history-section', listed.length > 0 && SCREENS[state.screen].includes('history-section'));
        return jobs;
    }

    function historyItem(job) {
        const words = {
            complete: plural(job.clips?.length || 0, 'clip'),
            error: 'Failed',
            stopped: 'Stopped'
        }[job.status] || `${Math.round(job.progress || 0)}%`;
        const when = job.created
            ? new Date(job.created * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }) : '';

        const item = document.createElement('li');
        item.innerHTML = `
            <button type="button" class="history-item">
                <span class="history-item-info">
                    <span class="history-item-title">${esc(job.title || job.video_id || job.id)}</span>
                    <span class="history-item-meta">${esc(when)}</span>
                </span>
                <span class="history-item-status ${esc(job.status)}">${esc(words)}</span>
            </button>`;
        item.firstElementChild.addEventListener('click', () => {
            if (job.id !== state.jobId) {
                state.video = null;
                fillVideoCard({ video_id: job.video_id, title: job.title, isLocal: /^local_/.test(job.video_id || '') });
            }
            if (isRunning(job)) watch(job, true);
            else showFinished(job, true);
        });
        return item;
    }

    async function clearHistory() {
        if (!confirm('Clear this list? The clips stay in the output folder.')) return;
        try {
            await api('/api/jobs', { method: 'DELETE' });
            $('history-list').replaceChildren();
            show('history-section', false);
        } catch (error) {
            alert(error.message);
        }
    }

    // ---------- Settings ----------

    function openSettings() {
        $('gemini-key').value = state.settings.geminiKey;
        $('openai-key').value = state.settings.openaiKey;
        $('llm-provider').value = state.settings.llmProvider;
        showProvider();
        showAntigravity();
        showYouTube();
        $('settings-modal').showModal();
    }

    function saveSettings(event) {
        event.preventDefault();
        state.settings = {
            geminiKey: $('gemini-key').value.trim(),
            openaiKey: $('openai-key').value.trim(),
            llmProvider: $('llm-provider').value,
            llmModel: $('llm-model').value || state.settings.llmModel
        };
        saved.set('gemini_key', state.settings.geminiKey);
        saved.set('openai_key', state.settings.openaiKey);
        saved.set('llm_provider', state.settings.llmProvider);
        saved.set('llm_model', state.settings.llmModel);
        showPicker();
        $('settings-modal').close();
    }

    function showProvider() {
        const provider = $('llm-provider').value;
        $('provider-hint').textContent = {
            none: 'Free, and nothing leaves this computer. Titles and hashtags are only written when an AI is used.',
            antigravity: 'Free, but not an official way in. Google can change or block it.'
        }[provider] || '';
        show('antigravity-auth-group', provider === 'antigravity');
        show('gemini-key-group', provider === 'gemini');
        show('openai-key-group', provider === 'openai');
        show('model-group', provider !== 'none');
        if (provider !== 'none') loadModels(provider);
    }

    async function loadModels(provider) {
        try {
            const { models } = await api(`/api/models?provider=${encodeURIComponent(provider)}`);
            if ($('llm-provider').value !== provider) return;
            $('llm-model').replaceChildren(...models.map(model => new Option(model.name, model.id)));
            if (models.some(model => model.id === state.settings.llmModel)) $('llm-model').value = state.settings.llmModel;
        } catch (error) {
            $('provider-hint').textContent = error.message;
        }
    }

    function showAntigravity(message) {
        $('antigravity-auth-btn').textContent = state.antigravityAuth ? 'Sign out' : 'Sign in with Google';
        $('auth-status').textContent = message || (state.antigravityAuth ? 'Signed in.' : 'Not signed in.');
        $('auth-status').classList.toggle('good', state.antigravityAuth && !message);
        $('auth-status').classList.toggle('bad', Boolean(message));
        showPicker();
    }

    async function checkAntigravity() {
        try {
            state.antigravityAuth = Boolean((await api('/api/auth/antigravity/status')).authenticated);
        } catch (error) {
            console.error('The Antigravity account could not be checked:', error);
        }
        showAntigravity();
    }

    async function switchAntigravity() {
        const button = $('antigravity-auth-btn');
        const leaving = state.antigravityAuth;
        if (leaving && !confirm('Sign out of Antigravity?')) return;

        button.disabled = true;
        $('auth-status').classList.remove('good', 'bad');
        $('auth-status').textContent = leaving ? 'Signing out.' : 'Finish signing in on the page that opened in your browser. It waits two minutes.';
        try {
            await api(leaving ? '/api/auth/antigravity/logout' : '/api/auth/antigravity', { method: 'POST' });
            state.antigravityAuth = !leaving;
            showAntigravity();
        } catch (error) {
            showAntigravity(error.message);
        } finally {
            button.disabled = false;
        }
    }

    // ---------- YouTube ----------

    function showYouTube(message) {
        const channel = state.youtubeChannel?.title;
        $('youtube-auth-btn').textContent = state.youtubeAuth ? 'Disconnect YouTube' : 'Connect YouTube';
        $('youtube-auth-status').textContent = message || (state.youtubeAuth
            ? `Connected${channel ? ` to ${channel}` : ''}.` : 'Only needed to post clips from this page.');
        $('youtube-auth-status').classList.toggle('good', state.youtubeAuth && !message);
        $('youtube-auth-status').classList.toggle('bad', Boolean(message));
        show('post-all-youtube-btn', state.youtubeAuth);
        document.querySelectorAll('.clip-post').forEach(button => button.classList.toggle('hidden', !state.youtubeAuth));
    }

    async function checkYouTube() {
        try {
            const data = await api('/api/auth/youtube/status');
            state.youtubeAuth = Boolean(data.authenticated);
            state.youtubeChannel = data.channel || null;
        } catch (error) {
            console.error('The YouTube account could not be checked:', error);
        }
        showYouTube();
    }

    async function switchYouTube() {
        const button = $('youtube-auth-btn');
        const leaving = state.youtubeAuth;
        if (leaving && !confirm('Disconnect YouTube?')) return;

        button.disabled = true;
        try {
            if (leaving) {
                await api('/api/auth/youtube/logout', { method: 'POST' });
                state.youtubeAuth = false;
                state.youtubeChannel = null;
                showYouTube();
            } else {
                window.location.href = (await api('/api/auth/youtube/url')).url;
            }
        } catch (error) {
            showYouTube(/client secrets/i.test(error.message)
                ? 'YouTube needs your own client_secrets.json in the configs folder first. The README explains how.' : error.message);
        } finally {
            button.disabled = false;
        }
    }

    async function postClip(jobId, index, button) {
        if (!confirm('Post this clip to your YouTube channel? It is posted as unlisted.')) return;
        const error = button.closest('.clip-card').querySelector('.form-error');
        error.classList.add('hidden');
        button.disabled = true;
        button.textContent = 'Posting...';
        try {
            const { video_id } = await send('/api/youtube/upload', { job_id: jobId, clip_index: index });
            const link = document.createElement('a');
            Object.assign(link, {
                className: 'btn-secondary clip-post', target: '_blank', rel: 'noopener',
                href: `https://youtu.be/${encodeURIComponent(video_id)}`, textContent: 'Open on YouTube'
            });
            button.replaceWith(link);
        } catch (failure) {
            error.textContent = readable(failure.message);
            error.classList.remove('hidden');
            button.disabled = false;
            button.textContent = 'Post to YouTube';
        }
    }

    async function postAll() {
        if (!confirm('Schedule all these clips on YouTube? The first goes public in about an hour, then one every hour.')) return;
        const button = $('post-all-youtube-btn');
        const notes = $('results-notes');
        button.disabled = true;
        button.textContent = 'Scheduling...';
        let lines;
        try {
            const { uploads } = await send('/api/youtube/upload_all', { job_id: state.jobId });
            lines = uploads.map(upload => `${upload.filename} goes public ${new Date(upload.scheduled_for).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}`);
            button.textContent = 'Scheduled';
        } catch (error) {
            lines = [readable(error.message)];
            button.disabled = false;
            button.textContent = 'Schedule all on YouTube';
        }
        notes.replaceChildren(...lines.map(line => Object.assign(document.createElement('li'), { textContent: line })));
        show('results-notes', true);
    }

    // ---------- Start ----------

    // Back to where the page was before a reload, or to a job that is still running
    async function comeBack() {
        const { video, job: jobId } = here.get();
        const jobs = await loadHistory();
        if (state.video || state.upload) return; // already busy with something new
        const job = jobs.find(one => one.id === jobId)
            || (!video && jobs.find(isRunning));
        if (job) {
            state.video = video || null;
            fillVideoCard(video || { video_id: job.video_id, title: job.title, isLocal: /^local_/.test(job.video_id || '') });
            if (isRunning(job)) watch(job);
            else showFinished(job);
        } else if (video) {
            useVideo(video);
        }
    }

    function init() {
        switchTab(saved.get('source_tab') === 'local' ? 'local' : 'youtube');
        try {
            const options = JSON.parse(saved.get('clip_options', '{}'));
            for (const [id, value] of [['clips-count', options.clips], ['min-length', options.min_length], ['max-length', options.max_length]]) {
                if (Number.isInteger(value)) $(id).value = value;
            }
        } catch { /* the usual values stay */ }

        const tabs = [...document.querySelectorAll('.tab')];
        tabs.forEach((tab, i) => {
            tab.addEventListener('click', () => switchTab(tab.dataset.tab));
            tab.addEventListener('keydown', (event) => {
                if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') switchTab(tabs[1 - i].dataset.tab, true);
            });
        });

        $('url-form').addEventListener('submit', fetchVideo);
        $('file-input').addEventListener('change', (event) => {
            uploadFile(event.target.files[0]);
            event.target.value = ''; // so the same file can be chosen again
        });
        $('upload-cancel').addEventListener('click', () => state.upload?.abort());

        // A video dropped anywhere counts, and never makes the browser leave the page
        const picking = () => !$('source-section').classList.contains('hidden');
        document.addEventListener('dragover', (event) => {
            event.preventDefault();
            if (picking() && event.dataTransfer.types.includes('Files')) {
                switchTab('local');
                $('upload-zone').classList.add('dragover');
            }
        });
        document.addEventListener('dragleave', (event) => {
            if (!event.relatedTarget) $('upload-zone').classList.remove('dragover');
        });
        document.addEventListener('drop', (event) => {
            event.preventDefault();
            $('upload-zone').classList.remove('dragover');
            if (picking()) uploadFile(event.dataTransfer.files[0]);
        });

        $('change-video-btn').addEventListener('click', startOver);
        $('failed-new-btn').addEventListener('click', startOver);
        $('new-btn').addEventListener('click', startOver);
        $('again-btn').addEventListener('click', () => useVideo(state.video, true));
        $('retry-btn').addEventListener('click', () => useVideo(state.video, true));
        $('min-length').addEventListener('input', checkLengths);
        $('max-length').addEventListener('input', checkLengths);
        checkLengths();
        $('options-form').addEventListener('submit', makeClips);
        $('stop-btn').addEventListener('click', stopJob);
        for (const id of ['video-thumbnail', 'frame-back', 'frame-front']) {
            $(id).addEventListener('error', () => {
                $(id).removeAttribute('src');
                show('video-preview', false);
            });
        }

        $('clear-history-btn').addEventListener('click', clearHistory);
        $('history-more').addEventListener('click', () => loadHistory(true));

        $('theme-toggle').addEventListener('click', () => {
            const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
            document.documentElement.dataset.theme = next;
            saved.set('theme', next);
        });
        $('settings-btn').addEventListener('click', openSettings);
        $('picker-change').addEventListener('click', openSettings);
        $('settings-form').addEventListener('submit', saveSettings);
        $('llm-provider').addEventListener('change', showProvider);
        $('antigravity-auth-btn').addEventListener('click', switchAntigravity);
        $('youtube-auth-btn').addEventListener('click', switchYouTube);
        $('post-all-youtube-btn').addEventListener('click', postAll);
        document.querySelectorAll('[data-copy]').forEach(button => button.addEventListener('click', () => copyField(button)));
        document.querySelectorAll('dialog').forEach(dialog => {
            dialog.querySelectorAll('[data-close]').forEach(button => button.addEventListener('click', () => dialog.close()));
            dialog.addEventListener('mousedown', (event) => { if (event.target === dialog) dialog.close(); });
        });

        loadFonts();
        checkAntigravity();
        checkYouTube();
        comeBack();
    }

    document.addEventListener('DOMContentLoaded', init);
})();
