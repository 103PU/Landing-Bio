// ==========================================================================
// 103_PU BIO — MAIN APPLICATION CONTROLLER
// Includes: Cinematic Intro, Desktop-Only Silent Video Background,
// Audio Toggle, Refactored Discord Modal, Micro-Haptics & Visual Active States,
// Speech Bubble (Persona 103_PU), and Scroll/Tilt Cards.
// ==========================================================================

// --- 1. CINEMATIC INTRO LOGIC ---
const INTRO_KEY = 'pu_intro_seen';

function playIntro() {
    const introOverlay = document.getElementById('cinematic-intro');
    const skipBtn = document.getElementById('intro-skip');
    const body = document.body;
    let done = false;

    const onKeyDown = (e) => {
        if (done) return;
        if (e.key === ' ') {
            if (document.getElementById('discord-modal')?.classList.contains('is-open')) return;
            e.preventDefault();
            finish();
        } else if (e.key === 'Escape' || e.key === 'Enter') {
            finish();
        }
    };

    const finish = () => {
        if (done) return;
        done = true;
        document.removeEventListener('keydown', onKeyDown);
        if (introOverlay) {
            introOverlay.style.pointerEvents = 'none';
            introOverlay.classList.add('fade-out');
            setTimeout(() => { introOverlay.style.display = 'none'; }, 280);
        }
        body.classList.remove('is-loading');
        body.classList.add('loaded');
        try { sessionStorage.setItem(INTRO_KEY, '1'); } catch { /* private mode */ }
    };

    const seen = (() => { try { return sessionStorage.getItem(INTRO_KEY) === '1'; } catch { return false; } })();
    const noMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (seen || noMotion) {
        if (introOverlay) introOverlay.style.display = 'none';
        body.classList.remove('is-loading');
        body.classList.add('loaded');
        return;
    }

    setTimeout(finish, 700);

    if (introOverlay) {
        introOverlay.style.pointerEvents = 'auto';
        skipBtn?.addEventListener('click', finish);
        introOverlay.addEventListener('click', finish);
        introOverlay.addEventListener('touchstart', finish, { passive: true });
    }
    document.addEventListener('keydown', onKeyDown);
}

playIntro();

// --- 2. DESKTOP-ONLY SILENT BACKGROUND VIDEO ---
function initBackgroundVideo() {
    const container = document.querySelector('.bg-video');
    if (!container) return;

    const desktopMedia = window.matchMedia('(hover: hover) and (pointer: fine) and (min-width: 1024px)');
    const motionMedia = window.matchMedia('(prefers-reduced-motion: reduce)');

    const syncVideo = () => {
        const saveData = Boolean(navigator.connection && navigator.connection.saveData);
        const shouldEnable = desktopMedia.matches && !motionMedia.matches && !saveData;
        const existing = document.getElementById('bg-video-player');

        if (!shouldEnable) {
            if (existing) {
                existing.pause();
                existing.removeAttribute('src');
                existing.load();
                existing.remove();
            }
            return;
        }

        if (existing) return;

        const video = document.createElement('video');
        video.id = 'bg-video-player';
        video.muted = true;
        video.defaultMuted = true;
        video.loop = true;
        video.autoplay = true;
        video.playsInline = true;
        video.disablePictureInPicture = true;
        video.disableRemotePlayback = true;
        video.preload = 'metadata';
        video.setAttribute('muted', '');
        video.setAttribute('playsinline', '');
        video.setAttribute('webkit-playsinline', '');
        video.setAttribute('x5-playsinline', '');
        video.setAttribute('controlsList', 'nodownload nofullscreen noremoteplayback');
        video.src = './assets/background.webm';

        container.appendChild(video);
        video.play().catch(() => {});
    };

    syncVideo();

    const addListener = (mq) => {
        if (typeof mq.addEventListener === 'function') {
            mq.addEventListener('change', syncVideo);
        } else if (typeof mq.addListener === 'function') {
            mq.addListener(syncVideo);
        }
    };
    addListener(desktopMedia);
    addListener(motionMedia);
}

// --- 2B. CROSS-DEVICE LIVING AMBIENT BACKDROP CANVAS (PRE-RENDERED BOKEH SPRITES, ZERO MOBILE VIDEO POPUP) ---
function initAmbientBackdropCanvas() {
    const canvas = document.getElementById('bg-ambient-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const motionMedia = window.matchMedia('(prefers-reduced-motion: reduce)');
    let rafId = null;
    let width = 0;
    let height = 0;
    let dpr = 1;
    let isVisible = !document.hidden;
    let lastFrame = 0;
    let scrollFactor = 0;

    const palette = [
        { r: 0, g: 242, b: 234 },
        { r: 56, g: 189, b: 248 },
        { r: 129, g: 140, b: 248 },
        { r: 192, g: 132, b: 252 },
        { r: 244, g: 114, b: 182 },
        { r: 248, g: 250, b: 252 }
    ];

    // Pre-render soft radial bokeh sprites ONCE (eliminates per-frame createRadialGradient overhead)
    const bokehSprites = palette.map((col) => {
        const off = document.createElement('canvas');
        off.width = 64;
        off.height = 64;
        const octx = off.getContext('2d');
        if (octx) {
            const g = octx.createRadialGradient(32, 32, 0, 32, 32, 32);
            g.addColorStop(0, `rgba(${col.r}, ${col.g}, ${col.b}, 1)`);
            g.addColorStop(0.45, `rgba(${col.r}, ${col.g}, ${col.b}, 0.42)`);
            g.addColorStop(0.78, `rgba(${col.r}, ${col.g}, ${col.b}, 0.10)`);
            g.addColorStop(1, `rgba(${col.r}, ${col.g}, ${col.b}, 0)`);
            octx.fillStyle = g;
            octx.fillRect(0, 0, 64, 64);
        }
        return off;
    });

    let motes = [];
    const buildMotes = () => {
        const isCompact = window.innerWidth < 1024;
        const count = isCompact ? 38 : 54;
        const bokehRatio = isCompact ? 0.34 : 0.24;
        motes = Array.from({ length: count }, (_, i) => {
            const isBokeh = i < Math.floor(count * bokehRatio);
            const colIdx = i % palette.length;
            const col = palette[colIdx];
            return {
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * (isBokeh ? 0.22 : 0.32),
                vy: -(0.14 + Math.random() * (isBokeh ? 0.22 : 0.36)),
                radius: isBokeh
                    ? (isCompact ? (32 + Math.random() * 54) : (24 + Math.random() * 44))
                    : (1.1 + Math.random() * 2.1),
                alpha: isBokeh
                    ? (isCompact ? (0.14 + Math.random() * 0.14) : (0.075 + Math.random() * 0.08))
                    : (0.32 + Math.random() * 0.46),
                phase: Math.random() * Math.PI * 2,
                twinkleSpeed: 0.009 + Math.random() * 0.018,
                isBokeh,
                colIdx,
                col
            };
        });
    };

    const resize = () => {
        width = Math.max(1, window.innerWidth);
        height = Math.max(1, window.innerHeight);
        dpr = Math.min(window.devicePixelRatio || 1, window.innerWidth < 900 ? 1.2 : 1.5);
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        buildMotes();
    };

    const draw = (now) => {
        if (!isVisible || motionMedia.matches) {
            rafId = null;
            return;
        }
        rafId = requestAnimationFrame(draw);

        const minMs = window.innerWidth < 900 ? 33 : 20;
        if (lastFrame && now - lastFrame < minMs) return;
        const dtScale = lastFrame ? Math.min(2.2, (now - lastFrame) / 16.67) : 1;
        lastFrame = now;

        ctx.clearRect(0, 0, width, height);

        for (let i = 0; i < motes.length; i++) {
            const m = motes[i];
            m.phase += m.twinkleSpeed * dtScale;
            m.x += (m.vx + Math.sin(m.phase * 0.7) * 0.14) * dtScale;
            m.y += m.vy * dtScale;

            const pad = m.isBokeh ? m.radius * 1.3 : 12;
            if (m.y < -pad) {
                m.y = height + pad;
                m.x = Math.random() * width;
            }
            if (m.x < -pad) m.x = width + pad;
            if (m.x > width + pad) m.x = -pad;

            const pulse = 0.68 + 0.32 * Math.sin(m.phase);
            const drawY = m.y + scrollFactor * (m.isBokeh ? -32 : -14);
            const a = m.alpha * pulse;

            if (m.isBokeh) {
                const size = m.radius * 2;
                ctx.globalAlpha = a;
                ctx.drawImage(bokehSprites[m.colIdx], m.x - m.radius, drawY - m.radius, size, size);
            } else {
                ctx.globalAlpha = 1;
                ctx.fillStyle = `rgba(${m.col.r}, ${m.col.g}, ${m.col.b}, ${a.toFixed(3)})`;
                ctx.beginPath();
                ctx.arc(m.x, drawY, m.radius, 0, Math.PI * 2);
                ctx.fill();
            }
        }
        ctx.globalAlpha = 1;
    };

    const syncLoop = () => {
        const saveData = Boolean(navigator.connection && navigator.connection.saveData);
        if (motionMedia.matches || saveData || !isVisible) {
            if (rafId !== null) {
                cancelAnimationFrame(rafId);
                rafId = null;
            }
            if (motionMedia.matches) ctx.clearRect(0, 0, width, height);
            return;
        }
        if (rafId === null) {
            lastFrame = 0;
            rafId = requestAnimationFrame(draw);
        }
    };

    resize();
    window.addEventListener('resize', resize, { passive: true });
    window.addEventListener('scroll', () => {
        const maxS = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        scrollFactor = Math.min(1, Math.max(0, window.scrollY / maxS)) - 0.5;
    }, { passive: true });
    document.addEventListener('visibilitychange', () => {
        isVisible = !document.hidden;
        syncLoop();
    });
    if (typeof motionMedia.addEventListener === 'function') {
        motionMedia.addEventListener('change', syncLoop);
    } else if (typeof motionMedia.addListener === 'function') {
        motionMedia.addListener(syncLoop);
    }

    syncLoop();
}

// --- 3. AUDIO PLAYER & BOTTOM-CORNER LIQUID GLASS OVERLAY TOGGLE ---
function initAudioToggle() {
    const audio = document.getElementById('bg-audio-player');
    const toggleBtn = document.getElementById('audio-toggle-btn');
    if (!audio || !toggleBtn) return;

    const STORAGE_KEY = 'pu_audio_muted';
    audio.volume = 0.18;

    let savedMuted = true;
    try {
        savedMuted = localStorage.getItem(STORAGE_KEY) !== 'false';
    } catch { /* private mode */ }

    audio.muted = savedMuted;
    if (!audio.paused && savedMuted) {
        audio.pause();
    }

    const updateUI = () => {
        const isInactive = audio.paused || audio.muted;
        if (isInactive) {
            toggleBtn.classList.add('is-muted');
            toggleBtn.setAttribute('aria-pressed', 'false');
            toggleBtn.setAttribute('aria-label', 'Unmute background music');
            toggleBtn.setAttribute('title', 'Unmute background music');
        } else {
            toggleBtn.classList.remove('is-muted');
            toggleBtn.setAttribute('aria-pressed', 'true');
            toggleBtn.setAttribute('aria-label', 'Mute background music');
            toggleBtn.setAttribute('title', 'Mute background music');
        }
    };

    updateUI();

    toggleBtn.addEventListener('click', () => {
        const currentlyInactive = audio.paused || audio.muted;
        if (currentlyInactive) {
            audio.volume = 0.18;
            audio.muted = false;
            try { localStorage.setItem(STORAGE_KEY, 'false'); } catch {}
            const playPromise = audio.play();
            if (playPromise && typeof playPromise.catch === 'function') {
                playPromise.catch(() => {
                    audio.muted = true;
                    updateUI();
                });
            }
        } else {
            audio.muted = true;
            audio.pause();
            try { localStorage.setItem(STORAGE_KEY, 'true'); } catch {}
        }
        updateUI();
    });

    audio.addEventListener('play', updateUI);
    audio.addEventListener('pause', updateUI);
    audio.addEventListener('volumechange', updateUI);
}

// --- 4. REFACTORED DISCORD MODAL CONTROLLER ---
function initDiscordModal() {
    const modal = document.getElementById('discord-modal');
    if (!modal) return;
    const trigger = document.getElementById('val-tweaks-card');
    const cancelBtn = document.getElementById('discord-modal-cancel');
    const joinBtn = document.getElementById('discord-modal-join');
    const mainContent = document.getElementById('main-content');
    const mascotColumn = document.querySelector('.mascot-column');
    const audioToggleBtn = document.getElementById('audio-toggle-btn');
    const speechBubble = document.getElementById('mascot-speech-bubble');

    let hideTimer = null;
    let lastFocus = null;
    let modalOpenedAt = 0;

    const setBackgroundInert = (inertState) => {
        if (mainContent) mainContent.inert = inertState;
        if (mascotColumn) mascotColumn.inert = inertState;
        if (audioToggleBtn) audioToggleBtn.inert = inertState;
    };

    const showModal = (e) => {
        if (e && typeof e.preventDefault === 'function') e.preventDefault();
        if (modal.classList.contains('is-open')) return;
        clearTimeout(hideTimer);

        if (speechBubble) {
            speechBubble.classList.remove('is-visible');
            speechBubble.setAttribute('aria-hidden', 'true');
        }

        lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : trigger;
        document.body.classList.add('modal-open');
        setBackgroundInert(true);

        modal.style.pointerEvents = 'auto';
        modal.style.display = 'flex';
        void modal.offsetWidth;
        modal.classList.add('is-open');
        modalOpenedAt = performance.now();

        modal.querySelector('button, a[href]')?.focus();
    };

    const closeModal = () => {
        if (!modal.classList.contains('is-open')) return;
        clearTimeout(hideTimer);

        setBackgroundInert(false);
        document.body.classList.remove('modal-open');
        modal.classList.remove('is-open');
        modal.style.pointerEvents = 'none';

        hideTimer = setTimeout(() => {
            modal.style.display = 'none';
            modal.style.pointerEvents = '';
        }, 250);

        if (lastFocus && typeof lastFocus.focus === 'function') {
            lastFocus.focus();
        }
    };

    // Preserve global contract
    window.showDiscordModal = showModal;
    window.closeDiscordModal = closeModal;

    trigger?.addEventListener('click', showModal);
    cancelBtn?.addEventListener('click', closeModal);
    joinBtn?.addEventListener('click', closeModal);

    modal.addEventListener('click', (e) => {
        if (e.target === modal && performance.now() - modalOpenedAt > 280) closeModal();
    });

    document.addEventListener('keydown', (e) => {
        if (!modal.classList.contains('is-open')) return;
        if (e.key === 'Escape') {
            e.preventDefault();
            closeModal();
            return;
        }
        if (e.key !== 'Tab') return;
        const stops = [...modal.querySelectorAll('a[href], button:not([disabled])')];
        if (!stops.length) return;
        const first = stops[0];
        const last = stops[stops.length - 1];
        if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first.focus();
        }
    });

    if (window.location.hash === '#val-tweaks') {
        requestAnimationFrame(() => showModal());
    }
}

// --- 5. HAPTICS & VISUAL ACTIVE STATES ---
function initHapticsAndActiveStates() {
    const triggerHaptic = (ms = 10) => {
        if ('vibrate' in navigator && typeof navigator.vibrate === 'function') {
            try { navigator.vibrate(ms); } catch {}
        }
    };

    const cards = document.querySelectorAll('.card');
    cards.forEach((card) => {
        card.addEventListener('pointerdown', (e) => {
            if (e.button !== 0 && e.pointerType === 'mouse') return;
            triggerHaptic(10);
            card.classList.add('card-pressed');
        }, { passive: true });

        const removeState = () => card.classList.remove('card-pressed');
        card.addEventListener('pointerup', removeState, { passive: true });
        card.addEventListener('pointercancel', removeState, { passive: true });
        card.addEventListener('pointerleave', removeState, { passive: true });
    });
}

// --- 6. SPEECH BUBBLE, SCROLL-SECTION DIALOGUE & PERSONA "103_PU" CONTROLLER ---
function initSpeechBubble() {
    const bubble = document.getElementById('mascot-speech-bubble');
    if (!bubble) return;
    const textEl = bubble.querySelector('.bubble-text');
    const srTextEl = bubble.querySelector('.bubble-sr-text');

    let typeTimer = null;
    let hideTimer = null;
    let scrollStopTimer = null;
    let scrollFlagTimer = null;
    let idleTimer = null;

    let isActivelyScrolling = false;
    const SCROLL_STOP_DEBOUNCE_MS = 220;
    const SCROLL_ACTIVE_LOCK_MS = 180;
    const SECTION_COOLDOWN_MS = 1200;
    const IDLE_TIMEOUT_MS = 22000;

    let lastAutoSpeakAt = -SECTION_COOLDOWN_MS;
    let lastSpokenSection = 'profile';
    const sectionLineCursor = {
        profile: 0,
        social: 0,
        'val-tools': 0,
        game: 0,
        others: 0
    };

    const DIALOGUES = {
        idle: [
            "Yo! 103_PU checking in — ready to queue up?",
            "Grinding Valorant ranked today or keeping it chill?",
            "Check out the links below — plenty of good stuff there.",
            "Drop a sub on YouTube if you enjoy the clips!"
        ],
        tapMascot: [
            "Hey! Easy on the head pats — check the links below!",
            "Stop poking the Husky and grab Valorant Tweaks in Discord.",
            "Zero whiff energy today — let's lock in!",
            "Full send with 103_PU — thanks for hanging out!"
        ],
        easterEgg: [
            "360 NO-SCOPE! Absolute peak gaming moment with 103_PU!",
            "5-hit combo unlocked! Enjoy the confetti shower!"
        ],
        sections: {
            profile: [
                "Welcome to 103_PU's hub! Scroll down to explore the links.",
                "Back at the top — feel free to tap around or check my channels!"
            ],
            social: [
                "Social Media hub: catch clips on TikTok, YouTube, and hang out in Discord.",
                "Fresh highlights and community voice chats live right here."
            ],
            'val-tools': [
                "Valorant Tools: grab the FPS optimizer or look up your license key.",
                "Need smoother frame times in Valorant? Grab Valorant Tweaks in Discord."
            ],
            game: [
                "Game Zone is open: Valorant, Roblox, or a drift run in ZingSpeed.",
                "Pick your squad and jump into a match tonight!"
            ],
            others: [
                "Looking for more? Check out Beacons for the full bio directory.",
                "Thanks for stopping by 103_PU's page — stay chill!"
            ]
        },
        cards: {
            'card--tiktok': "Catch my latest gaming highlights and funny clips on TikTok.",
            'card--portfolio': "Browse my UI/UX design and fullstack web projects.",
            'card--youtube-neon': "Subscribe on YouTube for full videos and highlights!",
            'card--discord': "Join the Discord server for voice chat and #val-tweaks.",
            'card--val-tweaks': "FPS optimization toolkit for smoother Valorant matches.",
            'card--license': "Verify or look up your official 103_PU license key.",
            'card--valorant': "Jump into Valorant VNG Games and queue up.",
            'card--roblox': "Check out my Roblox profile and experiences.",
            'card--zingspeed': "Hit the track for a few drift runs in ZingSpeed Mobile.",
            'card--beacons': "View the extended link directory on Beacons."
        }
    };

    const isModalOpen = () => {
        const modal = document.getElementById('discord-modal');
        return Boolean(modal && modal.classList.contains('is-open'));
    };

    const isPageReadyForSpeech = () => {
        return !document.body.classList.contains('is-loading')
            && !isModalOpen()
            && !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    };

    const graphemeSegmenter = (typeof Intl !== 'undefined' && typeof Intl.Segmenter === 'function')
        ? new Intl.Segmenter('en', { granularity: 'grapheme' })
        : null;

    const splitGraphemes = (str) => {
        if (!str) return [];
        if (graphemeSegmenter) {
            return Array.from(graphemeSegmenter.segment(str), (seg) => seg.segment);
        }
        return Array.from(str);
    };

    const hide = () => {
        clearTimeout(typeTimer);
        clearTimeout(hideTimer);
        bubble.classList.remove('is-visible');
        bubble.setAttribute('aria-hidden', 'true');
    };

    const speak = (text, autoHideMs = 3800) => {
        if (!text || isModalOpen() || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
        clearTimeout(typeTimer);
        clearTimeout(hideTimer);

        if (srTextEl) {
            if (srTextEl.textContent !== text) {
                srTextEl.textContent = text;
            } else {
                srTextEl.textContent = '';
                requestAnimationFrame(() => {
                    srTextEl.textContent = text;
                });
            }
        }

        bubble.classList.add('is-visible');
        bubble.setAttribute('aria-hidden', 'false');

        if (textEl) textEl.textContent = '';
        const graphemes = splitGraphemes(text);
        let i = 0;
        const typeChar = () => {
            if (i < graphemes.length) {
                if (textEl) textEl.textContent += graphemes[i];
                i++;
                typeTimer = setTimeout(typeChar, 22);
            } else if (autoHideMs > 0) {
                hideTimer = setTimeout(hide, autoHideMs);
            }
        };
        typeChar();
    };

    const pickNextSectionLine = (sectionId) => {
        const pool = DIALOGUES.sections[sectionId];
        if (!pool || !pool.length) return null;
        const idx = sectionLineCursor[sectionId] % pool.length;
        sectionLineCursor[sectionId] = idx + 1;
        return pool[idx];
    };

    const sectionAnchors = [
        { id: 'profile', el: document.querySelector('.card--profile') },
        { id: 'social', el: document.querySelector('.title-social') },
        { id: 'val-tools', el: document.querySelector('.title-val-tools') },
        { id: 'game', el: document.querySelector('.title-game') },
        { id: 'others', el: document.querySelector('.title-others') }
    ].filter((item) => Boolean(item.el));

    const visibleSections = new Set();
    if ('IntersectionObserver' in window) {
        const sectionObserver = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                const match = sectionAnchors.find((s) => s.el === entry.target);
                if (!match) return;
                if (entry.isIntersecting) {
                    visibleSections.add(match.id);
                } else {
                    visibleSections.delete(match.id);
                }
            });
        }, { threshold: 0.05 });

        sectionAnchors.forEach((s) => sectionObserver.observe(s.el));
    }

    const resolveActiveSection = () => {
        const scrollY = window.scrollY;
        const docHeight = document.documentElement.scrollHeight;
        const viewHeight = window.innerHeight;

        if (scrollY <= 45) return 'profile';
        if (viewHeight + scrollY >= docHeight - 48) return 'others';

        const maxScroll = Math.max(1, docHeight - viewHeight);
        const scrollRatio = Math.min(1, Math.max(0, scrollY / maxScroll));
        const focalY = viewHeight * (0.38 + 0.20 * scrollRatio);
        for (let i = sectionAnchors.length - 1; i >= 1; i--) {
            const { id, el } = sectionAnchors[i];
            const rect = el.getBoundingClientRect();
            if (rect.top <= focalY) {
                return id;
            }
        }

        for (let i = sectionAnchors.length - 1; i >= 0; i--) {
            if (visibleSections.has(sectionAnchors[i].id)) {
                return sectionAnchors[i].id;
            }
        }
        return 'profile';
    };

    const handleScrollStop = () => {
        if (!isPageReadyForSpeech()) return;
        const activeSection = resolveActiveSection();
        if (!activeSection || activeSection === lastSpokenSection) return;

        const now = performance.now();
        if (now - lastAutoSpeakAt < SECTION_COOLDOWN_MS) return;

        const line = pickNextSectionLine(activeSection);
        if (line) {
            lastSpokenSection = activeSection;
            lastAutoSpeakAt = now;
            speak(line, 4200);
        }
    };

    const onWindowScroll = () => {
        isActivelyScrolling = true;
        clearTimeout(scrollFlagTimer);
        scrollFlagTimer = setTimeout(() => {
            isActivelyScrolling = false;
        }, SCROLL_ACTIVE_LOCK_MS);

        clearTimeout(scrollStopTimer);
        scrollStopTimer = setTimeout(handleScrollStop, SCROLL_STOP_DEBOUNCE_MS);
    };

    window.addEventListener('scroll', onWindowScroll, { passive: true });

    // Desktop card hover aligned to the 1180px two-column stage breakpoint
    const isDesktopHover = window.matchMedia('(hover: hover) and (min-width: 1180px)');
    Object.entries(DIALOGUES.cards).forEach(([cls, quote]) => {
        const card = document.querySelector('.' + cls);
        card?.addEventListener('mouseenter', () => {
            if (!isDesktopHover.matches || isActivelyScrolling || !isPageReadyForSpeech()) return;
            speak(quote, 3800);
        });
    });

    const scheduleWelcomeGreeting = () => {
        const tryGreet = () => {
            if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
            if (!isPageReadyForSpeech()) {
                setTimeout(tryGreet, 350);
                return;
            }
            if (window.scrollY <= 220 && !bubble.classList.contains('is-visible')) {
                const welcome = pickNextSectionLine('profile');
                if (welcome) {
                    lastAutoSpeakAt = performance.now();
                    speak(welcome, 5000);
                }
            }
        };
        setTimeout(tryGreet, 650);
    };
    scheduleWelcomeGreeting();

    const resetIdle = () => {
        clearTimeout(idleTimer);
        idleTimer = setTimeout(() => {
            if (!isPageReadyForSpeech() || bubble.classList.contains('is-visible')) return;
            const quote = DIALOGUES.idle[Math.floor(Math.random() * DIALOGUES.idle.length)];
            lastAutoSpeakAt = performance.now();
            speak(quote, 4000);
        }, IDLE_TIMEOUT_MS);
    };
    ['mousemove', 'scroll', 'keydown', 'pointerdown', 'touchstart'].forEach((ev) => {
        window.addEventListener(ev, resetIdle, { passive: true });
    });
    resetIdle();

    const speakRandomTap = () => {
        const quote = DIALOGUES.tapMascot[Math.floor(Math.random() * DIALOGUES.tapMascot.length)];
        speak(quote, 3600);
    };

    const avatarBtn = document.querySelector('.profile-img-box');
    avatarBtn?.addEventListener('click', () => speakRandomTap());
    window.addEventListener('mascot:tap', () => speakRandomTap());

    window.addEventListener('mascot:easter-egg', () => {
        const quote = DIALOGUES.easterEgg[Math.floor(Math.random() * DIALOGUES.easterEgg.length)];
        speak(quote, 4500);
    });

    window.triggerMascotSpeech = speak;
    window.resolveMascotSection = resolveActiveSection;
}

// --- 7. BACKGROUND WATERMARK SCROLL PARALLAX ---
function initBackgroundWatermarkParallax() {
    const bgText = document.querySelector('.bg-text-effect');
    if (!bgText) return;
    const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
    let rafPending = false;

    const updateParallax = () => {
        rafPending = false;
        if (motionQuery.matches) {
            bgText.style.setProperty('--bg-parallax-y', '0px');
            return;
        }
        const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        const progress = Math.min(1, Math.max(0, window.scrollY / maxScroll));
        const shiftPx = -Math.round((progress - 0.5) * 56);
        bgText.style.setProperty('--bg-parallax-y', `${shiftPx}px`);
    };

    window.addEventListener('scroll', () => {
        if (!rafPending) {
            rafPending = true;
            requestAnimationFrame(updateParallax);
        }
    }, { passive: true });

    updateParallax();
}

// --- 8. SCROLL & TILT LOGIC ---
function initTiltAndScroll() {
    const cards = document.querySelectorAll('.js-tilt');
    const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');

    const handleTilt = (e, card) => {
        if (motionQuery.matches || !card.classList.contains('in-view')) return;
        card.classList.add('is-tilting');
        const cardRect = card.getBoundingClientRect();
        const relX = e.clientX - cardRect.left;
        const relY = e.clientY - cardRect.top;
        const centerX = cardRect.left + cardRect.width / 2;
        const centerY = cardRect.top + cardRect.height / 2;
        const rotateX = -((e.clientY - centerY) / 34);
        const rotateY = ((e.clientX - centerX) / 34);

        // Drive Apple Liquid Glass pointer-tracking refraction glare
        card.style.setProperty('--mx', `${relX.toFixed(1)}px`);
        card.style.setProperty('--my', `${relY.toFixed(1)}px`);
        card.style.transform = `perspective(1000px) rotateX(${rotateX.toFixed(2)}deg) rotateY(${rotateY.toFixed(2)}deg) translateY(-5px) scale(1.022)`;
    };

    const resetTilt = (card) => {
        card.classList.remove('is-tilting');
        card.style.transform = '';
        card.style.removeProperty('--mx');
        card.style.removeProperty('--my');
    };

    if (window.matchMedia('(hover: hover)').matches) {
        cards.forEach((card) => {
            card.addEventListener('mousemove', (e) => handleTilt(e, card));
            card.addEventListener('mouseleave', () => resetTilt(card));
        });
    }

    const observerOptions = {
        threshold: 0.0075,
        rootMargin: '14px'
    };

    const observer = new IntersectionObserver((entries) => {
        let batchIndex = 0;
        entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            const target = entry.target;
            const delayMs = motionQuery.matches ? 0 : Math.min(batchIndex * 55, 220);
            batchIndex++;
            if (delayMs > 0 && !target.classList.contains('card--profile')) {
                target.style.transitionDelay = `${delayMs}ms`;
                setTimeout(() => {
                    target.style.transitionDelay = '';
                }, delayMs + 680);
            }
            target.classList.add('in-view');
            observer.unobserve(target);
        });
    }, observerOptions);

    cards.forEach((card) => {
        observer.observe(card);
    });
}

// Initialize all features once DOM is ready
function bootApp() {
    initBackgroundVideo();
    initAmbientBackdropCanvas();
    initAudioToggle();
    initDiscordModal();
    initHapticsAndActiveStates();
    initSpeechBubble();
    initBackgroundWatermarkParallax();
    initTiltAndScroll();
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootApp);
} else {
    bootApp();
}
