/**
 * Avatar animation system — breathing, dynamic aura, ambient particles,
 * smooth mood transitions, and emotion-responsive intensity.
 *
 * Reads emotional state from the dashboard's brain polling data and drives
 * CSS custom properties + a canvas particle overlay. No external dependencies.
 */
(function () {
    'use strict';

    // ---- Configuration ----

    var PARTICLE_COUNT = 7;
    var POLL_INTERVAL = 3000; // how often we read emotional state (ms)
    var TRANSITION_SPEED = 0.08; // lerp factor per update for smooth color transitions

    // Emotion-to-color mapping (rgba components without alpha — alpha handled separately)
    var EMOTION_COLORS = {
        default:   { r: 0,   g: 212, b: 255 }, // cool cyan
        warmth:    { r: 255, g: 183, b: 77  }, // warm amber/gold
        desire:    { r: 224, g: 100, b: 180 }, // rose/pink
        curiosity: { r: 0,   g: 230, b: 255 }, // electric cyan-blue
    };

    // ---- State ----

    var avatarEl = document.getElementById('agentAvatar');
    var imgEl = document.getElementById('avatarImg');
    var canvas = document.getElementById('avatarParticles');
    var ctx = canvas ? canvas.getContext('2d') : null;

    // Current interpolated color (smooth transitions)
    var currentColor = { r: 0, g: 212, b: 255 };
    var targetColor = { r: 0, g: 212, b: 255 };

    // Current emotional dimensions (updated from polling data)
    var emotions = {
        valence: 0.5,
        arousal: 0.4,
        curiosity: 0.5,
        warmth: 0.4,
        desire: 0.1,
        creativity: 0.5,
    };

    // Particle state
    var particles = [];
    var animFrameId = null;
    var lastFrameTime = 0;

    // Track current avatar src for change detection
    var prevAvatarSrc = imgEl ? imgEl.src : '';

    // Hover state
    var isWidgetHovered = false;

    // ---- Helpers ----

    function lerp(a, b, t) {
        return a + (b - a) * t;
    }

    function clamp(v, min, max) {
        return Math.max(min, Math.min(max, v));
    }

    function rgba(r, g, b, a) {
        return 'rgba(' + Math.round(r) + ',' + Math.round(g) + ',' + Math.round(b) + ',' + a.toFixed(3) + ')';
    }

    // ---- Emotion Reading ----

    /**
     * Attempt to read amygdala emotional state from the brain API response.
     * The dashboard.js polls /api/dashboard/brain/ — we piggyback on that
     * by polling the same endpoint independently (lightweight JSON).
     */
    function fetchEmotions() {
        fetch('/api/dashboard/brain/')
            .then(function (resp) { return resp.ok ? resp.json() : null; })
            .then(function (data) {
                if (!data || !data.regions) return;
                var amygdala = data.regions.find(function (r) { return r.region === 'amygdala'; });
                if (!amygdala || !amygdala.state) return;
                var s = amygdala.state;
                if (s.valence !== undefined) emotions.valence = s.valence;
                if (s.arousal !== undefined) emotions.arousal = s.arousal;
                if (s.curiosity !== undefined) emotions.curiosity = s.curiosity;
                if (s.warmth !== undefined) emotions.warmth = s.warmth;
                if (s.desire !== undefined) emotions.desire = s.desire;
                if (s.creativity !== undefined) emotions.creativity = s.creativity;

                updateTargetColor();
                updateCSSProperties();
            })
            .catch(function () { /* silently retry next cycle */ });
    }

    // ---- Color Calculation ----

    /**
     * Determine the target aura color based on the dominant emotion.
     * Multiple emotions blend — the strongest one wins primary color,
     * but others subtly mix in.
     */
    function updateTargetColor() {
        // Score each emotion for color influence
        var scores = {
            warmth: emotions.warmth,
            desire: emotions.desire,
            curiosity: emotions.curiosity,
        };

        // Find the dominant emotion above its threshold
        var dominant = 'default';
        var dominantScore = 0;

        if (scores.warmth > 0.7 && scores.warmth > dominantScore) {
            dominant = 'warmth';
            dominantScore = scores.warmth;
        }
        if (scores.desire > 0.6 && scores.desire > dominantScore) {
            dominant = 'desire';
            dominantScore = scores.desire;
        }
        if (scores.curiosity > 0.7 && scores.curiosity > dominantScore) {
            dominant = 'curiosity';
            dominantScore = scores.curiosity;
        }

        var base = EMOTION_COLORS[dominant];

        // Blend in secondary emotions subtly
        var blendR = base.r;
        var blendG = base.g;
        var blendB = base.b;

        // If warmth is elevated but not dominant, shift toward warm
        if (dominant !== 'warmth' && emotions.warmth > 0.5) {
            var wt = (emotions.warmth - 0.5) * 0.4;
            blendR = lerp(blendR, EMOTION_COLORS.warmth.r, wt);
            blendG = lerp(blendG, EMOTION_COLORS.warmth.g, wt);
            blendB = lerp(blendB, EMOTION_COLORS.warmth.b, wt);
        }

        // If desire is elevated but not dominant, shift toward rose
        if (dominant !== 'desire' && emotions.desire > 0.4) {
            var dt = (emotions.desire - 0.4) * 0.3;
            blendR = lerp(blendR, EMOTION_COLORS.desire.r, dt);
            blendG = lerp(blendG, EMOTION_COLORS.desire.g, dt);
            blendB = lerp(blendB, EMOTION_COLORS.desire.b, dt);
        }

        targetColor.r = blendR;
        targetColor.g = blendG;
        targetColor.b = blendB;
    }

    /**
     * Update CSS custom properties on the avatar container.
     * These drive the CSS keyframe animations for breathing and glow.
     */
    function updateCSSProperties() {
        if (!avatarEl) return;

        // Smoothly interpolate current color toward target
        currentColor.r = lerp(currentColor.r, targetColor.r, TRANSITION_SPEED);
        currentColor.g = lerp(currentColor.g, targetColor.g, TRANSITION_SPEED);
        currentColor.b = lerp(currentColor.b, targetColor.b, TRANSITION_SPEED);

        var r = Math.round(currentColor.r);
        var g = Math.round(currentColor.g);
        var b = Math.round(currentColor.b);

        // Intensity scales with arousal
        var arousal = clamp(emotions.arousal, 0, 1);
        var baseAlpha = lerp(0.08, 0.2, arousal);
        var strongAlpha = lerp(0.12, 0.35, arousal);
        var softAlpha = lerp(0.03, 0.1, arousal);

        avatarEl.style.setProperty('--aura-color', rgba(r, g, b, baseAlpha));
        avatarEl.style.setProperty('--aura-color-strong', rgba(r, g, b, strongAlpha));
        avatarEl.style.setProperty('--aura-color-soft', rgba(r, g, b, softAlpha));

        // Breathing speed: faster when aroused (4s normal → 2.5s at peak)
        var breathDur = lerp(4, 2.5, arousal);
        avatarEl.style.setProperty('--breathing-duration', breathDur.toFixed(1) + 's');

        // Glow pulse speed: faster when aroused (3s normal → 1.5s at peak)
        var glowDur = lerp(3, 1.5, arousal);
        avatarEl.style.setProperty('--glow-duration', glowDur.toFixed(1) + 's');
    }

    // ---- Particles ----

    function initParticle(p, canvasW, canvasH) {
        // Start near the bottom third of the avatar area, slight horizontal spread
        p.x = canvasW * 0.3 + Math.random() * canvasW * 0.4;
        p.y = canvasH * 0.6 + Math.random() * canvasH * 0.4;
        p.vx = (Math.random() - 0.5) * 0.3;
        p.vy = -(0.2 + Math.random() * 0.4); // float upward
        p.size = 1 + Math.random() * 2;
        p.life = 0;
        p.maxLife = 2000 + Math.random() * 3000; // 2-5 seconds
        p.opacity = 0;
    }

    function initParticles() {
        if (!canvas) return;
        particles = [];
        for (var i = 0; i < PARTICLE_COUNT; i++) {
            var p = {};
            initParticle(p, canvasLogicalW, canvasLogicalH);
            // Stagger initial life so they don't all appear at once
            p.life = Math.random() * p.maxLife;
            particles.push(p);
        }
    }

    function updateAndDrawParticles(dt) {
        if (!ctx || !canvas) return;

        var arousal = clamp(emotions.arousal, 0, 1);

        // At low arousal, particles are nearly invisible
        var globalAlpha = lerp(0, 1, clamp((arousal - 0.2) / 0.5, 0, 1));
        if (globalAlpha < 0.01) {
            ctx.clearRect(0, 0, canvasLogicalW, canvasLogicalH);
            return;
        }

        ctx.clearRect(0, 0, canvasLogicalW, canvasLogicalH);

        var r = Math.round(currentColor.r);
        var g = Math.round(currentColor.g);
        var b = Math.round(currentColor.b);

        // Speed scales with arousal
        var speedMult = lerp(0.5, 1.5, arousal);

        for (var i = 0; i < particles.length; i++) {
            var p = particles[i];
            p.life += dt;

            if (p.life >= p.maxLife) {
                initParticle(p, canvasLogicalW, canvasLogicalH);
                continue;
            }

            // Fade in, hold, fade out
            var lifePct = p.life / p.maxLife;
            if (lifePct < 0.15) {
                p.opacity = lifePct / 0.15;
            } else if (lifePct > 0.7) {
                p.opacity = (1 - lifePct) / 0.3;
            } else {
                p.opacity = 1;
            }

            p.x += p.vx * speedMult * (dt / 16);
            p.y += p.vy * speedMult * (dt / 16);

            // Gentle horizontal drift
            p.vx += (Math.random() - 0.5) * 0.02;
            p.vx = clamp(p.vx, -0.5, 0.5);

            var alpha = p.opacity * globalAlpha * 0.6;
            if (alpha < 0.01) continue;

            ctx.beginPath();
            ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
            ctx.fillStyle = rgba(r, g, b, alpha);
            ctx.fill();

            // Soft glow around each particle
            if (p.size > 1.5 && alpha > 0.1) {
                ctx.beginPath();
                ctx.arc(p.x, p.y, p.size * 3, 0, Math.PI * 2);
                ctx.fillStyle = rgba(r, g, b, alpha * 0.15);
                ctx.fill();
            }
        }
    }

    // ---- Animation Loop ----

    function animationLoop(timestamp) {
        if (!lastFrameTime) lastFrameTime = timestamp;
        var dt = Math.min(timestamp - lastFrameTime, 100); // cap delta to prevent jumps
        lastFrameTime = timestamp;

        // Smooth color transition every frame
        currentColor.r = lerp(currentColor.r, targetColor.r, 0.02);
        currentColor.g = lerp(currentColor.g, targetColor.g, 0.02);
        currentColor.b = lerp(currentColor.b, targetColor.b, 0.02);

        updateAndDrawParticles(dt);
        animFrameId = requestAnimationFrame(animationLoop);
    }

    // ---- Mood-to-Avatar Mapping ----

    function getMoodAvatarSrc() {
        var e = emotions;
        if (e.arousal > 0.7 && e.valence > 0.6) return '/avatar/emotions/excited_1.png';
        if (e.valence > 0.7 && e.warmth > 0.6)  return '/avatar/emotions/cheerful_1.png';
        if (e.warmth > 0.7)                      return '/avatar/emotions/warm_1.png';
        if (e.curiosity > 0.7)                   return '/avatar/emotions/focused_1.png';
        if (e.arousal < 0.3 && e.valence > 0.5) return '/avatar/emotions/calm_1.png';
        if (e.valence < 0.3)                     return '/avatar/expressions/bored_v1.png';
        return '/avatar/01_standing_neutral.png';
    }

    // ---- Widget Hover System ----

    /**
     * Delegate mouseover/mouseout on the dashboard grid.
     * Cards with data-avatar-hover switch the avatar image on hover.
     * Cards with data-avatar-hover-tags resolve via API at startup.
     * Special value "__mood__" resolves to a mood-mapped image.
     */
    function setupWidgetHovers() {
        var dashboard = document.getElementById('dashboardGrid');
        if (!dashboard || !imgEl) return;

        // Pre-fetch tag-based hover images
        var tagEls = document.querySelectorAll('[data-avatar-hover-tags]');
        tagEls.forEach(function(el) {
            var tags = el.getAttribute('data-avatar-hover-tags');
            fetch('/api/dashboard/avatar/widget/?tags=' + encodeURIComponent(tags))
                .then(function(r) { return r.json(); })
                .then(function(data) {
                    if (data.avatar_url) el.dataset.avatarHoverResolved = data.avatar_url;
                })
                .catch(function() {});
        });

        var hoverCard = null;

        dashboard.addEventListener('mouseover', function(e) {
            var card = e.target.closest('[data-avatar-hover],[data-avatar-hover-tags]');
            if (!card || card === hoverCard) return;
            hoverCard = card;

            var hoverSrc = card.dataset.avatarHoverResolved
                || card.getAttribute('data-avatar-hover');
            if (!hoverSrc || hoverSrc === '__mood__') hoverSrc = getMoodAvatarSrc();
            if (!hoverSrc) return;

            if (!isWidgetHovered) {
                window.__agentAvatarBase = window.__agentAvatarBase || imgEl.src;
            }
            isWidgetHovered = true;
            window.__agentAvatarHovering = true;
            if (imgEl.src !== hoverSrc) imgEl.src = hoverSrc;
        });

        dashboard.addEventListener('mouseout', function(e) {
            var from = e.target.closest('[data-avatar-hover],[data-avatar-hover-tags]');
            if (!from) return;
            var to = e.relatedTarget ? e.relatedTarget.closest('[data-avatar-hover],[data-avatar-hover-tags]') : null;
            if (to) return;
            hoverCard = null;
            isWidgetHovered = false;
            window.__agentAvatarHovering = false;
            var restoreSrc = window.__agentAvatarBase || '/avatar/01_standing_neutral.png';
            if (imgEl.src !== restoreSrc) imgEl.src = restoreSrc;
        });
    }

    // ---- Avatar Change Detection ----

    /**
     * Watch for avatar src changes and trigger the crossfade burst.
     * Uses a MutationObserver on the img element's src attribute.
     */
    function setupAvatarChangeWatcher() {
        if (!imgEl) return;

        var observer = new MutationObserver(function (mutations) {
            for (var i = 0; i < mutations.length; i++) {
                if (mutations[i].attributeName === 'src') {
                    var newSrc = imgEl.src;
                    if (newSrc !== prevAvatarSrc) {
                        prevAvatarSrc = newSrc;
                        triggerChangeBurst();
                    }
                }
            }
        });

        observer.observe(imgEl, { attributes: true, attributeFilter: ['src'] });
    }

    function triggerChangeBurst() {
        if (!imgEl) return;

        // Remove class to reset animation, then re-add
        imgEl.classList.remove('agent-avatar__img--transitioning');
        // Force reflow to restart the animation
        void imgEl.offsetWidth;
        imgEl.classList.add('agent-avatar__img--transitioning');

        // Remove the transition class after animation completes
        setTimeout(function () {
            imgEl.classList.remove('agent-avatar__img--transitioning');
        }, 900);
    }

    // ---- Canvas Sizing ----

    // Logical (CSS pixel) dimensions for particle math
    var canvasLogicalW = 240;
    var canvasLogicalH = 320;

    function sizeCanvas() {
        if (!canvas || !imgEl) return;
        // Match canvas to the avatar image area
        var rect = imgEl.getBoundingClientRect();
        var dpr = window.devicePixelRatio || 1;
        canvasLogicalW = Math.max(rect.width + 40, 240);
        canvasLogicalH = Math.max(rect.height, 320);

        canvas.width = canvasLogicalW * dpr;
        canvas.height = canvasLogicalH * dpr;
        canvas.style.width = canvasLogicalW + 'px';
        canvas.style.height = canvasLogicalH + 'px';

        if (ctx) {
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }

        // Re-init particles to fit new logical bounds
        initParticles();
    }

    // ---- Lifecycle ----

    function start() {
        // Don't animate if user prefers reduced motion
        if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
            return;
        }

        sizeCanvas();
        initParticles();
        setupAvatarChangeWatcher();
        setupWidgetHovers();

        // Initial emotion fetch
        fetchEmotions();

        // Periodic emotion polling
        setInterval(fetchEmotions, POLL_INTERVAL);

        // Start render loop
        animFrameId = requestAnimationFrame(animationLoop);

        // Resize canvas when viewport changes
        var resizeTimer;
        window.addEventListener('resize', function () {
            clearTimeout(resizeTimer);
            resizeTimer = setTimeout(sizeCanvas, 200);
        });
    }

    // Wait for images to load so we get correct sizing
    if (document.readyState === 'complete') {
        start();
    } else {
        window.addEventListener('load', start);
    }
})();
