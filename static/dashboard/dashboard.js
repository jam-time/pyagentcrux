/**
 * Dashboard polling, settings panel, and widget management.
 *
 * XSS Protection: All user-controlled strings pass through escapeHtml()
 * before DOM insertion. The escapeHtml function uses textContent-based
 * sanitization which is safe against script injection.
 */
(function() {
    'use strict';

    // ---- Preferences State ----

    var DEFAULT_WIDGET_ORDER = [
        'brain-status','emotional-state','conversation','region-health',
        'message-bus','escalations','sms-feed','pulse-status','session-history','avatar'
    ];
    var DEFAULT_VIS = {};
    DEFAULT_WIDGET_ORDER.forEach(function(w) { DEFAULT_VIS[w] = true; });

    // Read server-rendered prefs from data attributes on body
    var prefsEl = document.getElementById('dashPrefsData');
    var dashPrefs = {
        title: 'pyagentcrux',
        subtitle: 'neural control plane',
        theme: { accent: '#00d4ff', background: '#0a0e17', text_color: '#e8eaf6' },
        widget_order: DEFAULT_WIDGET_ORDER.slice(),
        widget_visibility: JSON.parse(JSON.stringify(DEFAULT_VIS)),
        polling_interval: 5
    };

    // Hydrate from the settings API on init
    var ENDPOINTS = {
        brain: '/api/dashboard/brain/',
        conversation: '/api/dashboard/conversation/',
        messages: '/api/dashboard/messages/',
        escalations: '/api/dashboard/escalations/',
        pulse: '/api/dashboard/pulse/',
        sms: '/api/dashboard/sms/',
        sessions: '/api/dashboard/sessions/',
        avatar: '/api/dashboard/avatar/',
        settings: '/api/dashboard/settings/',
    };

    var WIDGET_LABELS = {
        'brain-status': 'Brain Status',
        'emotional-state': 'Emotional State',
        'conversation': 'Conversation',
        'region-health': 'Region Health',
        'message-bus': 'Message Bus',
        'escalations': 'Escalations',
        'sms-feed': 'SMS Feed',
        'pulse-status': 'Pulse Status',
        'session-history': 'Session History',
        'avatar': 'Avatar'
    };

    var EMOTION_DIMENSIONS = ['valence', 'arousal', 'curiosity', 'warmth', 'desire', 'creativity'];
    var EMOTION_COLORS = {
        valence: 'emotion-fill--valence',
        arousal: 'emotion-fill--arousal',
        curiosity: 'emotion-fill--curiosity',
        warmth: 'emotion-fill--warmth',
        desire: 'emotion-fill--desire',
        creativity: 'emotion-fill--creativity',
    };

    var pollInterval = 5000;

    // ---- Helpers ----

    function $(sel) { return document.querySelector(sel); }

    function flashRefresh() {
        var el = $('#refreshIndicator');
        if (!el) return;
        el.classList.add('refresh-indicator--active');
        setTimeout(function() { el.classList.remove('refresh-indicator--active'); }, 500);
    }

    function fetchJSON(url) {
        return fetch(url).then(function(resp) {
            if (!resp.ok) throw new Error(resp.status + ' ' + resp.statusText);
            return resp.json();
        });
    }

    function timeAgo(isoStr) {
        if (!isoStr) return 'never';
        var diff = (Date.now() - new Date(isoStr).getTime()) / 1000;
        if (diff < 60) return Math.floor(diff) + 's ago';
        if (diff < 3600) return Math.floor(diff / 60) + 'm ago';
        if (diff < 86400) return Math.floor(diff / 3600) + 'h ago';
        return Math.floor(diff / 86400) + 'd ago';
    }

    function truncate(str, len) {
        if (!str) return '';
        return str.length > len ? str.slice(0, len) + '...' : str;
    }

    function escapeHtml(str) {
        var d = document.createElement('div');
        d.textContent = str;
        return d.innerHTML;
    }

    function getCsrfToken() {
        var cookie = document.cookie.split(';').find(function(c) {
            return c.trim().startsWith('csrftoken=');
        });
        return cookie ? cookie.split('=')[1] : '';
    }

    // Build safe HTML for dynamic content (all values escaped)
    function buildSafeHtml(tag, className, text) {
        return '<' + tag + ' class="' + className + '">' + escapeHtml(text) + '</' + tag + '>';
    }

    // ---- Apply Preferences ----

    function applyPreferences() {
        var titleEl = $('#dashTitle');
        var subtitleEl = $('#dashSubtitle');
        var navBrand = $('#navBrand');
        if (titleEl) titleEl.textContent = dashPrefs.title;
        if (subtitleEl) subtitleEl.textContent = dashPrefs.subtitle;
        if (navBrand) navBrand.textContent = dashPrefs.title;
        document.title = 'Dashboard - ' + dashPrefs.title;

        var root = document.documentElement;
        if (dashPrefs.theme.accent) root.style.setProperty('--cyan', dashPrefs.theme.accent);
        if (dashPrefs.theme.background) root.style.setProperty('--bg-deep', dashPrefs.theme.background);
        if (dashPrefs.theme.text_color) root.style.setProperty('--text-primary', dashPrefs.theme.text_color);

        document.querySelectorAll('[data-widget]').forEach(function(el) {
            var wid = el.getAttribute('data-widget');
            var visible = dashPrefs.widget_visibility[wid] !== false;
            el.classList.toggle('card--hidden', !visible);
        });

        var avatarEl = $('#agentAvatar');
        if (avatarEl) {
            avatarEl.style.display = dashPrefs.widget_visibility['avatar'] !== false ? '' : 'none';
        }

        var grid = $('#dashboardGrid');
        if (grid) {
            var cards = {};
            grid.querySelectorAll('[data-widget]').forEach(function(el) {
                cards[el.getAttribute('data-widget')] = el;
            });
            dashPrefs.widget_order.forEach(function(wid) {
                if (cards[wid]) grid.appendChild(cards[wid]);
            });
        }

        pollInterval = Math.max(1, Math.min(dashPrefs.polling_interval, 60)) * 1000;
    }

    // ---- Settings Panel ----

    function openSettings() {
        $('#settingsOverlay').classList.add('settings-overlay--open');
        $('#settingsPanel').classList.add('settings-panel--open');
        populateSettingsForm();
    }

    function closeSettings() {
        $('#settingsOverlay').classList.remove('settings-overlay--open');
        $('#settingsPanel').classList.remove('settings-panel--open');
    }

    function populateSettingsForm() {
        $('#settingsTitle').value = dashPrefs.title;
        $('#settingsSubtitle').value = dashPrefs.subtitle;
        $('#settingsPolling').value = dashPrefs.polling_interval;

        var accent = dashPrefs.theme.accent || '#00d4ff';
        var bg = dashPrefs.theme.background || '#0a0e17';
        var text = dashPrefs.theme.text_color || '#e8eaf6';

        $('#colorAccent').value = accent.startsWith('#') ? accent : '#00d4ff';
        $('#colorAccentHex').value = accent;
        $('#colorBg').value = bg.startsWith('#') ? bg : '#0a0e17';
        $('#colorBgHex').value = bg;
        $('#colorText').value = text.startsWith('#') ? text : '#e8eaf6';
        $('#colorTextHex').value = text;

        renderWidgetToggles();
    }

    function renderWidgetToggles() {
        var list = $('#widgetToggleList');
        if (!list) return;
        // Clear existing children safely
        while (list.firstChild) list.removeChild(list.firstChild);

        dashPrefs.widget_order.forEach(function(widgetId, idx) {
            var visible = dashPrefs.widget_visibility[widgetId] !== false;
            var label = WIDGET_LABELS[widgetId] || widgetId;

            var row = document.createElement('div');
            row.className = 'widget-toggle';
            row.setAttribute('data-widget-id', widgetId);
            row.draggable = true;

            var dragHandle = document.createElement('span');
            dragHandle.className = 'widget-toggle-drag';
            dragHandle.textContent = '\u2630'; // hamburger icon

            var checkbox = document.createElement('input');
            checkbox.className = 'widget-toggle-checkbox';
            checkbox.type = 'checkbox';
            checkbox.checked = visible;
            checkbox.setAttribute('data-wid', widgetId);

            var nameSpan = document.createElement('span');
            nameSpan.className = 'widget-toggle-name';
            nameSpan.textContent = label;

            var arrows = document.createElement('div');
            arrows.className = 'widget-toggle-arrows';

            var upBtn = document.createElement('button');
            upBtn.className = 'widget-toggle-arrow';
            upBtn.setAttribute('data-dir', 'up');
            upBtn.setAttribute('data-idx', String(idx));
            upBtn.textContent = '\u25B2';

            var downBtn = document.createElement('button');
            downBtn.className = 'widget-toggle-arrow';
            downBtn.setAttribute('data-dir', 'down');
            downBtn.setAttribute('data-idx', String(idx));
            downBtn.textContent = '\u25BC';

            arrows.appendChild(upBtn);
            arrows.appendChild(downBtn);

            row.appendChild(dragHandle);
            row.appendChild(checkbox);
            row.appendChild(nameSpan);
            row.appendChild(arrows);
            list.appendChild(row);
        });

        // Arrow button handlers
        list.querySelectorAll('.widget-toggle-arrow').forEach(function(btn) {
            btn.addEventListener('click', function(e) {
                e.preventDefault();
                var dir = this.getAttribute('data-dir');
                var idx = parseInt(this.getAttribute('data-idx'), 10);
                var order = dashPrefs.widget_order;
                if (dir === 'up' && idx > 0) {
                    var tmp = order[idx - 1]; order[idx - 1] = order[idx]; order[idx] = tmp;
                } else if (dir === 'down' && idx < order.length - 1) {
                    var tmp2 = order[idx]; order[idx] = order[idx + 1]; order[idx + 1] = tmp2;
                }
                renderWidgetToggles();
            });
        });

        // Drag-and-drop reorder
        var dragSrc = null;
        list.querySelectorAll('.widget-toggle').forEach(function(row) {
            row.addEventListener('dragstart', function(e) {
                dragSrc = this;
                this.classList.add('dragging');
                e.dataTransfer.effectAllowed = 'move';
            });
            row.addEventListener('dragend', function() { this.classList.remove('dragging'); });
            row.addEventListener('dragover', function(e) { e.preventDefault(); e.dataTransfer.dropEffect = 'move'; });
            row.addEventListener('drop', function(e) {
                e.preventDefault();
                if (dragSrc === this) return;
                var fromId = dragSrc.getAttribute('data-widget-id');
                var toId = this.getAttribute('data-widget-id');
                var order = dashPrefs.widget_order;
                var fromIdx = order.indexOf(fromId);
                var toIdx = order.indexOf(toId);
                if (fromIdx === -1 || toIdx === -1) return;
                order.splice(fromIdx, 1);
                order.splice(toIdx, 0, fromId);
                renderWidgetToggles();
            });
        });
    }

    function gatherSettingsFromForm() {
        var visibility = {};
        document.querySelectorAll('.widget-toggle-checkbox').forEach(function(cb) {
            visibility[cb.getAttribute('data-wid')] = cb.checked;
        });
        return {
            title: $('#settingsTitle').value.trim() || 'pyagentcrux',
            subtitle: $('#settingsSubtitle').value.trim() || 'neural control plane',
            theme: {
                accent: $('#colorAccentHex').value.trim() || '#00d4ff',
                background: $('#colorBgHex').value.trim() || '#0a0e17',
                text_color: $('#colorTextHex').value.trim() || '#e8eaf6'
            },
            widget_order: dashPrefs.widget_order.slice(),
            widget_visibility: visibility,
            polling_interval: parseInt($('#settingsPolling').value, 10) || 5
        };
    }

    function saveSettings() {
        var data = gatherSettingsFromForm();
        var statusEl = $('#settingsStatus');
        statusEl.textContent = 'Saving...';
        statusEl.style.color = 'var(--text-dim)';

        fetch(ENDPOINTS.settings, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCsrfToken() },
            body: JSON.stringify(data)
        }).then(function(resp) {
            if (!resp.ok) throw new Error('Save failed: ' + resp.status);
            return resp.json();
        }).then(function(result) {
            dashPrefs = result;
            applyPreferences();
            statusEl.textContent = 'Saved';
            statusEl.style.color = 'var(--green)';
            setTimeout(function() { statusEl.textContent = ''; }, 2000);
        }).catch(function(err) {
            statusEl.textContent = 'Error: ' + err.message;
            statusEl.style.color = 'var(--red)';
        });
    }

    function syncColorInputs(pickerId, hexId) {
        var picker = $(pickerId);
        var hex = $(hexId);
        if (!picker || !hex) return;
        picker.addEventListener('input', function() { hex.value = this.value; });
        hex.addEventListener('input', function() {
            if (/^#[0-9a-fA-F]{6}$/.test(this.value)) picker.value = this.value;
        });
    }

    // ---- Update Functions (dynamic content uses safe DOM or escapeHtml) ----

    function updateBrainState(data) {
        var modeText = $('#modeText');
        var brainMode = $('#brainModeDisplay');
        if (modeText) modeText.textContent = data.mode;
        if (brainMode) brainMode.textContent = data.mode;

        var totalR = $('#totalRegions');
        var healthyR = $('#healthyRegions');
        var unhealthyR = $('#unhealthyRegions');
        if (totalR) totalR.textContent = data.total_regions;
        if (healthyR) healthyR.textContent = data.healthy_count;
        if (unhealthyR) unhealthyR.textContent = data.unhealthy_count;

        var healthyCount = document.getElementById('healthyCount');
        if (healthyCount) healthyCount.textContent = data.total_regions;

        var ind = $('#brainIndicator');
        if (ind) ind.className = 'card-indicator ' + (data.unhealthy_count > 0 ? 'card-indicator--warn' : 'card-indicator--on');

        // Update region grid using safe DOM construction
        var grid = $('#regionGrid');
        if (grid) {
            while (grid.firstChild) grid.removeChild(grid.firstChild);

            if (data.regions.length === 0) {
                var empty = document.createElement('div');
                empty.className = 'empty-state';
                empty.textContent = 'No regions registered';
                grid.appendChild(empty);
            } else {
                data.regions.forEach(function(r) {
                    var cell = document.createElement('div');
                    cell.className = 'region-cell region-cell--' + (r.is_healthy ? 'healthy' : 'unhealthy');

                    var nameDiv = document.createElement('div');
                    nameDiv.className = 'region-name';
                    var link = document.createElement('a');
                    link.href = '/regions/' + encodeURIComponent(r.region) + '/';
                    link.textContent = r.region;
                    nameDiv.appendChild(link);

                    var metaDiv = document.createElement('div');
                    metaDiv.className = 'region-meta';
                    metaDiv.textContent = r.tick_count + ' ticks \u00B7 ' + r.last_tick_ago;

                    cell.appendChild(nameDiv);
                    cell.appendChild(metaDiv);
                    grid.appendChild(cell);
                });
            }
        }

        // Update regions dropdown in nav
        var dropdown = $('#regionDropdown');
        if (dropdown) {
            while (dropdown.firstChild) dropdown.removeChild(dropdown.firstChild);
            data.regions.forEach(function(r) {
                var a = document.createElement('a');
                a.href = '/regions/' + encodeURIComponent(r.region) + '/';
                a.className = 'nav-dropdown-item';
                a.textContent = r.region;
                dropdown.appendChild(a);
            });
        }

        var amygdala = data.regions.find(function(r) { return r.region === 'amygdala'; });
        if (amygdala && amygdala.state) updateEmotions(amygdala.state);
    }

    function updateEmotions(state) {
        var container = $('#emotionBars');
        if (!container) return;
        var emptyEl = $('#emotionEmpty');
        if (emptyEl) emptyEl.remove();

        // Clear and rebuild with safe DOM
        while (container.firstChild) container.removeChild(container.firstChild);

        var desc = state.description || '';
        if (desc) {
            var descDiv = document.createElement('div');
            descDiv.className = 'emotion-description';
            descDiv.textContent = desc;
            container.appendChild(descDiv);
        }

        EMOTION_DIMENSIONS.forEach(function(dim) {
            var val = state[dim];
            if (val === undefined) return;
            var pct;
            if (dim === 'valence') {
                pct = ((val + 1) / 2 * 100).toFixed(0);
            } else {
                pct = (val * 100).toFixed(0);
            }

            var row = document.createElement('div');
            row.className = 'emotion-row';

            var labelSpan = document.createElement('span');
            labelSpan.className = 'emotion-label';
            labelSpan.textContent = dim;

            var track = document.createElement('div');
            track.className = 'emotion-track';
            var fill = document.createElement('div');
            fill.className = 'emotion-fill ' + EMOTION_COLORS[dim];
            fill.style.width = pct + '%';
            track.appendChild(fill);

            var valSpan = document.createElement('span');
            valSpan.className = 'emotion-value';
            valSpan.textContent = parseFloat(val).toFixed(2);

            row.appendChild(labelSpan);
            row.appendChild(track);
            row.appendChild(valSpan);
            container.appendChild(row);
        });
    }

    function updateConversation(data) {
        var state = data.conversation_state || 'absent';
        var badge = $('#convStateBadge');
        var stateText = $('#convStateText');
        if (badge) badge.className = 'conv-state-badge conv-state-badge--' + state;
        if (stateText) stateText.textContent = state;

        var toneEl = $('#convTone');
        if (toneEl) toneEl.textContent = data.tone || '--';

        var topicEl = $('#convTopic');
        if (topicEl) topicEl.textContent = data.topic || '--';

        var intimacy = data.intimacy || 0;
        var intimacyFill = $('#convIntimacyFill');
        var intimacyVal = $('#convIntimacyValue');
        if (intimacyFill) intimacyFill.style.width = (intimacy * 100).toFixed(0) + '%';
        if (intimacyVal) intimacyVal.textContent = intimacy.toFixed(2);

        var valence = data.operator_valence || 0;
        var valenceEl = $('#convValence');
        if (valenceEl) {
            valenceEl.textContent = (valence >= 0 ? '+' : '') + valence.toFixed(2);
            if (valence > 0.15) {
                valenceEl.className = 'conv-valence-indicator conv-valence-indicator--positive';
            } else if (valence < -0.15) {
                valenceEl.className = 'conv-valence-indicator conv-valence-indicator--negative';
            } else {
                valenceEl.className = 'conv-valence-indicator conv-valence-indicator--neutral';
            }
        }

        var timeEl = $('#convTimeSince');
        if (timeEl) {
            var secs = data.seconds_since_message;
            if (secs != null) {
                if (secs < 60) timeEl.textContent = Math.floor(secs) + 's ago';
                else if (secs < 3600) timeEl.textContent = Math.floor(secs / 60) + 'm ago';
                else if (secs < 86400) timeEl.textContent = Math.floor(secs / 3600) + 'h ago';
                else timeEl.textContent = Math.floor(secs / 86400) + 'd ago';
            } else if (data.timestamp) {
                var diff = Date.now() / 1000 - data.timestamp;
                if (diff < 60) timeEl.textContent = Math.floor(diff) + 's ago';
                else if (diff < 3600) timeEl.textContent = Math.floor(diff / 60) + 'm ago';
                else if (diff < 86400) timeEl.textContent = Math.floor(diff / 3600) + 'h ago';
                else timeEl.textContent = Math.floor(diff / 86400) + 'd ago';
            } else {
                timeEl.textContent = '--';
            }
        }
    }

    function buildFeedItem(badgeClass, badgeText, timeText, contentText) {
        var item = document.createElement('div');
        item.className = 'feed-item';

        var header = document.createElement('div');
        header.className = 'feed-item-header';

        var badge = document.createElement('span');
        badge.className = 'feed-badge ' + badgeClass;
        badge.textContent = badgeText;

        var time = document.createElement('span');
        time.className = 'feed-time';
        time.textContent = timeText;

        header.appendChild(badge);
        header.appendChild(time);

        var text = document.createElement('div');
        text.className = 'feed-text';
        text.textContent = contentText;

        item.appendChild(header);
        item.appendChild(text);
        return item;
    }

    function setFeedEmpty(feedSel, msg) {
        var feed = $(feedSel);
        if (!feed) return;
        while (feed.firstChild) feed.removeChild(feed.firstChild);
        var empty = document.createElement('div');
        empty.className = 'empty-state';
        empty.textContent = msg;
        feed.appendChild(empty);
    }

    function updateMessages(data) {
        var feed = $('#messageFeed');
        if (!feed) return;
        if (!data.messages.length) {
            setFeedEmpty('#messageFeed', 'No bus messages yet');
            return;
        }
        while (feed.firstChild) feed.removeChild(feed.firstChild);

        data.messages.forEach(function(m) {
            var diff = (Date.now() / 1000 - m.timestamp);
            var ago;
            if (diff < 60) ago = Math.floor(diff) + 's ago';
            else if (diff < 3600) ago = Math.floor(diff / 60) + 'm ago';
            else if (diff < 86400) ago = Math.floor(diff / 3600) + 'h ago';
            else ago = Math.floor(diff / 86400) + 'd ago';

            feed.appendChild(buildFeedItem(
                'feed-badge--' + m.region, m.region, ago, truncate(m.content, 150)
            ));
        });
    }

    function updateEscalations(data) {
        var feed = $('#escalationFeed');
        var ind = $('#escalationIndicator');
        if (!data.escalations.length) {
            setFeedEmpty('#escalationFeed', 'No active escalations');
            if (ind) ind.className = 'card-indicator card-indicator--on';
            return;
        }
        if (ind) ind.className = 'card-indicator card-indicator--warn';
        if (!feed) return;
        while (feed.firstChild) feed.removeChild(feed.firstChild);

        data.escalations.forEach(function(e) {
            var item = document.createElement('div');
            item.className = 'feed-item';

            var header = document.createElement('div');
            header.className = 'feed-item-header';

            var badge = document.createElement('span');
            badge.className = 'feed-badge feed-badge--escalation';
            badge.textContent = e.triggered_by;

            var scoreWrap = document.createElement('span');
            scoreWrap.className = 'escalation-score';

            var bar = document.createElement('span');
            bar.className = 'score-bar';
            var barFill = document.createElement('span');
            barFill.className = 'score-fill';
            barFill.style.width = Math.min(e.score * 100, 100).toFixed(0) + '%';
            bar.appendChild(barFill);

            var scoreText = document.createTextNode(' ' + e.score.toFixed(2));
            scoreWrap.appendChild(bar);
            scoreWrap.appendChild(scoreText);

            header.appendChild(badge);
            header.appendChild(scoreWrap);

            var text = document.createElement('div');
            text.className = 'feed-text';
            text.textContent = truncate(e.context, 120);

            item.appendChild(header);
            item.appendChild(text);
            feed.appendChild(item);
        });
    }

    function updatePulse(data) {
        var ind = $('#pulseIndicator');
        if (ind) ind.className = 'card-indicator ' + (data.is_running ? 'card-indicator--on' : 'card-indicator--off');
        var modeEl = $('#pulseMode');
        if (modeEl) modeEl.textContent = data.mode;
        var sessEl = $('#pulseSessions');
        if (sessEl) sessEl.textContent = data.session_count;
        var runEl = $('#pulseRunning');
        if (runEl) runEl.textContent = data.is_running ? 'ON' : 'OFF';
        var pidEl = $('#pulsePid');
        if (pidEl) pidEl.textContent = data.pid || '-';
    }

    function updateSMS(data) {
        var feed = $('#smsFeed');
        if (!feed) return;
        if (!data.messages.length) {
            setFeedEmpty('#smsFeed', 'No messages yet');
            return;
        }
        while (feed.firstChild) feed.removeChild(feed.firstChild);

        data.messages.forEach(function(m) {
            feed.appendChild(buildFeedItem(
                'feed-badge--' + m.direction, m.direction,
                timeAgo(m.created_at), truncate(m.text, 150)
            ));
        });
    }

    function updateSessions(data) {
        var feed = $('#sessionFeed');
        if (!feed) return;
        if (!data.sessions.length) {
            setFeedEmpty('#sessionFeed', 'No sessions recorded');
            return;
        }
        while (feed.firstChild) feed.removeChild(feed.firstChild);

        data.sessions.forEach(function(s) {
            var item = document.createElement('div');
            item.className = 'session-item';

            var typeSpan = document.createElement('span');
            typeSpan.className = 'session-type';
            typeSpan.textContent = s.session_type;

            var modelSpan = document.createElement('span');
            modelSpan.className = 'session-model';
            modelSpan.textContent = s.model || 'unknown';

            var tokSpan = document.createElement('span');
            tokSpan.className = 'session-tokens';
            tokSpan.textContent = s.token_count ? s.token_count + ' tok' : timeAgo(s.started_at);

            item.appendChild(typeSpan);
            item.appendChild(modelSpan);
            item.appendChild(tokSpan);
            feed.appendChild(item);
        });
    }

    // ---- Avatar ----

    var currentAvatarUrl = '';

    function updateAvatar(data) {
        var img = $('#avatarImg');
        var mood = $('#avatarMood');
        var detail = $('#avatarDetail');

        if (data.avatar_url && data.avatar_url !== currentAvatarUrl) {
            currentAvatarUrl = data.avatar_url;
            window.__agentAvatarBase = data.avatar_url; // expose for hover-restore in avatar-anim.js
            if (!window.__agentAvatarHovering) {
                var preload = new Image();
                preload.onload = function() {
                    if (img) {
                        img.src = data.avatar_url;
                        img.style.opacity = '0';
                        requestAnimationFrame(function() { img.style.opacity = '1'; });
                    }
                };
                preload.src = data.avatar_url;
            }
        }

        if (data.description && mood) mood.textContent = data.description;

        if (data.dimensions && detail) {
            var d = data.dimensions;
            var parts = [];
            if (d.valence !== undefined) parts.push('v:' + d.valence.toFixed(2));
            if (d.arousal !== undefined) parts.push('a:' + d.arousal.toFixed(2));
            if (d.warmth !== undefined) parts.push('w:' + d.warmth.toFixed(2));
            detail.textContent = parts.join(' ');
        }
    }

    // ---- Polling Loop ----

    var pollTimerId = null;

    function poll() {
        Promise.all([
            fetchJSON(ENDPOINTS.brain),
            fetchJSON(ENDPOINTS.conversation),
            fetchJSON(ENDPOINTS.messages),
            fetchJSON(ENDPOINTS.escalations),
            fetchJSON(ENDPOINTS.pulse),
            fetchJSON(ENDPOINTS.sms),
            fetchJSON(ENDPOINTS.sessions),
            fetchJSON(ENDPOINTS.avatar),
        ]).then(function(results) {
            updateBrainState(results[0]);
            updateConversation(results[1]);
            updateMessages(results[2]);
            updateEscalations(results[3]);
            updatePulse(results[4]);
            updateSMS(results[5]);
            updateSessions(results[6]);
            updateAvatar(results[7]);
            flashRefresh();
        }).catch(function(err) {
            console.warn('Dashboard poll failed:', err);
        }).finally(function() {
            pollTimerId = setTimeout(poll, pollInterval);
        });
    }

    // ---- WebSocket (Progressive Enhancement) ----

    function connectWebSocket() {
        var protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        var ws = new WebSocket(protocol + '//' + location.host + '/ws/dashboard/');

        ws.onmessage = function(event) {
            try {
                var data = JSON.parse(event.data);
                if (data.type === 'brain_state') updateBrainState(data.payload);
                if (data.type === 'pulse_state') updatePulse(data.payload);
                flashRefresh();
            } catch (err) {
                console.warn('WebSocket message error:', err);
            }
        };

        ws.onclose = function() { setTimeout(connectWebSocket, 10000); };
        ws.onerror = function() { ws.close(); };
    }

    // ---- Init ----

    // Load preferences from API first, then apply
    fetchJSON(ENDPOINTS.settings).then(function(prefs) {
        dashPrefs = prefs;
        applyPreferences();
    }).catch(function() {
        // Use defaults if API not available
        applyPreferences();
    });

    var settingsBtn = $('#settingsBtn');
    var settingsClose = $('#settingsClose');
    var settingsOverlay = $('#settingsOverlay');
    var settingsSave = $('#settingsSave');

    if (settingsBtn) settingsBtn.addEventListener('click', openSettings);
    if (settingsClose) settingsClose.addEventListener('click', closeSettings);
    if (settingsOverlay) settingsOverlay.addEventListener('click', closeSettings);
    if (settingsSave) settingsSave.addEventListener('click', saveSettings);

    syncColorInputs('#colorAccent', '#colorAccentHex');
    syncColorInputs('#colorBg', '#colorBgHex');
    syncColorInputs('#colorText', '#colorTextHex');

    // Start polling after a short delay
    setTimeout(poll, 1500);

    // Try WebSocket
    try { connectWebSocket(); } catch (e) { /* polling handles it */ }
})();
