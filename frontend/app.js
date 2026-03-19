/**
 * AML Shield Dashboard — Application Logic
 * ==========================================
 * Connects to the FastAPI scoring API and provides
 * real-time transaction risk scoring and alert management.
 */

// ── State ──────────────────────────────────────────────────
const state = {
    apiUrl: localStorage.getItem('aml_api_url') || 'http://localhost:8000',
    apiKey: localStorage.getItem('aml_api_key') || '',
    apiOnline: false,
    scoredTransactions: JSON.parse(localStorage.getItem('aml_scored') || '[]'),
    alerts: JSON.parse(localStorage.getItem('aml_alerts') || '[]'),
    stats: { scored: 0, alerts: 0, blocked: 0, avgScore: 0 },
    tierCounts: { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 },
    ruleCounts: {},
    modelAvgs: {},
};

// ── API Layer ──────────────────────────────────────────────
async function apiCall(endpoint, options = {}) {
    const headers = { 'Content-Type': 'application/json' };
    if (state.apiKey) headers['X-API-Key'] = state.apiKey;

    try {
        const res = await fetch(`${state.apiUrl}${endpoint}`, {
            ...options,
            headers: { ...headers, ...(options.headers || {}) },
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || `HTTP ${res.status}`);
        }
        return await res.json();
    } catch (e) {
        if (e.message.includes('Failed to fetch') || e.message.includes('NetworkError')) {
            setApiStatus(false);
        }
        throw e;
    }
}

async function checkHealth() {
    try {
        const data = await apiCall('/health');
        setApiStatus(data.status === 'healthy');
        return data;
    } catch {
        setApiStatus(false);
        return null;
    }
}

async function scoreTransaction(txData) {
    return apiCall('/score', {
        method: 'POST',
        body: JSON.stringify(txData),
    });
}

async function getThresholds() {
    return apiCall('/thresholds');
}

// ── UI: API Status ─────────────────────────────────────────
function setApiStatus(online) {
    state.apiOnline = online;
    const el = document.getElementById('api-status');
    const dot = el.querySelector('.status-dot');
    dot.className = `status-dot ${online ? 'online' : 'offline'}`;
    el.querySelector('span:last-child').textContent = online ? 'API Online' : 'API Offline';
}

// ── UI: Navigation ─────────────────────────────────────────
function initNavigation() {
    document.querySelectorAll('.nav-item').forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const view = item.dataset.view;
            switchView(view);
        });
    });

    document.getElementById('menu-toggle')?.addEventListener('click', () => {
        document.getElementById('sidebar').classList.toggle('open');
    });
}

function switchView(viewName) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

    const view = document.getElementById(`view-${viewName}`);
    const nav = document.querySelector(`[data-view="${viewName}"]`);
    if (view) view.classList.add('active');
    if (nav) nav.classList.add('active');

    const titles = {
        dashboard: 'Dashboard',
        scoring: 'Score Transaction',
        alerts: 'Alerts',
        analytics: 'Analytics',
        settings: 'Settings',
    };
    document.getElementById('page-title').textContent = titles[viewName] || viewName;
    document.getElementById('sidebar').classList.remove('open');
}

// ── UI: Scoring Form ───────────────────────────────────────
function initScoringForm() {
    const form = document.getElementById('scoring-form');
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const btn = document.getElementById('score-btn');
        btn.disabled = true;
        btn.innerHTML = '<span class="spinner"></span> Scoring...';

        const txData = {
            transaction_id: document.getElementById('tx-id').value || `TX-${Date.now()}`,
            amount: parseFloat(document.getElementById('tx-amount').value),
            sender_id: document.getElementById('tx-sender').value,
            receiver_id: document.getElementById('tx-receiver').value,
            transaction_type: document.getElementById('tx-type').value,
            sender_old_balance: parseFloat(document.getElementById('tx-sender-bal').value) || 0,
            sender_new_balance: parseFloat(document.getElementById('tx-sender-new-bal').value) || 0,
            country_code: document.getElementById('tx-country').value || null,
            is_pep: document.getElementById('tx-pep').checked,
            is_sanctioned: document.getElementById('tx-sanctioned').checked,
        };

        try {
            const result = await scoreTransaction(txData);
            displayScoreResult(result);
            addToHistory(result, txData);
            updateStats();
        } catch (err) {
            alert(`Scoring failed: ${err.message}`);
        } finally {
            btn.disabled = false;
            btn.innerHTML = '⚡ Score Transaction';
        }
    });
}

function displayScoreResult(result) {
    const card = document.getElementById('score-result-card');
    card.style.display = 'block';

    // Animate gauge
    const score = result.risk_score;
    const ratio = score / 100;
    const totalLen = 251.2;
    const offset = totalLen * (1 - ratio);
    document.getElementById('gauge-fill').style.strokeDashoffset = offset;

    const gaugeValue = document.getElementById('gauge-value');
    animateNumber(gaugeValue, 0, score, 800);

    const label = document.getElementById('gauge-label');
    label.textContent = result.risk_tier;
    label.style.color = tierColor(result.risk_tier);

    // Details
    const details = document.getElementById('result-details');
    details.innerHTML = `
        <div class="detail-item"><span class="detail-label">Transaction</span><span class="detail-value">${result.transaction_id}</span></div>
        <div class="detail-item"><span class="detail-label">Latency</span><span class="detail-value">${result.latency_ms?.toFixed(1) || '—'}ms</span></div>
        <div class="detail-item"><span class="detail-label">Scored At</span><span class="detail-value">${new Date(result.scored_at).toLocaleTimeString()}</span></div>
        <div class="detail-item"><span class="detail-label">Risk Tier</span><span class="detail-value" style="color:${tierColor(result.risk_tier)}">${result.risk_tier}</span></div>
    `;

    // Actions
    const actions = document.getElementById('result-actions');
    let actionHtml = '';
    if (result.should_block) actionHtml += '<span class="action-tag block">🚫 AUTO-BLOCK</span>';
    if (result.should_sar_review) actionHtml += '<span class="action-tag sar">📋 SAR REVIEW</span>';
    if (result.should_alert) actionHtml += '<span class="action-tag alert">⚠️ ALERT</span>';
    if (!result.should_alert) actionHtml += '<span class="action-tag pass">✅ PASS</span>';
    actions.innerHTML = actionHtml;

    // Flags
    const flags = document.getElementById('result-flags');
    flags.innerHTML = (result.rule_flags || [])
        .map(f => `<span class="flag-tag">${f}</span>`).join('');

    // Models
    const models = document.getElementById('result-models');
    const mc = result.model_contributions || {};
    models.innerHTML = Object.entries(mc).map(([name, score]) => `
        <div class="model-row">
            <span class="model-name">${name}</span>
            <div class="model-bar-track">
                <div class="model-bar-fill" style="width: ${(score * 100).toFixed(0)}%"></div>
            </div>
            <span class="model-score">${(score * 100).toFixed(1)}%</span>
        </div>
    `).join('');
}

function addToHistory(result, txData) {
    const entry = {
        ...result,
        amount: txData.amount,
        timestamp: new Date().toISOString(),
    };
    state.scoredTransactions.unshift(entry);
    if (state.scoredTransactions.length > 200) state.scoredTransactions.pop();

    // Track as alert if should_alert
    if (result.should_alert) {
        state.alerts.unshift(entry);
        if (state.alerts.length > 100) state.alerts.pop();
    }

    // Persist
    localStorage.setItem('aml_scored', JSON.stringify(state.scoredTransactions));
    localStorage.setItem('aml_alerts', JSON.stringify(state.alerts));

    // Track stats
    state.tierCounts[result.risk_tier] = (state.tierCounts[result.risk_tier] || 0) + 1;
    (result.rule_flags || []).forEach(f => {
        state.ruleCounts[f] = (state.ruleCounts[f] || 0) + 1;
    });

    const mc = result.model_contributions || {};
    for (const [model, score] of Object.entries(mc)) {
        if (!state.modelAvgs[model]) state.modelAvgs[model] = { sum: 0, count: 0 };
        state.modelAvgs[model].sum += score;
        state.modelAvgs[model].count += 1;
    }

    renderDashboard();
    renderAlerts();
    renderAnalytics();
}

// ── UI: Dashboard ──────────────────────────────────────────
function updateStats() {
    const txs = state.scoredTransactions;
    state.stats.scored = txs.length;
    state.stats.alerts = state.alerts.length;
    state.stats.blocked = txs.filter(t => t.should_block).length;
    state.stats.avgScore = txs.length
        ? (txs.reduce((s, t) => s + t.risk_score, 0) / txs.length).toFixed(1)
        : 0;

    document.getElementById('kpi-scored').textContent = state.stats.scored;
    document.getElementById('kpi-alerts').textContent = state.stats.alerts;
    document.getElementById('kpi-blocked').textContent = state.stats.blocked;
    document.getElementById('kpi-avg-score').textContent = state.stats.avgScore;
    document.getElementById('alerts-badge').textContent = state.stats.alerts;
}

function renderDashboard() {
    updateStats();

    // Risk distribution chart
    const bars = document.getElementById('risk-bars');
    const buckets = new Array(10).fill(0);
    state.scoredTransactions.forEach(tx => {
        const idx = Math.min(Math.floor(tx.risk_score / 10), 9);
        buckets[idx]++;
    });
    const maxBucket = Math.max(...buckets, 1);

    bars.innerHTML = buckets.map((count, i) => {
        const h = (count / maxBucket) * 100;
        const color = i < 3 ? 'var(--green)' : i < 5 ? 'var(--amber)' : i < 7 ? 'var(--orange)' : 'var(--red)';
        return `<div class="chart-bar" style="height:${Math.max(h, 2)}%;background:${color}" data-label="${i*10}-${i*10+9}" title="${count} transactions"></div>`;
    }).join('');

    // Recent transactions
    const recent = document.getElementById('recent-transactions');
    if (state.scoredTransactions.length === 0) {
        recent.innerHTML = '<div class="empty-state">No transactions scored yet</div>';
        return;
    }
    recent.innerHTML = state.scoredTransactions.slice(0, 10).map(tx => `
        <div class="recent-item">
            <span class="recent-tx-id">${tx.transaction_id}</span>
            <span class="recent-amount">$${(tx.amount || 0).toLocaleString()}</span>
            <span class="risk-badge ${tx.risk_tier.toLowerCase()}">${tx.risk_tier} ${tx.risk_score.toFixed(0)}</span>
        </div>
    `).join('');
}

// ── UI: Alerts ─────────────────────────────────────────────
function renderAlerts(filter = 'all') {
    const list = document.getElementById('alerts-list');
    let alerts = state.alerts;

    if (filter !== 'all') {
        alerts = alerts.filter(a => a.risk_tier === filter);
    }

    if (alerts.length === 0) {
        list.innerHTML = '<div class="empty-state">No alerts match the current filter</div>';
        return;
    }

    list.innerHTML = alerts.map(a => `
        <div class="alert-card ${a.risk_tier.toLowerCase()}">
            <div class="alert-score-circle ${a.risk_tier.toLowerCase()}">${a.risk_score.toFixed(0)}</div>
            <div class="alert-info">
                <div class="alert-tx-id">${a.transaction_id}</div>
                <div class="alert-details">$${(a.amount || 0).toLocaleString()} • ${a.risk_tier}</div>
                <div class="alert-flags">
                    ${(a.rule_flags || []).map(f => `<span class="flag-tag">${f}</span>`).join('')}
                </div>
            </div>
            <span class="alert-time">${new Date(a.timestamp).toLocaleTimeString()}</span>
        </div>
    `).join('');
}

function initAlertFilters() {
    document.querySelectorAll('.filter-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            renderAlerts(btn.dataset.filter);
        });
    });
}

// ── UI: Analytics ──────────────────────────────────────────
function renderAnalytics() {
    const total = state.scoredTransactions.length || 1;

    // Tier distribution
    for (const tier of ['critical', 'high', 'medium', 'low']) {
        const count = state.tierCounts[tier.toUpperCase()] || 0;
        const pct = (count / total) * 100;
        document.getElementById(`bar-${tier}`).style.width = `${pct}%`;
        document.getElementById(`count-${tier}`).textContent = count;
    }

    // Rule frequency
    const ruleList = document.getElementById('rule-frequency');
    const rules = Object.entries(state.ruleCounts).sort((a, b) => b[1] - a[1]);
    if (rules.length === 0) {
        ruleList.innerHTML = '<div class="empty-state">No rules triggered yet</div>';
    } else {
        ruleList.innerHTML = rules.map(([name, count]) => `
            <div class="rule-item">
                <span class="rule-name">${name}</span>
                <span class="rule-count">${count}</span>
            </div>
        `).join('');
    }

    // Model comparison
    const modelDiv = document.getElementById('model-comparison');
    const models = Object.entries(state.modelAvgs);
    if (models.length === 0) {
        modelDiv.innerHTML = '<div class="empty-state">Score transactions to see model comparisons</div>';
    } else {
        modelDiv.innerHTML = models.map(([name, data]) => {
            const avg = (data.sum / data.count) * 100;
            return `
                <div class="model-row" style="margin-bottom:12px">
                    <span class="model-name">${name}</span>
                    <div class="model-bar-track">
                        <div class="model-bar-fill" style="width:${avg.toFixed(0)}%"></div>
                    </div>
                    <span class="model-score">${avg.toFixed(1)}%</span>
                </div>
            `;
        }).join('');
    }
}

// ── UI: Settings ───────────────────────────────────────────
function initSettings() {
    document.getElementById('api-url').value = state.apiUrl;
    document.getElementById('api-key-input').value = state.apiKey;

    document.getElementById('save-settings').addEventListener('click', async () => {
        state.apiUrl = document.getElementById('api-url').value.replace(/\/+$/, '');
        state.apiKey = document.getElementById('api-key-input').value;
        localStorage.setItem('aml_api_url', state.apiUrl);
        localStorage.setItem('aml_api_key', state.apiKey);
        await checkHealth();
        await loadThresholds();
    });
}

async function loadThresholds() {
    try {
        const th = await getThresholds();
        document.getElementById('th-alert').textContent = th.alert_threshold;
        document.getElementById('th-sar').textContent = th.sar_threshold;
        document.getElementById('th-block').textContent = th.auto_block_threshold;
    } catch {
        document.getElementById('th-alert').textContent = '—';
        document.getElementById('th-sar').textContent = '—';
        document.getElementById('th-block').textContent = '—';
    }
}

// ── Helpers ────────────────────────────────────────────────
function tierColor(tier) {
    const colors = {
        CRITICAL: 'var(--red)',
        HIGH: 'var(--orange)',
        MEDIUM: 'var(--amber)',
        LOW: 'var(--green)',
    };
    return colors[tier] || 'var(--text-secondary)';
}

function animateNumber(el, from, to, duration) {
    const start = performance.now();
    function update(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = from + (to - from) * eased;
        el.textContent = current.toFixed(1);
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

// ── Bootstrap ──────────────────────────────────────────────
function rebuildStatsFromHistory() {
    state.tierCounts = { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 };
    state.ruleCounts = {};
    state.modelAvgs = {};

    state.scoredTransactions.forEach(tx => {
        state.tierCounts[tx.risk_tier] = (state.tierCounts[tx.risk_tier] || 0) + 1;
        (tx.rule_flags || []).forEach(f => {
            state.ruleCounts[f] = (state.ruleCounts[f] || 0) + 1;
        });
        const mc = tx.model_contributions || {};
        for (const [model, score] of Object.entries(mc)) {
            if (!state.modelAvgs[model]) state.modelAvgs[model] = { sum: 0, count: 0 };
            state.modelAvgs[model].sum += score;
            state.modelAvgs[model].count += 1;
        }
    });
}

async function init() {
    initNavigation();
    initScoringForm();
    initAlertFilters();
    initSettings();
    rebuildStatsFromHistory();
    renderDashboard();
    renderAlerts();
    renderAnalytics();
    await checkHealth();
    await loadThresholds();

    // Health check every 30s
    setInterval(checkHealth, 30000);
}

document.addEventListener('DOMContentLoaded', init);
