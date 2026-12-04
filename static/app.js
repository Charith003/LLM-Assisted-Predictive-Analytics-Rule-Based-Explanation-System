/* -- State ------------------------------------------------- */
let trained = false;

/* -- DOM helpers -------------------------------------------- */
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

function escapeHtml(value) {
  if (value === null || value === undefined) return '';
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/* -- Navigation --------------------------------------------- */
$$('.nav-link').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    const page = link.dataset.page;

    $$('.nav-link').forEach(l => l.classList.remove('active'));
    link.classList.add('active');

    $$('.page').forEach(p => p.classList.remove('active'));
    $(`#page-${page}`).classList.add('active');

    const titles = { home: 'Home', dashboard: 'Dashboard', comparison: 'Comparison', llm: 'LLM Insights' };
    $('#pageTitle').textContent = titles[page] || page;

    // Close mobile sidebar
    $('#sidebar').classList.remove('open');

    if (page === 'dashboard') loadDashboard();
    if (page === 'comparison') loadComparison();
    if (page === 'llm') loadLLMInsights();
  });
});

/* Mobile menu */
$('#menuBtn').addEventListener('click', () => $('#sidebar').classList.toggle('open'));
$('#sidebarOverlay').addEventListener('click', () => $('#sidebar').classList.remove('open'));

/* -- File Drop Zone ----------------------------------------- */
const fileDrop = $('#fileDrop');
const csvFile = $('#csvFile');
const fileLabel = $('#fileLabel');

csvFile.addEventListener('change', function () {
  if (this.files.length) {
    fileLabel.textContent = this.files[0].name;
    fileDrop.classList.add('has-file');
  } else {
    fileLabel.textContent = 'Drop CSV here or click to browse';
    fileDrop.classList.remove('has-file');
  }
});

['dragenter', 'dragover'].forEach(evt => {
  fileDrop.addEventListener(evt, e => { e.preventDefault(); fileDrop.classList.add('dragover'); });
});
['dragleave', 'drop'].forEach(evt => {
  fileDrop.addEventListener(evt, e => { e.preventDefault(); fileDrop.classList.remove('dragover'); });
});
fileDrop.addEventListener('drop', e => {
  const files = e.dataTransfer.files;
  if (files.length && files[0].name.endsWith('.csv')) {
    csvFile.files = files;
    csvFile.dispatchEvent(new Event('change'));
  }
});

/* -- Loader ------------------------------------------------- */
function showLoader(msg) {
  $('#loaderText').textContent = msg || 'Processing…';
  $('#loader').classList.remove('hidden');
}
function hideLoader() { $('#loader').classList.add('hidden'); }

function showStatus(el, type, msg) {
  const cls = type === 'ok' ? 'badge-success' : type === 'warn' ? 'badge-warn' : 'badge-danger';
  const badge = document.createElement('div');
  badge.className = `badge ${cls}`;
  badge.textContent = msg;
  el.replaceChildren(badge);
}

/* -- Step Progress ------------------------------------------ */
function setStep(n) {
  for (let i = 1; i <= 3; i++) {
    const step = $(`#step${i}`);
    const line = $(`#stepLine${i}`);
    step.classList.remove('active', 'done');
    if (line) line.classList.remove('done');

    if (i < n) {
      step.classList.add('done');
      if (line) line.classList.add('done');
    } else if (i === n) {
      step.classList.add('active');
    }
  }
}

/* -- Upload ------------------------------------------------- */
$('#uploadForm').addEventListener('submit', async e => {
  e.preventDefault();
  const file = csvFile.files[0];
  if (!file) return showStatus($('#uploadStatus'), 'warn', '⚠️ Select a CSV file first');

  showLoader('Uploading dataset…');
  const fd = new FormData();
  fd.append('csvfile', file);

  try {
    const res = await fetch('/api/upload_data', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.ok) {
      showStatus($('#uploadStatus'), 'ok', `✅ ${data.message}`);
      setStep(2);
    } else {
      showStatus($('#uploadStatus'), 'err', `❌ ${data.message}`);
    }
  } catch {
    showStatus($('#uploadStatus'), 'err', '❌ Upload failed');
  }
  hideLoader();
});

/* -- Train -------------------------------------------------- */
$('#trainForm').addEventListener('submit', async e => {
  e.preventDefault();
  const checked = [...$$('#trainForm input[name=model]:checked')].map(c => c.value);
  if (!checked.length) return showStatus($('#trainStatus'), 'warn', '⚠️ Select at least one model');

  showLoader('Training models — this may take a moment…');
  try {
    const res = await fetch('/api/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ models: checked })
    });
    const data = await res.json();
    if (data.ok) {
      trained = true;
      showStatus($('#trainStatus'), 'ok', `✅ ${data.message}`);
      renderResults(data.results, data.best_model);
      updateSidebarStatus(true);
      setStep(3);
    } else {
      showStatus($('#trainStatus'), 'err', `❌ ${data.message}`);
    }
  } catch {
    showStatus($('#trainStatus'), 'err', '❌ Training failed');
  }
  hideLoader();
});

/* -- Render Results Table ----------------------------------- */
function renderResults(results, bestModel) {
  const card = $('#resultsCard');
  card.classList.remove('hidden');
  card.scrollIntoView({ behavior: 'smooth', block: 'start' });

  $('#bestModelBadge').innerHTML =
    `<div class="badge badge-success">🏆 Best model: ${escapeHtml(bestModel)} — Fβ = ${results[bestModel].fbeta_score.toFixed(4)}</div>`;

  const tbody = $('#resultsBody');
  tbody.innerHTML = '';
  const metrics = ['accuracy', 'precision', 'recall', 'specificity', 'f1_score', 'fbeta_score', 'roc_auc'];

  for (const [name, r] of Object.entries(results)) {
    const tr = document.createElement('tr');
    if (name === bestModel) tr.classList.add('best');
    tr.innerHTML = `<td>${escapeHtml(name)}</td>` + metrics.map(m => {
      const v = r[m];
      return `<td>${v != null ? v.toFixed(4) : '—'}</td>`;
    }).join('');
    tbody.appendChild(tr);
  }
}

/* -- Chart.js instances (for cleanup on re-render) ---------- */
const charts = {};
function destroyChart(id) {
  if (charts[id]) { charts[id].destroy(); delete charts[id]; }
}

const CHART_COLORS = ['#2563eb', '#f59e0b', '#10b981', '#ef4444'];
const TOOLTIP_STYLE = {
  backgroundColor: '#0f172a',
  titleFont: { family: 'Inter', size: 13, weight: '600' },
  bodyFont: { family: 'Inter', size: 12 },
  padding: 12,
  cornerRadius: 8,
};

/* -- Dashboard ---------------------------------------------- */
async function loadDashboard() {
  if (!trained) {
    $('#dashPlaceholder').classList.remove('hidden');
    $('#dashContent').classList.add('hidden');
    return;
  }
  $('#dashPlaceholder').classList.add('hidden');
  $('#dashContent').classList.remove('hidden');

  showLoader('Loading dashboard…');
  try {
    const res = await fetch('/api/dashboard');
    const data = await res.json();

    // Metric cards
    const mc = $('#metricCards');
    mc.innerHTML = '';
    const colors = ['blue', 'green', 'orange', 'purple'];
    data.metrics.forEach((m, i) => {
      mc.innerHTML += `
        <div class="metric-card" style="--accent: var(--${colors[i % colors.length]})">
          <div class="metric-val">${m.value}</div>
          <div class="metric-lbl">${m.label}</div>
        </div>`;
    });

    // Metrics bar chart
    destroyChart('metricsChart');
    const modelNames = Object.keys(data.chart_data);
    const datasets = modelNames.map((name, i) => ({
      label: name,
      data: data.chart_data[name],
      backgroundColor: CHART_COLORS[i % CHART_COLORS.length] + 'cc',
      borderColor: CHART_COLORS[i % CHART_COLORS.length],
      borderWidth: 1,
      borderRadius: 4,
    }));
    charts['metricsChart'] = new Chart($('#metricsChart'), {
      type: 'bar',
      data: { labels: data.chart_labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          tooltip: {
            ...TOOLTIP_STYLE,
            callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(4)}` }
          },
          legend: { labels: { font: { family: 'Inter', size: 12 }, usePointStyle: true, pointStyle: 'rectRounded' } }
        },
        scales: {
          y: { beginAtZero: true, max: 1.05, ticks: { font: { family: 'Inter' } } },
          x: { ticks: { font: { family: 'Inter', weight: '600' } } }
        }
      }
    });

    // Confusion matrices (matplotlib heatmap)
    $('#cmChart').src = 'data:image/png;base64,' + data.cm_chart;
  } catch (err) {
    console.error('Dashboard error:', err);
  }
  hideLoader();
}

/* -- Comparison --------------------------------------------- */
async function loadComparison() {
  if (!trained) {
    $('#compPlaceholder').classList.remove('hidden');
    $('#compContent').classList.add('hidden');
    return;
  }
  $('#compPlaceholder').classList.add('hidden');
  $('#compContent').classList.remove('hidden');

  showLoader('Loading comparison…');
  try {
    const res = await fetch('/api/comparison');
    const data = await res.json();

    // ROC chart (scatter with lines)
    destroyChart('rocChart');
    const rocDatasets = Object.entries(data.roc_data).map(([name, d], i) => ({
      label: `${name} (AUC ${d.auc.toFixed(3)})`,
      data: d.fpr.map((fpr, j) => ({ x: fpr, y: d.tpr[j] })),
      borderColor: CHART_COLORS[i % CHART_COLORS.length],
      backgroundColor: CHART_COLORS[i % CHART_COLORS.length] + '18',
      borderWidth: 2.5,
      pointRadius: 0,
      pointHitRadius: 8,
      pointHoverRadius: 5,
      pointHoverBackgroundColor: CHART_COLORS[i % CHART_COLORS.length],
      fill: false,
      tension: 0.1,
    }));
    // Diagonal reference
    rocDatasets.push({
      label: 'Random (AUC 0.500)',
      data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
      borderColor: '#94a3af',
      borderDash: [6, 4],
      borderWidth: 1.5,
      pointRadius: 0,
      fill: false,
    });
    charts['rocChart'] = new Chart($('#rocChart'), {
      type: 'scatter',
      data: { datasets: rocDatasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        showLine: true,
        interaction: { mode: 'nearest', intersect: false },
        plugins: {
          tooltip: {
            ...TOOLTIP_STYLE,
            callbacks: {
              title: ctx => ctx[0].dataset.label,
              label: ctx => `FPR: ${ctx.parsed.x.toFixed(3)}  |  TPR: ${ctx.parsed.y.toFixed(3)}`
            }
          },
          legend: { labels: { font: { family: 'Inter', size: 12 }, usePointStyle: true } }
        },
        scales: {
          x: { title: { display: true, text: 'False Positive Rate', font: { family: 'Inter', weight: '600' } }, min: 0, max: 1 },
          y: { title: { display: true, text: 'True Positive Rate', font: { family: 'Inter', weight: '600' } }, min: 0, max: 1 }
        }
      }
    });

    // Feature importance (horizontal bar)
    destroyChart('featChart');
    const fd = data.feat_data;
    charts['featChart'] = new Chart($('#featChart'), {
      type: 'bar',
      data: {
        labels: fd.names,
        datasets: [{
          label: `Importance (${fd.model})`,
          data: fd.values,
          backgroundColor: '#10b981cc',
          borderColor: '#059669',
          borderWidth: 1,
          borderRadius: 4,
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          tooltip: {
            ...TOOLTIP_STYLE,
            callbacks: { label: ctx => `Importance: ${ctx.parsed.x.toFixed(5)}` }
          },
          legend: { display: false }
        },
        scales: {
          x: { title: { display: true, text: 'Importance', font: { family: 'Inter', weight: '600' } } },
          y: { ticks: { font: { family: 'Inter', size: 11, weight: '500' } } }
        }
      }
    });
  } catch (err) {
    console.error('Comparison error:', err);
  }
  hideLoader();
}

/* -- LLM Insights ------------------------------------------- */

// Tab switching
document.addEventListener('click', e => {
  const tab = e.target.closest('.llm-tab');
  if (!tab) return;
  $$('.llm-tab').forEach(t => t.classList.remove('active'));
  $$('.llm-tab-panel').forEach(p => p.classList.remove('active'));
  tab.classList.add('active');
  $(`#tab-${tab.dataset.tab}`).classList.add('active');
});

async function loadLLMInsights() {
  if (!trained) {
    $('#llmPlaceholder').classList.remove('hidden');
    $('#llmContent').classList.add('hidden');
    return;
  }
  $('#llmPlaceholder').classList.add('hidden');
  $('#llmContent').classList.remove('hidden');

  showLoader('Generating LLM insights…');
  try {
    const res = await fetch('/api/llm_insights');
    const d = await res.json();
    if (!d.ok) return;

    // Hero stats
    $('#llmStatFeats').textContent = d.suggestions.length;
    $('#llmStatRules').textContent = d.rules.length;
    $('#llmStatAcc').textContent = (d.tree_accuracy * 100).toFixed(0) + '%';

    // Workflow
    $('#workflowSteps').innerHTML = d.workflow.steps.map(s => `
      <div class="wf-step">
        <div class="wf-num">${s.step}</div>
        <div class="wf-body">
          <h4>${s.name}</h4>
          <p>${s.description}</p>
        </div>
      </div>
    `).join('');

    // Prompt
    $('#llmPrompt').textContent = d.prompt;

    // Features (grid)
    $('#featureSuggestions').innerHTML = d.suggestions.map(f => `
      <div class="feat-card">
        <div class="feat-name">${f.name}</div>
        <div class="feat-formula">${f.formula}</div>
        <div class="feat-rationale">${f.rationale}</div>
        <div class="feat-source">📚 ${f.source}</div>
      </div>
    `).join('');

    // Rules
    const nFail = d.rules.filter(r => r.prediction === 'FAILURE').length;
    const nSafe = d.rules.length - nFail;
    $('#rulesStats').innerHTML = `
      <div style="display:flex;gap:12px;flex-wrap:wrap">
        <div class="badge badge-danger">${nFail} Failure Rules</div>
        <div class="badge badge-success">${nSafe} Safe Rules</div>
        <div class="badge" style="background:var(--purple-light);color:var(--purple);border:1px solid rgba(124,58,237,.15)">Tree Accuracy: ${(d.tree_accuracy * 100).toFixed(1)}%</div>
      </div>`;

    $('#extractedRules').innerHTML = d.rules.map(r => {
      const cls = r.prediction === 'FAILURE' ? 'failure' : 'safe';
      const confPct = (r.confidence * 100).toFixed(0);
      return `
        <div class="rule-card ${cls}">
          <div class="rule-conditions">IF ${escapeHtml(r.conditions.join('\n   AND '))}</div>
          <div class="rule-meta">
            THEN <span class="rule-pred ${cls}">${escapeHtml(r.prediction)}</span>
            <span class="rule-conf">
              <span class="rule-conf-bar"><span class="rule-conf-fill" style="width:${confPct}%;background:var(--${cls === 'failure' ? 'red' : 'green'})"></span></span>
              ${confPct}%
            </span>
            <span>· ${escapeHtml(r.samples)} samples</span>
          </div>
        </div>`;
    }).join('');

    $('#treeText').textContent = d.tree_text;

    // Explanation
    const e = d.explanation;
    const cls = e.prediction === 'FAILURE' ? 'failure' : 'safe';
    const icon = e.prediction === 'FAILURE' ? '⚠️' : '✅';
    let html = `<div class="expl-summary ${cls}">${icon} ${escapeHtml(e.summary)}</div>`;

    html += '<div class="expl-section-title">Risk Factor Analysis</div>';
    html += e.risk_factors.map(f => {
      const levelCls = escapeHtml(String(f.level || '').toLowerCase());
      return `<div class="expl-factor">
        <strong>${escapeHtml(f.feature)}</strong> = ${escapeHtml(f.value)}
        <span class="expl-factor-level ${levelCls}">${escapeHtml(f.level)}</span>
        <br>${escapeHtml(f.explanation)}
      </div>`;
    }).join('');

    if (e.recommendations.length) {
      html += '<div class="expl-section-title">Actionable Recommendations</div>';
      html += e.recommendations.map(r => `<div class="expl-rec">${escapeHtml(r)}</div>`).join('');
    }

    $('#sampleExplanation').innerHTML = html;

  } catch (err) {
    console.error('LLM insights error:', err);
  }
  hideLoader();
}

/* -- Sidebar Status ----------------------------------------- */
function updateSidebarStatus(isTrained) {
  const dot = $('#statusDot');
  const txt = $('#statusText');
  const badge = $('#topbarBadge');
  if (isTrained) {
    dot.classList.add('trained');
    txt.textContent = 'Models trained';
    badge.innerHTML = '<span class="pulse-dot"></span> Models Ready';
  } else {
    dot.classList.remove('trained');
    txt.textContent = 'No model trained';
    badge.innerHTML = '<span class="pulse-dot"></span> Ready';
  }
}

/* -- Stage 3 Risk Assessment -------------------------------- */
const riskHistory = [];

$('#riskAssessmentForm').addEventListener('submit', async e => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const payload = {};
  for (const [k, v] of fd.entries()) {
    payload[k] = k === 'blast_type' ? v : parseFloat(v);
  }

  showLoader('Running Stage 3 risk assessment…');
  try {
    const res = await fetch('/api/risk-assessment', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    if (!d.ok) {
      const errBadge = document.createElement('div');
      errBadge.className = 'badge badge-danger';
      errBadge.textContent = `❌ ${d.message || 'Risk assessment failed'}`;
      $('#riskAssessmentOutput').replaceChildren(errBadge);
    } else {
      renderRiskAssessment(d);
      riskHistory.unshift({
        time: new Date().toLocaleTimeString(),
        label: d.prediction.predicted_label,
        risk: d.prediction.risk_category,
        prob: d.prediction.calibrated_failure_probability,
      });
      if (riskHistory.length > 5) riskHistory.pop();
      $('#riskHistoryWrap').classList.remove('hidden');
      $('#riskHistoryList').innerHTML = riskHistory.map(h =>
        `<div class="expl-rec">${escapeHtml(h.time)} — <strong>${escapeHtml(h.label)}</strong> (${escapeHtml(h.risk)}) · Prob: ${(Number(h.prob) * 100).toFixed(1)}%</div>`
      ).join('');
    }
  } catch (err) {
    const errBadge = document.createElement('div');
    errBadge.className = 'badge badge-danger';
    errBadge.textContent = '❌ Risk assessment request failed';
    $('#riskAssessmentOutput').replaceChildren(errBadge);
  }
  hideLoader();
});

function renderRiskAssessment(d) {
  const p = d.prediction;
  const r = d.rule_engine;
  const llm = d.llm_explanation;
  const cls = p.predicted_label === 'FAILURE' ? 'failure' : 'safe';
  const icon = p.predicted_label === 'FAILURE' ? '⚠️' : '✅';
  const modeBadge = llm.llm_available
    ? `<span class="badge badge-success">LLM: ${escapeHtml(llm.model)}</span>`
    : `<span class="badge badge-warn">Deterministic Fallback (LLM Offline)</span>`;

  let html = `
    <div class="expl-summary ${cls}">
      ${icon} <strong>${escapeHtml(p.predicted_label)}</strong> (${escapeHtml(p.risk_category)}) —
      Calibrated Probability: <strong>${(Number(p.calibrated_failure_probability) * 100).toFixed(2)}%</strong> |
      Validation Threshold: <strong>${(Number(p.decision_threshold) * 100).toFixed(2)}%</strong> |
      Margin: <strong>${Number(p.threshold_margin) >= 0 ? '+' : ''}${escapeHtml(p.threshold_margin)}</strong>
    </div>
    <div style="margin-bottom:12px">${modeBadge}
      <span class="badge" style="margin-left:8px">Uncertainty: ${escapeHtml(r.uncertainty_information.uncertainty_level)}</span>
    </div>`;

  if (r.warning_indicators && r.warning_indicators.length) {
    html += '<div class="expl-section-title">Warning Indicators</div>';
    html += r.warning_indicators.map(w => `<div class="expl-rec">⚠️ ${escapeHtml(w)}</div>`).join('');
  }

  const contribs = d.model_explanation.top_model_contributions || [];
  if (contribs.length) {
    html += '<div class="expl-section-title">Important Model Factors</div>';
    html += contribs.map(c =>
      `<div class="expl-factor"><strong>${escapeHtml(c.feature)}</strong> = ${escapeHtml(c.value)} · Contribution: ${escapeHtml(c.model_contribution)} (${escapeHtml(c.direction)})</div>`
    ).join('');
  }

  html += '<div class="expl-section-title">Triggered Rules</div>';
  html += r.triggered_rules.map(rule =>
    `<div class="rule-card ${rule.severity === 'HIGH' ? 'failure' : 'safe'}">
      <div class="rule-conditions">[${escapeHtml(rule.rule_type)}] ${escapeHtml(rule.rule_id)}: ${escapeHtml(rule.condition)}</div>
      <div class="rule-meta">${escapeHtml(rule.reason)}</div>
    </div>`
  ).join('');

  const sec = llm.sections;
  html += `
    <div class="expl-section-title">Structured Risk Explanation</div>
    <div class="expl-factor"><strong>A. Prediction Summary:</strong> ${escapeHtml(sec.prediction_summary)}</div>
    <div class="expl-factor"><strong>B. Risk Interpretation:</strong> ${escapeHtml(sec.risk_interpretation)}</div>
    <div class="expl-factor"><strong>C. Important Factors:</strong> ${escapeHtml(sec.important_factors)}</div>
    <div class="expl-factor"><strong>D. Rule-Based Warnings:</strong> ${escapeHtml(sec.rule_based_warnings)}</div>
    <div class="expl-factor"><strong>E. Recommendations:</strong> ${escapeHtml(sec.recommendations)}</div>
    <div class="expl-factor"><strong>F. Limitations:</strong> ${escapeHtml(sec.limitations)}</div>`;

  $('#riskAssessmentOutput').innerHTML = html;
}

/* -- Init --------------------------------------------------- */
setStep(1);
