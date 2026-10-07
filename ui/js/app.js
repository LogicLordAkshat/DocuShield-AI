/**
 * DocuShield AI — Main Application Logic
 *
 * Advanced multi-layer document forgery detection and forensics dashboard.
 */

let currentResult = null;
let activeMode    = 'classic';   // 'classic' | 'ai-id'

document.addEventListener('DOMContentLoaded', initializeApp);

function initializeApp() {
    setupPipelineTabs();
    setupClassicForm();
    setupAiIdForm();
    setupSettingsModal();
    setupDownloadButton();
    checkAPIHealth();
}

// ── Pipeline tab switching ───────────────────────────────────────────────────

function setupPipelineTabs() {
    document.querySelectorAll('[data-mode]').forEach(btn => {
        btn.addEventListener('click', () => {
            activeMode = btn.dataset.mode;
            document.querySelectorAll('[data-mode]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            document.querySelectorAll('.pipeline-panel').forEach(p => p.classList.remove('active'));
            document.getElementById(`panel-${activeMode}`).classList.add('active');
            hideResults();
            hideError();
        });
    });
}

// ── Classic Forgery Detection ────────────────────────────────────────────────

function setupClassicForm() {
    document.getElementById('classicForm').addEventListener('submit', handleClassicSubmit);
    document.getElementById('classicFile').addEventListener('change', handleFilePreview);
}

async function handleClassicSubmit(event) {
    event.preventDefault();

    const file         = document.getElementById('classicFile').files[0];
    const documentType = document.getElementById('documentType').value;
    const includeHeatmap       = document.getElementById('includeHeatmap').checked;
    const includeBoundingBoxes = document.getElementById('includeBoundingBoxes').checked;

    if (!file) { showError('Please select a file'); return; }

    showProgress();
    hideError();
    hideResults();

    try {
        const base64 = await fileToBase64(file);
        const result = await api.analyzeDocument(base64, {
            document_type:          documentType,
            include_heatmap:        includeHeatmap,
            include_bounding_boxes: includeBoundingBoxes,
        });
        currentResult = result;
        displayClassicResults(result);
    } catch (err) {
        showError(err.message || 'Analysis failed. Please try again.');
    } finally {
        hideProgress();
    }
}

// ── AI-Generated ID Detection ────────────────────────────────────────────────

function setupAiIdForm() {
    document.getElementById('aiIdForm').addEventListener('submit', handleAiIdSubmit);
    document.getElementById('aiIdFile').addEventListener('change', handleFilePreview);
}

async function handleAiIdSubmit(event) {
    event.preventDefault();

    const file = document.getElementById('aiIdFile').files[0];
    if (!file) { showError('Please select a file'); return; }

    showProgress();
    hideError();
    hideResults();

    try {
        const result = await api.analyzeAiId(file);
        currentResult = result;
        displayAiIdResults(result);
    } catch (err) {
        showError(err.message || 'AI-ID analysis failed. Please try again.');
    } finally {
        hideProgress();
    }
}

// ── File preview ─────────────────────────────────────────────────────────────

function handleFilePreview(event) {
    const file = event.target.files[0];
    if (!file) return;

    if (file.size > 10 * 1024 * 1024) {
        showError('File size exceeds 10 MB limit');
        event.target.value = '';
        return;
    }

    if (file.type.startsWith('image/')) {
        const reader = new FileReader();
        reader.onload = e => {
            document.getElementById('documentPreview').src = e.target.result;
            document.getElementById('previewCard').style.display = 'block';
        };
        reader.readAsDataURL(file);
    } else {
        document.getElementById('previewCard').style.display = 'none';
    }
}

// ── Display: Classic results ─────────────────────────────────────────────────

function displayClassicResults(result) {
    showResultsCard();

    const verdict = result.verdict;
    setVerdictBadge(verdict, result.message);

    // Fraud probability bar
    const fraudProb = result.fraud_probability;
    document.getElementById('fraudProbability').textContent = `${fraudProb.toFixed(1)}%`;
    const fraudBar = document.getElementById('fraudProbabilityBar');
    fraudBar.style.width    = `${fraudProb}%`;
    fraudBar.textContent    = `${fraudProb.toFixed(1)}%`;
    fraudBar.className      = `progress-bar ${getBarColor(fraudProb)}`;

    // Confidence bar
    const confPct = (result.confidence * 100).toFixed(1);
    document.getElementById('confidence').textContent    = `${confPct}%`;
    document.getElementById('confidenceBar').style.width = `${confPct}%`;

    // Meta
    document.getElementById('detectedDocType').textContent = result.document_type;
    document.getElementById('processingTime').textContent  = `${result.processing_time_ms} ms`;

    // Detector breakdown
    displayDetectorScores(result.analysis);
    displayAllFlags(result.analysis);
    displayHeatmap(result.analysis);

    // Hide AI-ID-specific panels
    document.getElementById('aiProbSection').style.display   = 'none';
    document.getElementById('shapSection').style.display     = 'none';
    document.getElementById('signalsSection').style.display  = 'none';
    document.getElementById('heatmapFftSection').style.display = 'none';

    document.getElementById('resultsCard').scrollIntoView({ behavior: 'smooth' });
}

// ── Display: AI-ID results ────────────────────────────────────────────────────

function displayAiIdResults(result) {
    showResultsCard();

    const verdict = result.verdict;
    // Map AI-ID verdicts to badge styles
    const verdictLabel = verdict === 'AI_GENERATED' ? 'AI GENERATED' :
                         verdict === 'AUTHENTIC'     ? 'AUTHENTIC'    : verdict;
    setVerdictBadge(verdict, `Confidence: ${(result.confidence * 100).toFixed(1)}%`, verdictLabel);

    // AI probability bar
    const aiProb = (result.ai_probability * 100);
    document.getElementById('aiProbSection').style.display = 'block';
    document.getElementById('aiProbability').textContent   = `${aiProb.toFixed(1)}%`;
    const aiBar = document.getElementById('aiProbabilityBar');
    aiBar.style.width = `${aiProb}%`;
    aiBar.textContent = `${aiProb.toFixed(1)}%`;
    aiBar.className   = `progress-bar ${getBarColor(aiProb)}`;

    // Hide classic-only panels
    document.getElementById('fraudProbSection').style.display    = 'none';
    document.getElementById('detectorSection').style.display     = 'none';
    document.getElementById('flagsSection').style.display        = 'none';
    document.getElementById('elaHeatmapSection').style.display   = 'none';

    // SHAP top features
    displayShap(result.shap_top5 || []);

    // FFT heatmap
    if (result.heatmaps && result.heatmaps.fft) {
        document.getElementById('heatmapFftSection').style.display = 'block';
        document.getElementById('heatmapFftImage').src =
            `data:image/png;base64,${result.heatmaps.fft}`;
    } else {
        document.getElementById('heatmapFftSection').style.display = 'none';
    }

    // ELA heatmap
    if (result.heatmaps && result.heatmaps.ela) {
        document.getElementById('elaHeatmapSection').style.display = 'block';
        document.getElementById('heatmapImage').src =
            `data:image/png;base64,${result.heatmaps.ela}`;
    }

    // Signal table
    displaySignals(result.signals || {});

    document.getElementById('processingTime').textContent =
        result.analysis?.timings_ms?.total
            ? `${result.analysis.timings_ms.total} ms`
            : '-';

    document.getElementById('resultsCard').scrollIntoView({ behavior: 'smooth' });
}

// ── Sub-renderers ─────────────────────────────────────────────────────────────

function setVerdictBadge(verdict, subText, overrideLabel) {
    const colorMap = {
        AUTHENTIC:    'bg-success',
        SUSPICIOUS:   'bg-warning',
        FAKE:         'bg-danger',
        AI_GENERATED: 'bg-danger',
    };
    const headerMap = {
        AUTHENTIC:    'card-header bg-success text-white',
        SUSPICIOUS:   'card-header bg-warning',
        FAKE:         'card-header bg-danger text-white',
        AI_GENERATED: 'card-header bg-danger text-white',
    };
    const label = overrideLabel || verdict;
    const cls   = colorMap[verdict] || 'bg-secondary';

    document.getElementById('verdictBadge').innerHTML =
        `<span class="badge ${cls}">${label}</span>`;
    document.getElementById('verdictMessage').textContent = subText || '';
    document.getElementById('resultsHeader').className   =
        headerMap[verdict] || 'card-header bg-secondary text-white';
}

function displayDetectorScores(analysis) {
    const container = document.getElementById('detectorScores');
    container.innerHTML = '';

    const detectors = {
        visual_forensics:    'Visual Forensics',
        metadata_analysis:   'Metadata Analysis',
        ocr_consistency:     'OCR Consistency',
        cnn_detection:       'CNN Detection',
        diffusion_artifacts: 'Diffusion Artifacts',
        structural_analysis: 'Structural Analysis',
    };

    for (const [key, name] of Object.entries(detectors)) {
        if (!analysis[key]) continue;
        const { score, confidence } = analysis[key];
        container.innerHTML += `
            <div class="mb-3">
                <div class="d-flex justify-content-between">
                    <span><strong>${name}</strong></span>
                    <span>${score.toFixed(1)}%
                        <small class="text-muted">(conf: ${(confidence * 100).toFixed(0)}%)</small>
                    </span>
                </div>
                <div class="progress">
                    <div class="progress-bar ${getBarColor(score)}"
                         role="progressbar" style="width:${score}%"></div>
                </div>
            </div>`;
    }
}

function displayAllFlags(analysis) {
    const container = document.getElementById('flagsList');
    container.innerHTML = '';
    let allFlags = [];
    for (const det of Object.values(analysis)) {
        if (det.flags?.length) allFlags = allFlags.concat(det.flags);
    }
    if (!allFlags.length) {
        container.innerHTML =
            '<p class="text-success"><i class="bi bi-check-circle"></i> No issues detected</p>';
    } else {
        container.innerHTML = allFlags.map(f =>
            `<div class="alert alert-warning py-2 mb-2">
                <i class="bi bi-exclamation-triangle"></i> ${f}
             </div>`
        ).join('');
    }
}

function displayHeatmap(analysis) {
    const b64 = analysis?.visual_forensics?.evidence?.ela_heatmap_base64;
    const sec = document.getElementById('elaHeatmapSection');
    if (b64) {
        document.getElementById('heatmapImage').src = `data:image/png;base64,${b64}`;
        sec.style.display = 'block';
    } else {
        sec.style.display = 'none';
    }
}

function displayShap(shap_top5) {
    const container = document.getElementById('shapSection');
    container.style.display = shap_top5.length ? 'block' : 'none';
    if (!shap_top5.length) return;

    const maxShap = Math.max(...shap_top5.map(s => Math.abs(s.shap)), 0.001);
    container.querySelector('#shapList').innerHTML = shap_top5.map(item => {
        const barWidth = Math.round((Math.abs(item.shap) / maxShap) * 100);
        const barColor = item.shap > 0 ? '#dc354533' : '#19875433';
        return `
            <div class="d-flex align-items-center mb-2">
                <span class="me-2 text-monospace" style="min-width:180px;font-size:.82rem">
                    ${item.feature}
                </span>
                <span class="shap-bar" style="width:${barWidth}px;background:${barColor}"></span>
                <span class="ms-2 text-muted" style="font-size:.8rem">
                    ${item.shap > 0 ? '+' : ''}${item.shap.toFixed(4)}
                    (val: ${(+item.value).toFixed(3)})
                </span>
            </div>`;
    }).join('');
}

function displaySignals(signals) {
    const container = document.getElementById('signalsSection');
    const tbody     = document.getElementById('signalsBody');
    const keys      = Object.keys(signals);
    if (!keys.length) { container.style.display = 'none'; return; }

    container.style.display = 'block';
    tbody.innerHTML = keys.map(k =>
        `<tr>
            <td>${k}</td>
            <td>${typeof signals[k] === 'number' ? signals[k].toFixed(4) : signals[k]}</td>
         </tr>`
    ).join('');
}

// ── Settings modal ────────────────────────────────────────────────────────────

function setupSettingsModal() {
    const apiUrlInput = document.getElementById('apiUrl');
    const apiKeyInput = document.getElementById('apiKey');
    const saveBtn     = document.getElementById('saveSettings');

    apiUrlInput.value = localStorage.getItem('docushield_api_url') || 'http://localhost:9100';
    apiKeyInput.value = localStorage.getItem('docushield_api_key') || '';

    saveBtn.addEventListener('click', () => {
        const url = apiUrlInput.value.trim();
        const key = apiKeyInput.value.trim();
        if (!url) { alert('Please enter the API URL'); return; }
        api.setConfig(url, key);
        bootstrap.Modal.getInstance(document.getElementById('settingsModal'))?.hide();
        showSuccess('Settings saved!');
    });

    // Auto-open on first visit if no url configured
    if (!localStorage.getItem('docushield_api_url')) {
        setTimeout(() => {
            new bootstrap.Modal(document.getElementById('settingsModal')).show();
        }, 600);
    }
}

// ── Health check ──────────────────────────────────────────────────────────────

async function checkAPIHealth() {
    if (!api.baseUrl) return;
    try {
        await api.checkHealth();
    } catch {
        // Silently ignore — user may not have configured settings yet
    }
}

// ── Download report ───────────────────────────────────────────────────────────

function setupDownloadButton() {
    document.getElementById('downloadReport').addEventListener('click', () => {
        if (!currentResult) return;
        const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: 'application/json' });
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement('a');
        a.href     = url;
        a.download = `docushield-report-${currentResult.request_id || Date.now()}.json`;
        a.click();
        URL.revokeObjectURL(url);
    });
}

// ── Utilities ─────────────────────────────────────────────────────────────────

function fileToBase64(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload  = () => resolve(reader.result.split(',')[1]);
        reader.onerror = reject;
        reader.readAsDataURL(file);
    });
}

function getBarColor(score) {
    if (score < 50)  return 'bg-success';
    if (score < 80)  return 'bg-warning';
    return 'bg-danger';
}

function showResultsCard() {
    document.getElementById('resultsCard').style.display = 'block';
    // Reset all optional sections; renderers turn them on as needed
    ['fraudProbSection','detectorSection','flagsSection','elaHeatmapSection',
     'aiProbSection','shapSection','signalsSection','heatmapFftSection']
        .forEach(id => { document.getElementById(id).style.display = 'block'; });
}

function showProgress() {
    document.getElementById('progressContainer').style.display = 'block';
    document.querySelectorAll('.analyzeBtn').forEach(b => b.disabled = true);
}

function hideProgress() {
    document.getElementById('progressContainer').style.display = 'none';
    document.querySelectorAll('.analyzeBtn').forEach(b => b.disabled = false);
}

function showError(msg) {
    document.getElementById('errorMessage').textContent = msg;
    document.getElementById('errorAlert').style.display = 'block';
}

function hideError()   { document.getElementById('errorAlert').style.display   = 'none'; }
function hideResults() { document.getElementById('resultsCard').style.display  = 'none'; }

function showSuccess(msg) {
    const div = document.createElement('div');
    div.className = 'alert alert-success alert-dismissible fade show position-fixed top-0 start-50 translate-middle-x mt-3';
    div.style.zIndex = '9999';
    div.innerHTML = `<i class="bi bi-check-circle"></i> ${msg}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>`;
    document.body.appendChild(div);
    setTimeout(() => div.remove(), 3000);
}
