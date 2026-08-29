// MindScore ML Frontend Logic

// Auto-detect API backend URL:
// If running from FastAPI (port 8000), use relative path ""; otherwise (e.g. VS Code Live Server on port 5500 or file://) point to http://127.0.0.1:8000
const API_BASE_URL = (window.location.port === "8000") ? "" : "http://127.0.0.1:8000";

document.addEventListener('DOMContentLoaded', () => {
    initSliders();
    fixPlotImagesForExternalOrigins();
    fetchModelInfo();
    setupFormHandler();
    // Run an initial evaluation with default values
    runPrediction();
});

// Update plot image URLs if opened via VS Code Live Server or external port
function fixPlotImagesForExternalOrigins() {
    if (API_BASE_URL !== "") {
        const plotImgs = document.querySelectorAll('.plot-img');
        plotImgs.forEach(img => {
            const currentSrc = img.getAttribute('src');
            if (currentSrc && currentSrc.startsWith('/static/')) {
                img.src = `${API_BASE_URL}${currentSrc}`;
            }
        });
    }
}

// Slider display binding
function initSliders() {
    const sliders = document.querySelectorAll('.custom-slider');
    sliders.forEach(slider => {
        const valDisplay = document.getElementById(`${slider.id}_val`);
        if (valDisplay) {
            valDisplay.textContent = slider.value;
            slider.addEventListener('input', (e) => {
                valDisplay.textContent = e.target.value;
            });
        }
    });
}

// Fetch model metadata on startup
async function fetchModelInfo() {
    try {
        const res = await fetch(`${API_BASE_URL}/api/model-info`);
        if (res.ok) {
            const result = await res.json();
            if (result.success && result.data) {
                const d = result.data;
                const bestName = d.best_model_name || 'Gradient Boosting';
                const r2 = d.metrics ? d.metrics.r2_score : '--';
                const rmse = d.metrics ? d.metrics.rmse : '--';

                const nameEl = document.getElementById('best-model-name');
                const r2El = document.getElementById('model-r2');
                const rmseEl = document.getElementById('model-rmse');

                if (nameEl) nameEl.textContent = bestName;
                if (r2El) r2El.textContent = r2;
                if (rmseEl) rmseEl.textContent = rmse;
            }
        }
    } catch (err) {
        console.warn('Could not load model info from backend:', err);
    }
}

// Form Submission
function setupFormHandler() {
    const form = document.getElementById('prediction-form');
    if (form) {
        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            await runPrediction();
        });
    }
}

// Extract form data
function getFormData() {
    return {
        age: parseInt(document.getElementById('age').value, 10),
        gender: document.getElementById('gender').value,
        sleep_hours: parseFloat(document.getElementById('sleep_hours').value),
        work_study_hours: parseFloat(document.getElementById('work_study_hours').value),
        physical_activity_hr_wk: parseFloat(document.getElementById('physical_activity_hr_wk').value),
        screen_time_hr_day: parseFloat(document.getElementById('screen_time_hr_day').value),
        social_interaction_rating: parseInt(document.getElementById('social_interaction_rating').value, 10),
        work_life_balance_rating: parseInt(document.getElementById('work_life_balance_rating').value, 10),
        stress_level: parseInt(document.getElementById('stress_level').value, 10),
        mindfulness_min_day: parseInt(document.getElementById('mindfulness_min_day').value, 10),
        caffeine_intake_cups: parseInt(document.getElementById('caffeine_intake_cups').value, 10),
        diet_quality_score: parseInt(document.getElementById('diet_quality_score').value, 10),
        support_system_available: document.getElementById('support_system_available').value
    };
}

// Run prediction API call
async function runPrediction() {
    const btn = document.getElementById('calculate-btn');
    if (btn) {
        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
        btn.disabled = true;
    }

    try {
        const payload = getFormData();
        const response = await fetch(`${API_BASE_URL}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            throw new Error(`Server returned HTTP ${response.status}`);
        }

        const json = await response.json();
        if (json.success && json.data) {
            updateDashboard(json.data);
        }
    } catch (err) {
        console.error('Prediction request failed:', err);
        showConnectionErrorNotice();
    } finally {
        if (btn) {
            btn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Predict Mental Health Score';
            btn.disabled = false;
        }
    }
}

// Friendly connection guide if server is not running
function showConnectionErrorNotice() {
    const sumEl = document.getElementById('result-summary');
    const catEl = document.getElementById('result-category');
    const badgeEl = document.getElementById('result-badge');

    if (badgeEl) {
        badgeEl.textContent = 'Server Offline';
        badgeEl.className = 'badge badge-critical';
    }
    if (catEl) {
        catEl.textContent = 'Cannot connect to Python API server';
        catEl.style.color = '#EF4444';
    }
    if (sumEl) {
        sumEl.innerHTML = `
            <b>To start the Python Backend:</b><br>
            1. Open your terminal in <code>mental_health_predictor</code><br>
            2. Run: <code>python run.py</code> (or <code>python app.py</code>)<br>
            3. Open <b><a href="http://127.0.0.1:8000" target="_blank">http://127.0.0.1:8000</a></b> in your browser.
        `;
    }
}

// Update UI elements with prediction output
function updateDashboard(data) {
    const score = data.score;
    const category = data.category;
    const badgeClass = data.badge_class;
    const color = data.color;
    const summary = data.summary;

    // 1. Update Gauge
    const scoreEl = document.getElementById('result-score');
    const gaugeCircle = document.getElementById('gauge-circle');
    
    if (scoreEl) scoreEl.textContent = score;

    if (gaugeCircle) {
        // Circumference for r=85 is ~534.07
        const circumference = 534.07;
        const offset = circumference - (score / 100) * circumference;
        gaugeCircle.style.strokeDashoffset = offset;
        gaugeCircle.style.stroke = color;
    }

    // 2. Update Badge & Category
    const badgeEl = document.getElementById('result-badge');
    const catEl = document.getElementById('result-category');
    const sumEl = document.getElementById('result-summary');

    if (badgeEl) {
        badgeEl.textContent = category;
        badgeEl.className = `badge ${badgeClass}`;
    }
    if (catEl) {
        catEl.textContent = `${category} (${score}/100)`;
        catEl.style.color = color;
    }
    if (sumEl) sumEl.textContent = summary;

    // 3. Update Protective Factors
    const posList = document.getElementById('positive-factors-list');
    if (posList) {
        posList.innerHTML = '';
        if (data.positive_factors && data.positive_factors.length > 0) {
            data.positive_factors.forEach(item => {
                const li = document.createElement('li');
                li.textContent = item;
                posList.appendChild(li);
            });
        } else {
            posList.innerHTML = '<li>No strong positive markers identified in current profile.</li>';
        }
    }

    // 4. Update Risk Factors
    const riskList = document.getElementById('risk-factors-list');
    if (riskList) {
        riskList.innerHTML = '';
        if (data.risk_factors && data.risk_factors.length > 0) {
            data.risk_factors.forEach(item => {
                const li = document.createElement('li');
                li.textContent = item;
                riskList.appendChild(li);
            });
        } else {
            riskList.innerHTML = '<li>No acute psychological strain markers detected.</li>';
        }
    }

    // 5. Update Recommendations
    const recList = document.getElementById('recommendations-list');
    if (recList) {
        recList.innerHTML = '';
        if (data.recommendations && data.recommendations.length > 0) {
            data.recommendations.forEach(rec => {
                const item = document.createElement('div');
                item.className = 'rec-item';
                item.innerHTML = `
                    <i class="fa-solid ${rec.icon || 'fa-lightbulb'}"></i>
                    <div>
                        <h5>${rec.category}</h5>
                        <p>${rec.action}</p>
                    </div>
                `;
                recList.appendChild(item);
            });
        }
    }
}

// Preset Loader
async function loadPreset(presetKey) {
    try {
        const res = await fetch(`${API_BASE_URL}/api/sample-profiles`);
        if (res.ok) {
            const data = await res.json();
            const profile = data.profiles[presetKey];
            if (profile && profile.data) {
                applyProfileData(profile.data);
                await runPrediction();
            }
        }
    } catch (err) {
        console.error('Error loading preset:', err);
    }
}

function applyProfileData(p) {
    const fields = [
        'age', 'gender', 'sleep_hours', 'work_study_hours',
        'physical_activity_hr_wk', 'screen_time_hr_day',
        'social_interaction_rating', 'work_life_balance_rating',
        'stress_level', 'mindfulness_min_day', 'caffeine_intake_cups',
        'diet_quality_score', 'support_system_available'
    ];

    fields.forEach(field => {
        const el = document.getElementById(field);
        const valEl = document.getElementById(`${field}_val`);
        if (el && p[field] !== undefined) {
            el.value = p[field];
            if (valEl) valEl.textContent = p[field];
        }
    });
}

// Reset form
function resetForm() {
    const defaultData = {
        age: 28,
        gender: "Female",
        sleep_hours: 7.0,
        work_study_hours: 8.0,
        physical_activity_hr_wk: 3.0,
        screen_time_hr_day: 4.5,
        social_interaction_rating: 3,
        work_life_balance_rating: 6,
        stress_level: 5,
        mindfulness_min_day: 10,
        caffeine_intake_cups: 2,
        diet_quality_score: 3,
        support_system_available: "Yes"
    };
    applyProfileData(defaultData);
    runPrediction();
}

// Modal handling
function openModal(imgSrc, title) {
    const modal = document.getElementById('plot-modal');
    const modalImg = document.getElementById('modal-img');
    const modalTitle = document.getElementById('modal-title');

    if (modal && modalImg && modalTitle) {
        modalImg.src = (API_BASE_URL !== "" && imgSrc.startsWith('/static/'))
            ? `${API_BASE_URL}${imgSrc}`
            : imgSrc;
        modalTitle.textContent = title;
        modal.style.display = 'flex';
    }
}

function closeModal() {
    const modal = document.getElementById('plot-modal');
    if (modal) {
        modal.style.display = 'none';
    }
}

// Close on escape key
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeModal();
});
