/**
 * Movie Sentiment Analyzer - Frontend JavaScript
 * Handles UI interactions and API communication
 */

// Configuration
const API_BASE_URL = 'http://127.0.0.1:8000';
const MIN_TEXT_LENGTH = 3;

// DOM Elements
const elements = {
    // Mode toggles
    batchModeCheckbox: document.getElementById('batchMode'),
    singleMode: document.getElementById('singleMode'),
    batchMode: document.getElementById('batchMode'),
    
    // Single mode elements
    reviewText: document.getElementById('reviewText'),
    analyzeBtn: document.getElementById('analyzeBtn'),
    clearBtn: document.getElementById('clearBtn'),
    sampleBtn: document.getElementById('sampleBtn'),
    
    // Batch mode elements
    batchText: document.getElementById('batchText'),
    batchAnalyzeBtn: document.getElementById('batchAnalyzeBtn'),
    batchClearBtn: document.getElementById('batchClearBtn'),
    batchSampleBtn: document.getElementById('batchSampleBtn'),
    
    // Results elements
    loadingState: document.getElementById('loadingState'),
    results: document.getElementById('results'),
    batchResults: document.getElementById('batchResults'),
    batchTableBody: document.getElementById('batchTableBody'),
    errorState: document.getElementById('errorState'),
    errorMessage: document.getElementById('errorMessage'),
    
    // Modal elements
    metricsModal: document.getElementById('metricsModal'),
    metricsContent: document.getElementById('metricsContent'),
    closeMetrics: document.getElementById('closeMetrics'),
    metricsBtn: document.getElementById('metricsBtn')
};

// Sample reviews
const sampleReviews = {
    positive: "This movie was absolutely amazing! The acting was superb and the storyline kept me engaged throughout. The cinematography was beautiful and the soundtrack perfectly complemented the emotional scenes. I would definitely recommend this to anyone who loves great cinema.",
    
    negative: "Terrible movie with poor acting and a confusing plot. The characters were one-dimensional and the dialogue was cringe-worthy. Complete waste of time and money. The special effects looked cheap and the ending was completely unsatisfying. Would not recommend to anyone.",
    
    mixed: "The cinematography was beautiful and the soundtrack was great, but the story was a bit slow and the ending was disappointing. The acting was decent but some scenes felt forced. It had potential but didn't quite deliver on its promises."
};

const batchSampleReviews = [
    "Absolutely loved this movie! Great acting and storyline.",
    "Terrible plot and wooden performances.",
    "The cinematography was stunning but the story was confusing.",
    "Amazing film with excellent character development.",
    "Boring and predictable, waste of time.",
    "Outstanding direction and compelling narrative.",
    "Poor script and unconvincing acting.",
    "Beautiful visuals but weak character development."
];

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    console.log('DOM loaded, initializing...');
    
    // Check if elements are found
    console.log('Analyze button found:', !!elements.analyzeBtn);
    console.log('Clear button found:', !!elements.clearBtn);
    console.log('Sample button found:', !!elements.sampleBtn);
    console.log('Review text found:', !!elements.reviewText);
    
    initializeEventListeners();
    checkAPIHealth();
    
    // Initialize GSAP animations
    if (window.animationController) {
        window.animationController.init();
    }
});

/**
 * Initialize all event listeners
 */
function initializeEventListeners() {
    console.log('Initializing event listeners...');
    
    // Mode toggle
    elements.batchModeCheckbox.addEventListener('change', toggleMode);
    
    // Single mode buttons
    elements.analyzeBtn.addEventListener('click', (e) => {
        console.log('Analyze button clicked');
        if (window.animationController) {
            window.animationController.animateButtonClick(e.target);
        }
        analyzeSingle();
    });
    elements.clearBtn.addEventListener('click', (e) => {
        console.log('Clear button clicked');
        if (window.animationController) {
            window.animationController.animateButtonClick(e.target);
        }
        clearSingle();
    });
    elements.sampleBtn.addEventListener('click', (e) => {
        console.log('Sample button clicked');
        if (window.animationController) {
            window.animationController.animateButtonClick(e.target);
        }
        loadSampleReview('single');
    });
    
    // Batch mode buttons
    elements.batchAnalyzeBtn.addEventListener('click', (e) => {
        if (window.animationController) {
            window.animationController.animateButtonClick(e.target);
        }
        analyzeBatch();
    });
    elements.batchClearBtn.addEventListener('click', (e) => {
        if (window.animationController) {
            window.animationController.animateButtonClick(e.target);
        }
        clearBatch();
    });
    elements.batchSampleBtn.addEventListener('click', (e) => {
        if (window.animationController) {
            window.animationController.animateButtonClick(e.target);
        }
        loadSampleReview('batch');
    });
    
    // Modal controls
    elements.closeMetrics.addEventListener('click', closeMetricsModal);
    elements.metricsBtn.addEventListener('click', showMetricsModal);
    
    // Close modal when clicking outside
    elements.metricsModal.addEventListener('click', function(e) {
        if (e.target === elements.metricsModal) {
            closeMetricsModal();
        }
    });
    
    // Sample card clicks
    document.querySelectorAll('.sample-card').forEach(card => {
        card.addEventListener('click', function() {
            const type = this.classList.contains('positive') ? 'positive' : 
                        this.classList.contains('negative') ? 'negative' : 'mixed';
            loadSampleReview('single', type);
        });
    });
}

/**
 * Toggle between single and batch mode
 */
function toggleMode() {
    const isBatchMode = elements.batchModeCheckbox.checked;
    elements.singleMode.style.display = isBatchMode ? 'none' : 'block';
    elements.batchMode.style.display = isBatchMode ? 'block' : 'none';
    
    // Clear results when switching modes
    hideAllResults();
}

/**
 * Analyze single review
 */
async function analyzeSingle() {
    console.log('analyzeSingle function called');
    const text = elements.reviewText.value.trim();
    console.log('Text to analyze:', text);
    
    if (!validateText(text)) {
        console.log('Text validation failed');
        return;
    }
    
    console.log('Starting analysis...');
    showLoading();
    hideError();
    
    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text })
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || `HTTP ${response.status}`);
        }
        
        const result = await response.json();
        displaySingleResult(result);
        
    } catch (error) {
        console.error('Analysis error:', error);
        if (error.message.includes('Failed to fetch')) {
            showError('Cannot connect to API server. Please ensure the backend is running on http://localhost:8000');
        } else {
            showError(`Analysis failed: ${error.message}`);
        }
    } finally {
        hideLoading();
    }
}

/**
 * Analyze batch reviews
 */
async function analyzeBatch() {
    const texts = elements.batchText.value.trim().split('\n').filter(text => text.trim());
    
    if (texts.length === 0) {
        showError('Please enter at least one review');
        return;
    }
    
    if (texts.some(text => !validateText(text, false))) {
        return;
    }
    
    showLoading();
    hideError();
    
    try {
        const response = await fetch(`${API_BASE_URL}/batch_predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ texts: texts })
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || `HTTP ${response.status}`);
        }
        
        const results = await response.json();
        displayBatchResults(results.predictions);
        
    } catch (error) {
        console.error('Batch analysis error:', error);
        if (error.message.includes('Failed to fetch')) {
            showError('Cannot connect to API server. Please ensure the backend is running on http://localhost:8000');
        } else {
            showError(`Batch analysis failed: ${error.message}`);
        }
    } finally {
        hideLoading();
    }
}

/**
 * Display single result
 */
function displaySingleResult(result) {
    console.log('Displaying result:', result);
    hideAllResults();
    
    const isPositive = result.label === 'pos';
    const confidencePercent = Math.round(result.confidence * 100);
    console.log('Is positive:', isPositive, 'Confidence:', confidencePercent);
    
    elements.results.innerHTML = `
        <div class="result-${isPositive ? 'positive' : 'negative'}">
            <div class="result-label">
                <span class="label-${isPositive ? 'positive' : 'negative'}">
                    ${isPositive ? '😊 POSITIVE' : '😞 NEGATIVE'}
                </span>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill confidence-fill-${isPositive ? 'positive' : 'negative'}" 
                     style="width: ${confidencePercent}%"></div>
            </div>
            <div class="confidence-text">
                Confidence: ${confidencePercent}%
            </div>
            <div class="model-info">
                Model: ${result.model.toUpperCase()} | 
                Features: ${result.tokens_example.slice(0, 3).join(', ')}
            </div>
        </div>
    `;
    
    elements.results.style.display = 'block';
    console.log('Results element display set to block');
    
    // Animate result appearance
    if (window.animationController) {
        window.animationController.animateResult(elements.results, isPositive);
    }
}

/**
 * Display batch results
 */
function displayBatchResults(results) {
    hideAllResults();
    
    elements.batchTableBody.innerHTML = '';
    
    results.forEach((result, index) => {
        const row = document.createElement('tr');
        const isPositive = result.label === 'pos';
        const confidencePercent = Math.round(result.confidence * 100);
        
        row.innerHTML = `
            <td>${index + 1}</td>
            <td>${truncateText(result.text || 'N/A', 50)}</td>
            <td>
                <span class="sentiment-badge sentiment-${isPositive ? 'positive' : 'negative'}">
                    ${isPositive ? 'POSITIVE' : 'NEGATIVE'}
                </span>
            </td>
            <td>${confidencePercent}%</td>
            <td>${result.model.toUpperCase()}</td>
        `;
        
        elements.batchTableBody.appendChild(row);
    });
    
    elements.batchResults.style.display = 'block';
    
    // Animate batch results
    if (window.animationController) {
        window.animationController.animateBatchResults(elements.batchTableBody);
    }
}

/**
 * Load sample review
 */
function loadSampleReview(mode, type = 'positive') {
    console.log('Loading sample review:', mode, type);
    console.log('Sample reviews available:', Object.keys(sampleReviews));
    if (mode === 'single') {
        const sampleText = sampleReviews[type];
        console.log('Selected sample text:', sampleText);
        elements.reviewText.value = sampleText;
        console.log('Sample text loaded into textarea');
    } else {
        elements.batchText.value = batchSampleReviews.join('\n');
        console.log('Batch sample text loaded');
    }
}

/**
 * Clear single mode
 */
function clearSingle() {
    console.log('Clearing single mode');
    elements.reviewText.value = '';
    hideAllResults();
    console.log('Single mode cleared');
}

/**
 * Clear batch mode
 */
function clearBatch() {
    elements.batchText.value = '';
    hideAllResults();
}

/**
 * Show metrics modal
 */
async function showMetricsModal() {
    try {
        const response = await fetch(`${API_BASE_URL}/metrics`);
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        
        const metrics = await response.json();
        displayMetrics(metrics);
        elements.metricsModal.style.display = 'flex';
        
    } catch (error) {
        console.error('Metrics error:', error);
        showError(`Failed to load metrics: ${error.message}`);
    }
}

/**
 * Display metrics in modal
 */
function displayMetrics(metrics) {
    const confusionMatrix = metrics.confusion_matrix;
    
    elements.metricsContent.innerHTML = `
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-value">${(metrics.accuracy * 100).toFixed(1)}%</div>
                <div class="metric-label">Accuracy</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">${(metrics.precision * 100).toFixed(1)}%</div>
                <div class="metric-label">Precision</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">${(metrics.recall * 100).toFixed(1)}%</div>
                <div class="metric-label">Recall</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">${(metrics.f1_score * 100).toFixed(1)}%</div>
                <div class="metric-label">F1 Score</div>
            </div>
        </div>
        
        <h4>Confusion Matrix</h4>
        <div style="overflow-x: auto;">
            <table style="margin: 0 auto;">
                <thead>
                    <tr>
                        <th></th>
                        <th>Predicted Negative</th>
                        <th>Predicted Positive</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Actual Negative</strong></td>
                        <td>${confusionMatrix[0][0]}</td>
                        <td>${confusionMatrix[0][1]}</td>
                    </tr>
                    <tr>
                        <td><strong>Actual Positive</strong></td>
                        <td>${confusionMatrix[1][0]}</td>
                        <td>${confusionMatrix[1][1]}</td>
                    </tr>
                </tbody>
            </table>
        </div>
        
        <p style="margin-top: 15px; color: #666; font-size: 0.9rem;">
            Training samples: ${metrics.training_samples} | 
            Validation samples: ${metrics.validation_samples}
        </p>
    `;
}

/**
 * Close metrics modal
 */
function closeMetricsModal() {
    elements.metricsModal.style.display = 'none';
}

/**
 * Check API health
 */
async function checkAPIHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) {
            throw new Error('API not available');
        }
        console.log('API is healthy');
    } catch (error) {
        console.warn('API health check failed:', error);
        showError('API server is not running. Please start the backend server.');
    }
}

/**
 * Validate input text
 */
function validateText(text, showAlert = true) {
    if (!text || text.trim().length < MIN_TEXT_LENGTH) {
        if (showAlert) {
            showError(`Please enter at least ${MIN_TEXT_LENGTH} characters`);
        }
        return false;
    }
    return true;
}

/**
 * Show loading state
 */
function showLoading() {
    elements.loadingState.style.display = 'block';
    elements.analyzeBtn.disabled = true;
    elements.batchAnalyzeBtn.disabled = true;
    
    // Animate loading state
    if (window.animationController) {
        window.animationController.animateLoading(elements.loadingState);
    }
}

/**
 * Hide loading state
 */
function hideLoading() {
    elements.loadingState.style.display = 'none';
    elements.analyzeBtn.disabled = false;
    elements.batchAnalyzeBtn.disabled = false;
}

/**
 * Show error message
 */
function showError(message) {
    elements.errorMessage.textContent = message;
    elements.errorState.style.display = 'block';
    hideLoading();
    
    // Animate error state
    if (window.animationController) {
        window.animationController.animateError(elements.errorState);
    }
}

/**
 * Hide error message
 */
function hideError() {
    elements.errorState.style.display = 'none';
}

/**
 * Hide all result displays
 */
function hideAllResults() {
    console.log('Hiding all results');
    elements.results.style.display = 'none';
    elements.batchResults.style.display = 'none';
    hideError();
}

/**
 * Truncate text for display
 */
function truncateText(text, maxLength) {
    if (text.length <= maxLength) return text;
    return text.substring(0, maxLength) + '...';
}
