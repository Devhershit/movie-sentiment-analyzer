/**
 * Movie Review System - Movie Page JavaScript
 * Handles movie search, review submission, and data visualization
 */

// Configuration
const API_BASE_URL = 'http://localhost:8000';
const MIN_TEXT_LENGTH = 3;

// Global variables
let currentMovieId = null;
let currentPage = 1;
let sentimentChart = null;
let ratingChart = null;

// DOM Elements
const elements = {
    // Search elements
    movieSearch: document.getElementById('movieSearch'),
    searchBtn: document.getElementById('searchBtn'),
    searchResults: document.getElementById('searchResults'),
    
    // Movie details elements
    movieDetails: document.getElementById('movieDetails'),
    movieTitle: document.getElementById('movieTitle'),
    movieReleaseDate: document.getElementById('movieReleaseDate'),
    avgRating: document.getElementById('avgRating'),
    totalReviews: document.getElementById('totalReviews'),
    
    // Sentiment elements
    positiveMeter: document.getElementById('positiveMeter'),
    positivePercent: document.getElementById('positivePercent'),
    neutralMeter: document.getElementById('neutralMeter'),
    neutralPercent: document.getElementById('neutralPercent'),
    negativeMeter: document.getElementById('negativeMeter'),
    negativePercent: document.getElementById('negativePercent'),
    
    // Chart elements
    sentimentChart: document.getElementById('sentimentChart'),
    ratingChart: document.getElementById('ratingChart'),
    
    // Keywords elements
    keywordsCloud: document.getElementById('keywordsCloud'),
    
    // Review form elements
    reviewForm: document.getElementById('reviewForm'),
    reviewRating: document.getElementById('reviewRating'),
    ratingValue: document.getElementById('ratingValue'),
    reviewText: document.getElementById('reviewText'),
    reviewerName: document.getElementById('reviewerName'),
    
    // Reviews elements
    reviewsList: document.getElementById('reviewsList'),
    loadMoreReviews: document.getElementById('loadMoreReviews'),
    
    // State elements
    loadingState: document.getElementById('loadingState'),
    errorState: document.getElementById('errorState'),
    errorMessage: document.getElementById('errorMessage')
};

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    checkAPIHealth();
});

/**
 * Initialize all event listeners
 */
function initializeEventListeners() {
    // Search functionality
    elements.searchBtn.addEventListener('click', searchMovies);
    elements.movieSearch.addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            searchMovies();
        }
    });
    
    // Review form
    elements.reviewForm.addEventListener('submit', submitReview);
    elements.reviewRating.addEventListener('input', function() {
        elements.ratingValue.textContent = this.value;
    });
    
    // Load more reviews
    elements.loadMoreReviews.addEventListener('click', loadMoreReviews);
}

/**
 * Search for movies
 */
async function searchMovies() {
    const query = elements.movieSearch.value.trim();
    if (!query) {
        showError('Please enter a movie title to search');
        return;
    }
    
    showLoading();
    hideError();
    
    try {
        const response = await fetch(`${API_BASE_URL}/movies/search/by-title?title=${encodeURIComponent(query)}&limit=10`);
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        
        const data = await response.json();
        displaySearchResults(data.movies);
        
    } catch (error) {
        console.error('Search error:', error);
        showError(`Search failed: ${error.message}`);
    } finally {
        hideLoading();
    }
}

/**
 * Display search results
 */
function displaySearchResults(movies) {
    if (movies.length === 0) {
        elements.searchResults.innerHTML = '<p>No movies found. Try a different search term.</p>';
    } else {
        elements.searchResults.innerHTML = movies.map(movie => `
            <div class="search-result-item" onclick="selectMovie(${movie.id}, '${movie.title}')">
                <h4>${movie.title}</h4>
                <p>${movie.release_date ? new Date(movie.release_date).getFullYear() : 'Unknown year'}</p>
            </div>
        `).join('');
    }
    
    elements.searchResults.style.display = 'block';
}

/**
 * Select a movie and load its details
 */
async function selectMovie(movieId, title) {
    currentMovieId = movieId;
    elements.movieTitle.textContent = title;
    
    // Hide search results
    elements.searchResults.style.display = 'none';
    
    // Load movie details
    await loadMovieDetails(movieId);
}

/**
 * Load movie details and summary
 */
async function loadMovieDetails(movieId) {
    showLoading();
    hideError();
    
    try {
        // Load movie summary
        const summaryResponse = await fetch(`${API_BASE_URL}/movies/${movieId}/summary?include=all&limit=5`);
        
        if (!summaryResponse.ok) {
            throw new Error(`HTTP ${summaryResponse.status}`);
        }
        
        const summary = await summaryResponse.json();
        displayMovieSummary(summary);
        
        // Load reviews
        await loadReviews(movieId, 1);
        
        // Show movie details
        elements.movieDetails.style.display = 'block';
        
    } catch (error) {
        console.error('Load movie error:', error);
        showError(`Failed to load movie details: ${error.message}`);
    } finally {
        hideLoading();
    }
}

/**
 * Display movie summary data
 */
function displayMovieSummary(summary) {
    const movie = summary.movie;
    const aggregate = summary.aggregate;
    
    // Basic movie info
    elements.movieTitle.textContent = movie.title;
    elements.movieReleaseDate.textContent = movie.release_date ? 
        new Date(movie.release_date).toLocaleDateString() : 'Unknown release date';
    
    // Statistics
    elements.avgRating.textContent = aggregate.avg_rating ? 
        aggregate.avg_rating.toFixed(1) : 'N/A';
    elements.totalReviews.textContent = aggregate.count_ratings || 0;
    
    // Sentiment meters
    const sentiment = aggregate.sentiment;
    updateSentimentMeter('positive', sentiment.positive || 0);
    updateSentimentMeter('neutral', sentiment.neutral || 0);
    updateSentimentMeter('negative', sentiment.negative || 0);
    
    // Keywords
    displayKeywords(aggregate.top_keywords || []);
    
    // Create charts
    createSentimentChart(sentiment);
    createRatingChart(aggregate);
}

/**
 * Update sentiment meter
 */
function updateSentimentMeter(type, percentage) {
    const meter = elements[`${type}Meter`];
    const percent = elements[`${type}Percent`];
    
    const width = Math.round(percentage * 100);
    meter.style.width = `${width}%`;
    percent.textContent = `${width}%`;
}

/**
 * Display keywords
 */
function displayKeywords(keywords) {
    if (keywords.length === 0) {
        elements.keywordsCloud.innerHTML = '<p>No keywords available yet.</p>';
        return;
    }
    
    // Sort by count and take top 10
    const sortedKeywords = keywords
        .sort((a, b) => b.count - a.count)
        .slice(0, 10);
    
    const maxCount = Math.max(...sortedKeywords.map(k => k.count));
    
    elements.keywordsCloud.innerHTML = sortedKeywords.map(keyword => {
        const size = Math.max(12, (keyword.count / maxCount) * 24);
        return `<span class="keyword-tag" style="font-size: ${size}px">${keyword.word}</span>`;
    }).join('');
}

/**
 * Create sentiment distribution chart
 */
function createSentimentChart(sentiment) {
    const ctx = elements.sentimentChart.getContext('2d');
    
    if (sentimentChart) {
        sentimentChart.destroy();
    }
    
    sentimentChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Positive', 'Neutral', 'Negative'],
            datasets: [{
                data: [
                    Math.round((sentiment.positive || 0) * 100),
                    Math.round((sentiment.neutral || 0) * 100),
                    Math.round((sentiment.negative || 0) * 100)
                ],
                backgroundColor: ['#28a745', '#6c757d', '#dc3545'],
                borderWidth: 2,
                borderColor: '#fff'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom'
                }
            }
        }
    });
}

/**
 * Create rating vs sentiment chart
 */
function createRatingChart(aggregate) {
    const ctx = elements.ratingChart.getContext('2d');
    
    if (ratingChart) {
        ratingChart.destroy();
    }
    
    // Simple bar chart showing average rating
    ratingChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Average Rating'],
            datasets: [{
                label: 'Rating (1-10)',
                data: [aggregate.avg_rating || 0],
                backgroundColor: '#667eea',
                borderColor: '#5a6fd8',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 10
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}

/**
 * Load reviews for the current movie
 */
async function loadReviews(movieId, page = 1) {
    try {
        const response = await fetch(`${API_BASE_URL}/movies/${movieId}/reviews?limit=5&page=${page}&sort=recent`);
        
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        
        const data = await response.json();
        displayReviews(data.reviews, page === 1);
        
        // Show/hide load more button
        elements.loadMoreReviews.style.display = 
            data.total_pages > page ? 'block' : 'none';
        
        currentPage = page;
        
    } catch (error) {
        console.error('Load reviews error:', error);
        showError(`Failed to load reviews: ${error.message}`);
    }
}

/**
 * Display reviews
 */
function displayReviews(reviews, replace = false) {
    if (replace) {
        elements.reviewsList.innerHTML = '';
    }
    
    if (reviews.length === 0) {
        elements.reviewsList.innerHTML = '<p>No reviews yet. Be the first to review this movie!</p>';
        return;
    }
    
    const reviewsHTML = reviews.map(review => `
        <div class="review-item">
            <div class="review-header">
                <div class="review-rating">${'★'.repeat(review.rating)}${'☆'.repeat(10 - review.rating)}</div>
                <div class="review-sentiment sentiment-${review.sentiment_label || 'neutral'}">
                    ${review.sentiment_label ? review.sentiment_label.toUpperCase() : 'NEUTRAL'}
                </div>
            </div>
            <div class="review-text">${review.text || 'No text provided'}</div>
            <div class="review-meta">
                <span class="reviewer">${review.anon_name || 'Anonymous'}</span>
                <span class="review-date">${new Date(review.created_at).toLocaleDateString()}</span>
            </div>
        </div>
    `).join('');
    
    if (replace) {
        elements.reviewsList.innerHTML = reviewsHTML;
    } else {
        elements.reviewsList.innerHTML += reviewsHTML;
    }
}

/**
 * Load more reviews
 */
async function loadMoreReviews() {
    if (currentMovieId) {
        await loadReviews(currentMovieId, currentPage + 1);
    }
}

/**
 * Submit a review
 */
async function submitReview(e) {
    e.preventDefault();
    
    if (!currentMovieId) {
        showError('Please select a movie first');
        return;
    }
    
    const rating = parseInt(elements.reviewRating.value);
    const text = elements.reviewText.value.trim();
    const anonName = elements.reviewerName.value.trim() || null;
    
    if (!text || text.length < MIN_TEXT_LENGTH) {
        showError(`Please enter at least ${MIN_TEXT_LENGTH} characters for your review`);
        return;
    }
    
    showLoading();
    hideError();
    
    try {
        const response = await fetch(`${API_BASE_URL}/movies/${currentMovieId}/reviews`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                rating: rating,
                text: text,
                anon_name: anonName
            })
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || `HTTP ${response.status}`);
        }
        
        const review = await response.json();
        
        // Show success message
        showSuccess('Review submitted successfully!');
        
        // Clear form
        elements.reviewForm.reset();
        elements.ratingValue.textContent = '5';
        
        // Reload movie details to show updated stats
        await loadMovieDetails(currentMovieId);
        
    } catch (error) {
        console.error('Submit review error:', error);
        showError(`Failed to submit review: ${error.message}`);
    } finally {
        hideLoading();
    }
}

/**
 * Show success message
 */
function showSuccess(message) {
    // Create temporary success message
    const successDiv = document.createElement('div');
    successDiv.className = 'success-message';
    successDiv.textContent = message;
    successDiv.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: #28a745;
        color: white;
        padding: 15px 20px;
        border-radius: 5px;
        z-index: 1000;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    `;
    
    document.body.appendChild(successDiv);
    
    // Remove after 3 seconds
    setTimeout(() => {
        if (successDiv.parentNode) {
            successDiv.parentNode.removeChild(successDiv);
        }
    }, 3000);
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
 * Show loading state
 */
function showLoading() {
    elements.loadingState.style.display = 'block';
    elements.searchBtn.disabled = true;
}

/**
 * Hide loading state
 */
function hideLoading() {
    elements.loadingState.style.display = 'none';
    elements.searchBtn.disabled = false;
}

/**
 * Show error message
 */
function showError(message) {
    elements.errorMessage.textContent = message;
    elements.errorState.style.display = 'block';
    hideLoading();
}

/**
 * Hide error message
 */
function hideError() {
    elements.errorState.style.display = 'none';
}
