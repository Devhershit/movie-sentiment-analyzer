/**
 * K6 Load Tests for Movie Sentiment Analysis API
 * 
 * Tests various endpoints under load to ensure performance requirements are met.
 */

import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate, Trend, Counter } from 'k6/metrics';

// Custom metrics
export let errorRate = new Rate('errors');
export let predictionLatency = new Trend('prediction_latency');
export let batchLatency = new Trend('batch_latency');
export let reviewCreationLatency = new Trend('review_creation_latency');
export let totalRequests = new Counter('total_requests');

// Test configuration
export let options = {
  stages: [
    { duration: '2m', target: 10 },   // Ramp up to 10 users
    { duration: '5m', target: 10 },   // Stay at 10 users
    { duration: '2m', target: 20 },   // Ramp up to 20 users
    { duration: '5m', target: 20 },   // Stay at 20 users
    { duration: '2m', target: 0 },    // Ramp down to 0 users
  ],
  thresholds: {
    'http_req_duration': ['p(95)<200'],  // 95% of requests under 200ms
    'http_req_failed': ['rate<0.1'],     // Error rate under 10%
    'prediction_latency': ['p(95)<200'], // 95% of predictions under 200ms
    'batch_latency': ['p(95)<500'],      // 95% of batch predictions under 500ms
    'review_creation_latency': ['p(95)<300'], // 95% of review creation under 300ms
  },
};

// Test data
const API_BASE = 'http://localhost:8000';
const testTexts = [
  "This movie was absolutely amazing! I loved every minute of it.",
  "Terrible acting and a boring plot. Complete waste of time.",
  "The cinematography was beautiful but the story was confusing.",
  "Outstanding performance by the lead actor. Highly recommended!",
  "Boring and predictable. Would not watch again.",
  "Great special effects but poor character development.",
  "One of the best movies I've ever seen!",
  "Disappointing ending ruined the whole experience.",
  "Perfect blend of action and drama.",
  "Waste of money and time. Avoid at all costs."
];

const batchTexts = [
  "This movie was absolutely amazing!",
  "Terrible acting and boring plot.",
  "The cinematography was beautiful.",
  "Outstanding performance by the lead actor.",
  "Boring and predictable.",
  "Great special effects but poor characters.",
  "One of the best movies ever!",
  "Disappointing ending.",
  "Perfect blend of action and drama.",
  "Waste of money and time."
];

// Global variables
let movieId = null;
let userId = null;

export function setup() {
  // Setup: Create test movie and user
  console.log('Setting up test data...');
  
  // Create movie
  const movieData = {
    title: `Load Test Movie ${Date.now()}`,
    release_date: '2024-01-01T00:00:00',
    tmdb_id: Math.floor(Math.random() * 1000000),
    movie_metadata: { test: true }
  };
  
  const movieResponse = http.post(`${API_BASE}/movies`, JSON.stringify(movieData), {
    headers: { 'Content-Type': 'application/json' }
  });
  
  if (movieResponse.status === 201) {
    movieId = JSON.parse(movieResponse.body).id;
    console.log(`Created test movie with ID: ${movieId}`);
  } else {
    console.error('Failed to create test movie:', movieResponse.body);
  }
  
  // Create user
  const userData = {
    username: `testuser${Date.now()}`,
    email: `test${Date.now()}@example.com`
  };
  
  const userResponse = http.post(`${API_BASE}/users`, JSON.stringify(userData), {
    headers: { 'Content-Type': 'application/json' }
  });
  
  if (userResponse.status === 201) {
    userId = JSON.parse(userResponse.body).id;
    console.log(`Created test user with ID: ${userId}`);
  } else {
    console.error('Failed to create test user:', userResponse.body);
  }
  
  return { movieId, userId };
}

export default function(data) {
  // Randomly choose a test scenario
  const scenario = Math.random();
  
  if (scenario < 0.3) {
    testSinglePrediction();
  } else if (scenario < 0.5) {
    testBatchPrediction();
  } else if (scenario < 0.7) {
    testReviewCreation(data);
  } else if (scenario < 0.85) {
    testMovieEndpoints(data);
  } else {
    testReviewEndpoints(data);
  }
  
  sleep(1); // Wait 1 second between requests
}

function testSinglePrediction() {
  const text = testTexts[Math.floor(Math.random() * testTexts.length)];
  const payload = JSON.stringify({ text });
  
  const startTime = Date.now();
  const response = http.post(`${API_BASE}/predict`, payload, {
    headers: { 'Content-Type': 'application/json' }
  });
  const endTime = Date.now();
  
  const success = check(response, {
    'single prediction status is 200': (r) => r.status === 200,
    'single prediction has label': (r) => JSON.parse(r.body).label !== undefined,
    'single prediction has confidence': (r) => JSON.parse(r.body).confidence !== undefined,
  });
  
  errorRate.add(!success);
  predictionLatency.add(endTime - startTime);
  totalRequests.add(1);
}

function testBatchPrediction() {
  const texts = batchTexts.slice(0, Math.floor(Math.random() * 5) + 3); // 3-7 texts
  const payload = JSON.stringify({ texts });
  
  const startTime = Date.now();
  const response = http.post(`${API_BASE}/batch_predict`, payload, {
    headers: { 'Content-Type': 'application/json' }
  });
  const endTime = Date.now();
  
  const success = check(response, {
    'batch prediction status is 200': (r) => r.status === 200,
    'batch prediction has predictions': (r) => JSON.parse(r.body).predictions !== undefined,
    'batch prediction count matches': (r) => JSON.parse(r.body).predictions.length === texts.length,
  });
  
  errorRate.add(!success);
  batchLatency.add(endTime - startTime);
  totalRequests.add(1);
}

function testReviewCreation(data) {
  if (!data.movieId) return;
  
  const reviewText = testTexts[Math.floor(Math.random() * testTexts.length)];
  const rating = Math.floor(Math.random() * 10) + 1;
  const payload = JSON.stringify({
    rating: rating,
    text: reviewText,
    anon_name: `TestUser${Math.floor(Math.random() * 1000)}`
  });
  
  const startTime = Date.now();
  const response = http.post(`${API_BASE}/movies/${data.movieId}/reviews`, payload, {
    headers: { 'Content-Type': 'application/json' }
  });
  const endTime = Date.now();
  
  const success = check(response, {
    'review creation status is 201': (r) => r.status === 201,
    'review creation has sentiment': (r) => JSON.parse(r.body).sentiment_label !== undefined,
    'review creation has correct movie_id': (r) => JSON.parse(r.body).movie_id === data.movieId,
  });
  
  errorRate.add(!success);
  reviewCreationLatency.add(endTime - startTime);
  totalRequests.add(1);
}

function testMovieEndpoints(data) {
  if (!data.movieId) return;
  
  const endpoints = [
    `/movies/${data.movieId}`,
    `/movies/${data.movieId}/summary`,
    `/movies/${data.movieId}/reviews/stats`,
    '/movies/popular/trending',
    '/movies/search/by-title?title=Test'
  ];
  
  const endpoint = endpoints[Math.floor(Math.random() * endpoints.length)];
  const response = http.get(`${API_BASE}${endpoint}`);
  
  const success = check(response, {
    'movie endpoint status is 200': (r) => r.status === 200,
    'movie endpoint has content': (r) => r.body.length > 0,
  });
  
  errorRate.add(!success);
  totalRequests.add(1);
}

function testReviewEndpoints(data) {
  if (!data.movieId) return;
  
  const endpoints = [
    `/movies/${data.movieId}/reviews`,
    `/movies/${data.movieId}/reviews?sentiment=pos`,
    `/movies/${data.movieId}/reviews?min_rating=7`,
    `/movies/${data.movieId}/reviews?sort=recent`,
    `/movies/${data.movieId}/reviews?limit=5&page=1`
  ];
  
  const endpoint = endpoints[Math.floor(Math.random() * endpoints.length)];
  const response = http.get(`${API_BASE}${endpoint}`);
  
  const success = check(response, {
    'review endpoint status is 200': (r) => r.status === 200,
    'review endpoint has reviews': (r) => JSON.parse(r.body).reviews !== undefined,
  });
  
  errorRate.add(!success);
  totalRequests.add(1);
}

export function teardown(data) {
  // Cleanup: Remove test data
  console.log('Cleaning up test data...');
  
  if (data.movieId) {
    const response = http.del(`${API_BASE}/movies/${data.movieId}`);
    console.log(`Deleted test movie: ${response.status}`);
  }
  
  if (data.userId) {
    const response = http.del(`${API_BASE}/users/${data.userId}`);
    console.log(`Deleted test user: ${response.status}`);
  }
}

// Stress test function
export function stressTest() {
  const options = {
    stages: [
      { duration: '1m', target: 50 },   // Ramp up to 50 users
      { duration: '3m', target: 50 },   // Stay at 50 users
      { duration: '1m', target: 100 },  // Ramp up to 100 users
      { duration: '3m', target: 100 },  // Stay at 100 users
      { duration: '1m', target: 0 },    // Ramp down
    ],
    thresholds: {
      'http_req_duration': ['p(95)<500'],  // Relaxed thresholds for stress test
      'http_req_failed': ['rate<0.2'],     // Allow up to 20% error rate
    },
  };
  
  return options;
}

// Spike test function
export function spikeTest() {
  const options = {
    stages: [
      { duration: '1m', target: 10 },   // Normal load
      { duration: '30s', target: 100 }, // Spike to 100 users
      { duration: '1m', target: 10 },   // Back to normal
      { duration: '30s', target: 200 }, // Another spike to 200 users
      { duration: '1m', target: 10 },   // Back to normal
    ],
    thresholds: {
      'http_req_duration': ['p(95)<1000'], // Very relaxed for spike test
      'http_req_failed': ['rate<0.3'],     // Allow up to 30% error rate
    },
  };
  
  return options;
}
