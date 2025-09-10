"""
Comprehensive API tests for Movie Sentiment Analysis

Tests all endpoints, error handling, and edge cases.
"""

import pytest
import asyncio
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.main import app
from backend.db.database import get_db, Base
from backend.db.models import Movie, User, Review, SentimentLabel, ModerationStatus

# Test database
SQLALCHEMY_DATABASE_URL = "sqlite:///./test.db"
engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()

app.dependency_overrides[get_db] = override_get_db

@pytest.fixture(scope="module")
def client():
    """Create test client."""
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture(scope="module")
def setup_database():
    """Setup test database."""
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

@pytest.fixture
def sample_movie(setup_database):
    """Create sample movie for testing."""
    db = TestingSessionLocal()
    movie = Movie(
        title="Test Movie",
        release_date=None,
        tmdb_id=12345,
        movie_metadata={"test": "data"}
    )
    db.add(movie)
    db.commit()
    db.refresh(movie)
    yield movie
    db.close()

@pytest.fixture
def sample_user(setup_database):
    """Create sample user for testing."""
    db = TestingSessionLocal()
    user = User(
        username="testuser",
        email="test@example.com"
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    yield user
    db.close()

class TestHealthEndpoints:
    """Test health and info endpoints."""
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data

class TestPredictionEndpoints:
    """Test prediction endpoints."""
    
    def test_predict_single_positive(self, client):
        """Test single positive prediction."""
        response = client.post("/predict", json={"text": "This movie was absolutely amazing!"})
        assert response.status_code == 200
        data = response.json()
        assert "label" in data
        assert "confidence" in data
        assert "model" in data
        assert data["label"] in ["pos", "neg"]
        assert 0 <= data["confidence"] <= 1
    
    def test_predict_single_negative(self, client):
        """Test single negative prediction."""
        response = client.post("/predict", json={"text": "Terrible movie with poor acting."})
        assert response.status_code == 200
        data = response.json()
        assert data["label"] in ["pos", "neg"]
    
    def test_predict_empty_text(self, client):
        """Test prediction with empty text."""
        response = client.post("/predict", json={"text": ""})
        assert response.status_code == 400
    
    def test_predict_invalid_json(self, client):
        """Test prediction with invalid JSON."""
        response = client.post("/predict", json={"invalid": "data"})
        assert response.status_code == 422
    
    def test_batch_predict(self, client):
        """Test batch prediction."""
        texts = [
            "This movie was amazing!",
            "Terrible acting and boring plot.",
            "The cinematography was beautiful."
        ]
        response = client.post("/batch_predict", json={"texts": texts})
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 3
    
    def test_batch_predict_empty_list(self, client):
        """Test batch prediction with empty list."""
        response = client.post("/batch_predict", json={"texts": []})
        assert response.status_code == 400
    
    def test_batch_predict_too_many(self, client):
        """Test batch prediction with too many texts."""
        texts = ["text"] * 101
        response = client.post("/batch_predict", json={"texts": texts})
        assert response.status_code == 400

class TestMovieEndpoints:
    """Test movie management endpoints."""
    
    def test_create_movie(self, client):
        """Test movie creation."""
        movie_data = {
            "title": "New Test Movie",
            "release_date": "2024-01-01T00:00:00",
            "tmdb_id": 54321,
            "movie_metadata": {"genre": "action"}
        }
        response = client.post("/movies", json=movie_data)
        assert response.status_code == 201
        data = response.json()
        assert data["title"] == movie_data["title"]
        assert data["tmdb_id"] == movie_data["tmdb_id"]
    
    def test_create_movie_duplicate_title(self, client, sample_movie):
        """Test creating movie with duplicate title."""
        movie_data = {
            "title": sample_movie.title,
            "tmdb_id": 99999
        }
        response = client.post("/movies", json=movie_data)
        assert response.status_code == 409
    
    def test_get_movie(self, client, sample_movie):
        """Test getting movie by ID."""
        response = client.get(f"/movies/{sample_movie.id}")
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == sample_movie.id
        assert data["title"] == sample_movie.title
    
    def test_get_movie_not_found(self, client):
        """Test getting non-existent movie."""
        response = client.get("/movies/99999")
        assert response.status_code == 404
    
    def test_list_movies(self, client, sample_movie):
        """Test listing movies."""
        response = client.get("/movies")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1
    
    def test_search_movies(self, client, sample_movie):
        """Test searching movies."""
        response = client.get(f"/movies/search/by-title?title={sample_movie.title}")
        assert response.status_code == 200
        data = response.json()
        assert "movies" in data
        assert len(data["movies"]) >= 1
    
    def test_trending_movies(self, client):
        """Test trending movies endpoint."""
        response = client.get("/movies/popular/trending")
        assert response.status_code == 200
        data = response.json()
        assert "trending_movies" in data

class TestReviewEndpoints:
    """Test review management endpoints."""
    
    def test_create_review(self, client, sample_movie, sample_user):
        """Test creating a review."""
        review_data = {
            "rating": 8,
            "text": "This movie was really good!",
            "user_id": sample_user.id
        }
        response = client.post(f"/movies/{sample_movie.id}/reviews", json=review_data)
        assert response.status_code == 201
        data = response.json()
        assert data["movie_id"] == sample_movie.id
        assert data["rating"] == review_data["rating"]
        assert data["text"] == review_data["text"]
        assert "sentiment_label" in data
    
    def test_create_anonymous_review(self, client, sample_movie):
        """Test creating anonymous review."""
        review_data = {
            "rating": 5,
            "text": "Average movie.",
            "anon_name": "Anonymous"
        }
        response = client.post(f"/movies/{sample_movie.id}/reviews", json=review_data)
        assert response.status_code == 201
        data = response.json()
        assert data["anon_name"] == "Anonymous"
    
    def test_create_review_invalid_rating(self, client, sample_movie):
        """Test creating review with invalid rating."""
        review_data = {
            "rating": 15,  # Invalid rating
            "text": "Test review"
        }
        response = client.post(f"/movies/{sample_movie.id}/reviews", json=review_data)
        assert response.status_code == 422
    
    def test_create_review_no_text_or_rating(self, client, sample_movie):
        """Test creating review without text or rating."""
        review_data = {}
        response = client.post(f"/movies/{sample_movie.id}/reviews", json=review_data)
        assert response.status_code == 422
    
    def test_get_movie_reviews(self, client, sample_movie):
        """Test getting movie reviews."""
        response = client.get(f"/movies/{sample_movie.id}/reviews")
        assert response.status_code == 200
        data = response.json()
        assert "reviews" in data
        assert "total" in data
        assert "page" in data
    
    def test_get_movie_reviews_with_filters(self, client, sample_movie):
        """Test getting movie reviews with filters."""
        response = client.get(
            f"/movies/{sample_movie.id}/reviews",
            params={"sentiment": "pos", "min_rating": 7, "limit": 10}
        )
        assert response.status_code == 200
        data = response.json()
        assert "reviews" in data
    
    def test_get_movie_summary(self, client, sample_movie):
        """Test getting movie summary."""
        response = client.get(f"/movies/{sample_movie.id}/summary")
        assert response.status_code == 200
        data = response.json()
        assert "movie" in data
        assert "aggregate" in data
        assert "sample_reviews" in data
    
    def test_get_review_stats(self, client, sample_movie):
        """Test getting review statistics."""
        response = client.get(f"/movies/{sample_movie.id}/reviews/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_reviews" in data
        assert "sentiment_distribution" in data
    
    def test_batch_predict_reviews(self, client):
        """Test batch prediction endpoint."""
        texts = [
            "This movie was absolutely amazing!",
            "Terrible acting and boring plot.",
            "The cinematography was beautiful but confusing story."
        ]
        response = client.post("/movies/batch-predict", json=texts)
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 3

class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_invalid_endpoint(self, client):
        """Test invalid endpoint."""
        response = client.get("/invalid-endpoint")
        assert response.status_code == 404
    
    def test_method_not_allowed(self, client):
        """Test method not allowed."""
        response = client.delete("/predict")
        assert response.status_code == 405
    
    def test_malformed_json(self, client):
        """Test malformed JSON."""
        response = client.post(
            "/predict",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
    
    def test_large_request(self, client):
        """Test large request handling."""
        large_text = "This is a test. " * 10000  # Very large text
        response = client.post("/predict", json={"text": large_text})
        # Should either succeed or fail gracefully
        assert response.status_code in [200, 400, 413]

class TestPerformance:
    """Test performance and load handling."""
    
    def test_concurrent_requests(self, client, sample_movie):
        """Test concurrent request handling."""
        import threading
        import time
        
        results = []
        errors = []
        
        def make_request():
            try:
                response = client.post(
                    f"/movies/{sample_movie.id}/reviews",
                    json={
                        "rating": 7,
                        "text": "Concurrent test review",
                        "anon_name": "TestUser"
                    }
                )
                results.append(response.status_code)
            except Exception as e:
                errors.append(str(e))
        
        # Create multiple threads
        threads = []
        for _ in range(10):
            thread = threading.Thread(target=make_request)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join()
        
        # Check results
        assert len(errors) == 0, f"Errors: {errors}"
        assert len(results) == 10
        assert all(status == 201 for status in results)
    
    def test_batch_performance(self, client):
        """Test batch prediction performance."""
        import time
        
        texts = [f"Test review {i}" for i in range(50)]
        
        start_time = time.time()
        response = client.post("/batch_predict", json={"texts": texts})
        end_time = time.time()
        
        assert response.status_code == 200
        assert (end_time - start_time) < 10  # Should complete within 10 seconds

class TestDataValidation:
    """Test data validation and edge cases."""
    
    def test_sql_injection_attempt(self, client, sample_movie):
        """Test SQL injection protection."""
        malicious_text = "'; DROP TABLE reviews; --"
        review_data = {
            "rating": 5,
            "text": malicious_text,
            "anon_name": "Hacker"
        }
        response = client.post(f"/movies/{sample_movie.id}/reviews", json=review_data)
        # Should succeed (data is sanitized by SQLAlchemy)
        assert response.status_code == 201
    
    def test_xss_attempt(self, client, sample_movie):
        """Test XSS protection."""
        xss_text = "<script>alert('xss')</script>"
        review_data = {
            "rating": 5,
            "text": xss_text,
            "anon_name": "XSS"
        }
        response = client.post(f"/movies/{sample_movie.id}/reviews", json=review_data)
        assert response.status_code == 201
        # The response should not contain the script tag
        data = response.json()
        assert "<script>" not in data["text"]
    
    def test_unicode_handling(self, client):
        """Test Unicode text handling."""
        unicode_text = "This movie was amazing! 🎬✨ Great acting! 👏"
        response = client.post("/predict", json={"text": unicode_text})
        assert response.status_code == 200
        data = response.json()
        assert "label" in data

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
