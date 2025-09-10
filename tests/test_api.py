"""
Tests for the Movie Sentiment Analysis API.

Tests all API endpoints, request/response validation, and error handling.
"""

import pytest
import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Add backend to path for imports
backend_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_path))

from main import app

# Create test client
client = TestClient(app)


class TestHealthEndpoint:
    """Test health check endpoint."""
    
    def test_health_check(self):
        """Test that health endpoint returns OK status."""
        response = client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"


class TestRootEndpoint:
    """Test root endpoint."""
    
    def test_root_endpoint(self):
        """Test that root endpoint returns API information."""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data
        assert "endpoints" in data


class TestModelInfoEndpoint:
    """Test model information endpoint."""
    
    def test_model_info(self):
        """Test model info endpoint."""
        response = client.get("/model/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "model_type" in data
        assert "artifacts_loaded" in data
        assert "vader_threshold" in data
        assert isinstance(data["artifacts_loaded"], bool)
        assert isinstance(data["vader_threshold"], int)


class TestMetricsEndpoint:
    """Test metrics endpoint."""
    
    def test_metrics_endpoint(self):
        """Test metrics endpoint."""
        response = client.get("/metrics")
        
        # Should either return metrics or 404 if not trained
        assert response.status_code in [200, 404]
        
        if response.status_code == 200:
            data = response.json()
            assert "accuracy" in data
            assert "precision" in data
            assert "recall" in data
            assert "f1_score" in data
            assert "confusion_matrix" in data
            assert "validation_samples" in data
            assert "training_samples" in data
            
            # Check types
            assert isinstance(data["accuracy"], float)
            assert isinstance(data["precision"], float)
            assert isinstance(data["recall"], float)
            assert isinstance(data["f1_score"], float)
            assert isinstance(data["confusion_matrix"], list)
            assert isinstance(data["validation_samples"], int)
            assert isinstance(data["training_samples"], int)
            
            # Check ranges
            assert 0.0 <= data["accuracy"] <= 1.0
            assert 0.0 <= data["precision"] <= 1.0
            assert 0.0 <= data["recall"] <= 1.0
            assert 0.0 <= data["f1_score"] <= 1.0


class TestPredictEndpoint:
    """Test single prediction endpoint."""
    
    def test_predict_valid_text(self):
        """Test prediction with valid text."""
        test_data = {"text": "This movie was absolutely amazing! I loved it."}
        
        response = client.post("/predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "label" in data
            assert "confidence" in data
            assert "model" in data
            assert "tokens_example" in data
            
            # Check types
            assert isinstance(data["label"], str)
            assert isinstance(data["confidence"], float)
            assert isinstance(data["model"], str)
            assert isinstance(data["tokens_example"], list)
            
            # Check values
            assert data["label"] in ["pos", "neg"]
            assert 0.0 <= data["confidence"] <= 1.0
            assert data["model"] in ["ml", "vader"]
    
    def test_predict_empty_text(self):
        """Test prediction with empty text."""
        test_data = {"text": ""}
        
        response = client.post("/predict", json=test_data)
        assert response.status_code == 422  # Validation error
        
        data = response.json()
        assert "detail" in data
    
    def test_predict_whitespace_text(self):
        """Test prediction with whitespace-only text."""
        test_data = {"text": "   \n\t  "}
        
        response = client.post("/predict", json=test_data)
        assert response.status_code == 422  # Validation error
        
        data = response.json()
        assert "detail" in data
    
    def test_predict_missing_text(self):
        """Test prediction with missing text field."""
        test_data = {}
        
        response = client.post("/predict", json=test_data)
        assert response.status_code == 422  # Validation error
        
        data = response.json()
        assert "detail" in data
    
    def test_predict_invalid_json(self):
        """Test prediction with invalid JSON."""
        response = client.post("/predict", data="invalid json")
        assert response.status_code == 422
    
    def test_predict_short_text(self):
        """Test prediction with very short text (should use VADER)."""
        test_data = {"text": "Great!"}
        
        response = client.post("/predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert data["model"] == "vader"
            assert data["label"] in ["pos", "neg"]
            assert 0.0 <= data["confidence"] <= 1.0
    
    def test_predict_negative_text(self):
        """Test prediction with clearly negative text."""
        test_data = {"text": "This movie was terrible. Waste of time and money."}
        
        response = client.post("/predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert data["label"] in ["pos", "neg"]
            assert 0.0 <= data["confidence"] <= 1.0


class TestBatchPredictEndpoint:
    """Test batch prediction endpoint."""
    
    def test_batch_predict_valid_texts(self):
        """Test batch prediction with valid texts."""
        test_data = {
            "texts": [
                "This movie was fantastic!",
                "Terrible acting and plot.",
                "Amazing cinematography!",
                "Waste of time."
            ]
        }
        
        response = client.post("/batch_predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert len(data["predictions"]) == len(test_data["texts"])
            
            for prediction in data["predictions"]:
                assert "label" in prediction
                assert "confidence" in prediction
                assert "model" in prediction
                assert "tokens_example" in prediction
                
                # Check types
                assert isinstance(prediction["label"], str)
                assert isinstance(prediction["confidence"], float)
                assert isinstance(prediction["model"], str)
                assert isinstance(prediction["tokens_example"], list)
                
                # Check values
                assert prediction["label"] in ["pos", "neg", "error"]
                assert 0.0 <= prediction["confidence"] <= 1.0
                assert prediction["model"] in ["ml", "vader", "error"]
    
    def test_batch_predict_empty_list(self):
        """Test batch prediction with empty list."""
        test_data = {"texts": []}
        
        response = client.post("/batch_predict", json=test_data)
        assert response.status_code == 422  # Validation error
        
        data = response.json()
        assert "detail" in data
    
    def test_batch_predict_missing_texts(self):
        """Test batch prediction with missing texts field."""
        test_data = {}
        
        response = client.post("/batch_predict", json=test_data)
        assert response.status_code == 422  # Validation error
        
        data = response.json()
        assert "detail" in data
    
    def test_batch_predict_mixed_texts(self):
        """Test batch prediction with mixed valid and invalid texts."""
        test_data = {
            "texts": [
                "This movie was great!",
                "",  # Empty string
                "Another good movie",
                "   ",  # Whitespace only
                "Final movie review"
            ]
        }
        
        response = client.post("/batch_predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert len(data["predictions"]) == len(test_data["texts"])
            
            # Check that some predictions might be errors
            for prediction in data["predictions"]:
                assert "label" in prediction
                assert "confidence" in prediction
                assert "model" in prediction
                assert "tokens_example" in prediction
    
    def test_batch_predict_single_text(self):
        """Test batch prediction with single text."""
        test_data = {"texts": ["This is a single movie review."]}
        
        response = client.post("/batch_predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert len(data["predictions"]) == 1
            
            prediction = data["predictions"][0]
            assert "label" in prediction
            assert "confidence" in prediction
            assert "model" in prediction
            assert "tokens_example" in prediction


class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_invalid_endpoint(self):
        """Test accessing non-existent endpoint."""
        response = client.get("/invalid-endpoint")
        assert response.status_code == 404
    
    def test_wrong_method(self):
        """Test using wrong HTTP method."""
        response = client.get("/predict")
        assert response.status_code == 405  # Method not allowed
    
    def test_malformed_json(self):
        """Test sending malformed JSON."""
        response = client.post(
            "/predict",
            data="{'text': 'test'}",  # Single quotes instead of double
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
    
    def test_large_text(self):
        """Test with very large text input."""
        large_text = "This is a test. " * 1000  # Very long text
        test_data = {"text": large_text}
        
        response = client.post("/predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "label" in data
            assert "confidence" in data
            assert "model" in data
            assert "tokens_example" in data
    
    def test_special_characters(self):
        """Test with special characters and unicode."""
        test_data = {"text": "This movie was amazing! 🎬⭐️ Great acting and story. 中文测试"}
        
        response = client.post("/predict", json=test_data)
        
        # Should either succeed or fail with service unavailable
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "label" in data
            assert "confidence" in data
            assert "model" in data
            assert "tokens_example" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
