#!/usr/bin/env python3
"""
Complete test script for Movie Sentiment Analyzer
Tests all components: model, API, and basic functionality
"""

import sys
import os
import json
import time
import requests
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_path))

def test_model():
    """Test the model directly."""
    print("🧪 Testing Model...")
    try:
        from model.predict import predict_label, predict_batch
        
        # Test single prediction
        result = predict_label("This movie was absolutely amazing!")
        assert result["label"] in ["pos", "neg"]
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["model"] in ["ml", "vader"]
        print(f"✅ Single prediction: {result}")
        
        # Test batch prediction
        results = predict_batch([
            "Great movie!",
            "Terrible acting.",
            "Amazing cinematography!"
        ])
        assert len(results) == 3
        for result in results:
            assert result["label"] in ["pos", "neg"]
            assert 0.0 <= result["confidence"] <= 1.0
        print(f"✅ Batch prediction: {len(results)} results")
        
        return True
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def test_api():
    """Test the API endpoints."""
    print("\n🌐 Testing API...")
    base_url = "http://localhost:8000"
    
    try:
        # Test health endpoint
        response = requests.get(f"{base_url}/health", timeout=5)
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        print("✅ Health check passed")
        
        # Test prediction endpoint
        response = requests.post(
            f"{base_url}/predict",
            json={"text": "This movie was fantastic!"},
            timeout=5
        )
        assert response.status_code == 200
        data = response.json()
        assert "label" in data
        assert "confidence" in data
        assert "model" in data
        print(f"✅ Prediction endpoint: {data}")
        
        # Test batch prediction
        response = requests.post(
            f"{base_url}/batch_predict",
            json={"texts": ["Great movie!", "Terrible plot."]},
            timeout=5
        )
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 2
        print(f"✅ Batch prediction: {len(data['predictions'])} results")
        
        # Test metrics endpoint
        response = requests.get(f"{base_url}/metrics", timeout=5)
        assert response.status_code == 200
        data = response.json()
        assert "accuracy" in data
        assert "f1_score" in data
        print(f"✅ Metrics endpoint: F1={data['f1_score']:.3f}")
        
        return True
    except requests.exceptions.ConnectionError:
        print("❌ API not running. Please start the server first.")
        return False
    except Exception as e:
        print(f"❌ API test failed: {e}")
        return False

def test_frontend_files():
    """Test that frontend files exist and are valid."""
    print("\n🎨 Testing Frontend Files...")
    
    frontend_files = [
        "frontend/index.html",
        "frontend/styles.css", 
        "frontend/app.js"
    ]
    
    for file_path in frontend_files:
        if not Path(file_path).exists():
            print(f"❌ Missing file: {file_path}")
            return False
        print(f"✅ Found: {file_path}")
    
    return True

def main():
    """Run all tests."""
    print("🎬 Movie Sentiment Analyzer - Complete Test Suite")
    print("=" * 60)
    
    # Test model
    model_ok = test_model()
    
    # Test frontend files
    frontend_ok = test_frontend_files()
    
    # Test API (only if server is running)
    api_ok = test_api()
    
    print("\n" + "=" * 60)
    print("📊 Test Results:")
    print(f"Model: {'✅ PASS' if model_ok else '❌ FAIL'}")
    print(f"Frontend: {'✅ PASS' if frontend_ok else '❌ FAIL'}")
    print(f"API: {'✅ PASS' if api_ok else '❌ FAIL'}")
    
    if model_ok and frontend_ok:
        print("\n🎉 Core functionality is working!")
        print("\nTo use the application:")
        print("1. Start the API server: cd backend && uvicorn main:app --reload --port 8000")
        print("2. Open frontend/index.html in your browser")
        print("3. Or run: python -m http.server 3000 in the frontend directory")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
