"""
Movie Sentiment Analysis Prediction Module

Provides prediction functions with ML model and VADER fallback.
"""

import os
import json
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import numpy as np
import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Constants
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
VADER_THRESHOLD = 12  # Use VADER for texts shorter than this

# Global variables for lazy loading
_vectorizer = None
_model = None
_label_map = None
_vader_analyzer = None


def _load_artifacts() -> Tuple[Any, Any, Dict[str, str], Any]:
    """
    Load model artifacts from disk (lazy loading).
    
    Returns:
        Tuple of (vectorizer, model, label_map, vader_analyzer)
    """
    global _vectorizer, _model, _label_map, _vader_analyzer
    
    if _vectorizer is None:
        vectorizer_path = ARTIFACTS_DIR / "vectorizer.joblib"
        model_path = ARTIFACTS_DIR / "model.joblib"
        label_map_path = ARTIFACTS_DIR / "label_map.json"
        
        if not all(p.exists() for p in [vectorizer_path, model_path, label_map_path]):
            raise FileNotFoundError(
                "Model artifacts not found. Please run training first: "
                "python backend/model/train.py"
            )
        
        _vectorizer = joblib.load(vectorizer_path)
        _model = joblib.load(model_path)
        
        with open(label_map_path, 'r') as f:
            _label_map = json.load(f)
        
        _vader_analyzer = SentimentIntensityAnalyzer()
    
    return _vectorizer, _model, _label_map, _vader_analyzer


def _preprocess_text(text: str) -> str:
    """
    Preprocess text for prediction (same as training).
    
    Args:
        text: Raw text input
        
    Returns:
        Cleaned text
    """
    import re
    
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def _predict_vader(text: str) -> Dict[str, any]:
    """
    Predict sentiment using VADER for short texts.
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with prediction results
    """
    _, _, _, vader_analyzer = _load_artifacts()
    
    # Get VADER scores
    scores = vader_analyzer.polarity_scores(text)
    compound_score = scores['compound']
    
    # Convert to binary classification
    if compound_score >= 0.05:
        label = "pos"
        confidence = (compound_score + 1) / 2  # Scale to [0, 1]
    else:
        label = "neg"
        confidence = (1 - compound_score) / 2  # Scale to [0, 1]
    
    return {
        "label": label,
        "confidence": float(confidence),
        "model": "vader",
        "tokens_example": text.split()[:5]  # First 5 words as example
    }


def _predict_ml(text: str) -> Dict[str, any]:
    """
    Predict sentiment using the trained ML model.
    
    Args:
        text: Input text
        
    Returns:
        Dictionary with prediction results
    """
    vectorizer, model, label_map, _ = _load_artifacts()
    
    # Preprocess text
    processed_text = _preprocess_text(text)
    
    # Vectorize
    X = vectorizer.transform([processed_text])
    
    # Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    # Get confidence (probability of predicted class)
    confidence = float(probabilities[prediction])
    
    # Convert to string label
    label = label_map[str(prediction)]
    
    # Get top contributing features
    feature_names = vectorizer.get_feature_names_out()
    
    # Access coefficients from the base estimator
    if hasattr(model, 'base_estimator'):
        coefficients = model.base_estimator.coef_[0]
    else:
        # Fallback: use random features if coefficients not available
        top_features = processed_text.split()[:5]
        return {
            "label": label,
            "confidence": confidence,
            "model": "ml",
            "tokens_example": top_features
        }
    
    # Get top features for the predicted class
    if prediction == 1:  # Positive class
        top_indices = np.argsort(coefficients)[-5:][::-1]
    else:  # Negative class
        top_indices = np.argsort(coefficients)[:5]
    
    top_features = [feature_names[i] for i in top_indices if i < len(feature_names)]
    
    return {
        "label": label,
        "confidence": confidence,
        "model": "ml",
        "tokens_example": top_features
    }


def predict_label(text: str) -> Dict[str, any]:
    """
    Predict sentiment label for a single text.
    
    Args:
        text: Input text to analyze
        
    Returns:
        Dictionary containing:
        - label: "pos" or "neg"
        - confidence: float between 0 and 1
        - model: "ml" or "vader"
        - tokens_example: list of example tokens/features
        
    Raises:
        ValueError: If text is empty or invalid
    """
    if not text or not isinstance(text, str):
        raise ValueError("Text must be a non-empty string")
    
    # Basic input validation
    text = text.strip()
    if len(text) == 0:
        raise ValueError("Text cannot be empty or only whitespace")
    
    # Use VADER for very short texts
    if len(text) < VADER_THRESHOLD:
        return _predict_vader(text)
    else:
        return _predict_ml(text)


def predict_batch(texts: List[str]) -> List[Dict[str, any]]:
    """
    Predict sentiment labels for multiple texts.
    
    Args:
        texts: List of input texts to analyze
        
    Returns:
        List of prediction dictionaries (same format as predict_label)
        
    Raises:
        ValueError: If texts is empty or contains invalid entries
    """
    if not texts or not isinstance(texts, list):
        raise ValueError("Texts must be a non-empty list")
    
    if len(texts) == 0:
        raise ValueError("Texts list cannot be empty")
    
    results = []
    for i, text in enumerate(texts):
        try:
            result = predict_label(text)
            results.append(result)
        except ValueError as e:
            # Handle individual text errors
            results.append({
                "label": "error",
                "confidence": 0.0,
                "model": "error",
                "tokens_example": [],
                "error": str(e)
            })
    
    return results


def get_model_info() -> Dict[str, any]:
    """
    Get information about the loaded model.
    
    Returns:
        Dictionary with model information
    """
    try:
        vectorizer, model, label_map, _ = _load_artifacts()
        
        return {
            "model_type": "TF-IDF + Logistic Regression",
            "vectorizer_features": len(vectorizer.vocabulary_),
            "label_mapping": label_map,
            "vader_threshold": VADER_THRESHOLD,
            "artifacts_loaded": True
        }
    except FileNotFoundError:
        return {
            "model_type": "Not loaded",
            "artifacts_loaded": False,
            "error": "Model artifacts not found"
        }


# Test the module when run directly
if __name__ == "__main__":
    # Test predictions
    test_texts = [
        "This movie was absolutely amazing! I loved every minute of it.",
        "Terrible acting and a boring plot. Waste of time.",
        "ok",
        "Great!",
        "The cinematography was beautiful but the story was confusing."
    ]
    
    print("🎬 Testing Movie Sentiment Analysis")
    print("=" * 40)
    
    for text in test_texts:
        try:
            result = predict_label(text)
            print(f"\nText: '{text}'")
            print(f"Label: {result['label']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"Model: {result['model']}")
            print(f"Features: {result['tokens_example']}")
        except Exception as e:
            print(f"\nError with '{text}': {e}")

