"""
Movie Sentiment Analysis Model Training

Trains a TF-IDF + Logistic Regression model on the IMDB dataset.
Saves model artifacts and evaluation metrics.
"""

import os
import json
import re
from typing import Dict, List, Tuple, Any
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.calibration import CalibratedClassifierCV
import joblib

# Constants
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Model parameters
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 100_000,
    "sublinear_tf": True,
    "stop_words": "english"
}

LOGISTIC_PARAMS = {
    "random_state": 42,
    "class_weight": "balanced",
    "max_iter": 1000
}

MAX_LENGTH = 2000


def preprocess_text(text: str) -> str:
    """
    Preprocess text by cleaning and normalizing.
    
    Args:
        text: Raw text input
        
    Returns:
        Cleaned text
    """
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
    
    # Limit length to avoid outliers
    if len(text) > MAX_LENGTH:
        text = text[:MAX_LENGTH]
    
    return text


def load_and_preprocess_data() -> Tuple[List[str], List[int]]:
    """
    Load IMDB dataset and preprocess the text data.
    
    Returns:
        Tuple of (texts, labels) where labels are 0 (negative) or 1 (positive)
    """
    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    
    # Use only the training split for simplicity
    train_data = dataset["train"]
    
    print(f"Loaded {len(train_data)} training examples")
    
    # Extract texts and labels
    texts = [item["text"] for item in train_data]
    labels = [item["label"] for item in train_data]
    
    print("Preprocessing texts...")
    # Preprocess all texts
    processed_texts = [preprocess_text(text) for text in texts]
    
    # Filter out empty texts
    valid_indices = [i for i, text in enumerate(processed_texts) if len(text.strip()) > 0]
    processed_texts = [processed_texts[i] for i in valid_indices]
    labels = [labels[i] for i in valid_indices]
    
    print(f"After preprocessing: {len(processed_texts)} examples")
    
    return processed_texts, labels


def train_model(texts: List[str], labels: List[int]) -> Tuple[Any, Any, Dict[str, float]]:
    """
    Train the TF-IDF + Logistic Regression model.
    
    Args:
        texts: List of preprocessed text documents
        labels: List of binary labels (0=negative, 1=positive)
        
    Returns:
        Tuple of (vectorizer, model, metrics)
    """
    print("Splitting data...")
    # Split into train/validation (90/10)
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.1, random_state=42, stratify=labels
    )
    
    print("Vectorizing texts...")
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    print("Training Logistic Regression...")
    # Train base logistic regression
    base_model = LogisticRegression(**LOGISTIC_PARAMS)
    base_model.fit(X_train_tfidf, y_train)
    
    # Calibrate the model for better probability estimates
    model = CalibratedClassifierCV(base_model, method='sigmoid', cv=3)
    model.fit(X_train_tfidf, y_train)
    
    print("Evaluating model...")
    # Make predictions
    y_pred = model.predict(X_val_tfidf)
    y_pred_proba = model.predict_proba(X_val_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, average='weighted')
    recall = recall_score(y_val, y_pred, average='weighted')
    f1 = f1_score(y_val, y_pred, average='weighted')
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "validation_samples": len(X_val),
        "training_samples": len(X_train)
    }
    
    print(f"\nModel Performance:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"           Predicted")
    print(f"Actual     Neg  Pos")
    print(f"Neg        {cm[0,0]:4d} {cm[0,1]:4d}")
    print(f"Pos        {cm[1,0]:4d} {cm[1,1]:4d}")
    
    return vectorizer, model, metrics


def save_artifacts(vectorizer: Any, model: Any, metrics: Dict[str, float]) -> None:
    """
    Save model artifacts and metrics to disk.
    
    Args:
        vectorizer: Trained TF-IDF vectorizer
        model: Trained calibrated model
        metrics: Evaluation metrics dictionary
    """
    print("Saving artifacts...")
    
    # Save vectorizer
    vectorizer_path = ARTIFACTS_DIR / "vectorizer.joblib"
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Saved vectorizer to {vectorizer_path}")
    
    # Save model
    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")
    
    # Save label mapping
    label_map = {"0": "neg", "1": "pos"}
    label_map_path = ARTIFACTS_DIR / "label_map.json"
    with open(label_map_path, 'w') as f:
        json.dump(label_map, f, indent=2)
    print(f"Saved label map to {label_map_path}")
    
    # Save metrics
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")


def main():
    """Main training pipeline."""
    print("🎬 Movie Sentiment Analysis - Model Training")
    print("=" * 50)
    
    # Check if artifacts already exist
    if all((ARTIFACTS_DIR / f).exists() for f in ["vectorizer.joblib", "model.joblib", "label_map.json"]):
        print("Model artifacts already exist. Skipping training.")
        print("To retrain, delete the artifacts directory and run again.")
        return
    
    try:
        # Load and preprocess data
        texts, labels = load_and_preprocess_data()
        
        # Train model
        vectorizer, model, metrics = train_model(texts, labels)
        
        # Save artifacts
        save_artifacts(vectorizer, model, metrics)
        
        print("\n✅ Training completed successfully!")
        print(f"Artifacts saved to: {ARTIFACTS_DIR}")
        
    except Exception as e:
        print(f"\n❌ Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()

