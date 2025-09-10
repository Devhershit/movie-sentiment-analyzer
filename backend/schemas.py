"""
Pydantic schemas for the Movie Sentiment Analysis API.

Defines request and response models with proper validation.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """Request model for single text prediction."""
    text: str = Field(..., min_length=1, description="Text to analyze for sentiment")
    
    @field_validator('text')
    @classmethod
    def text_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Text cannot be empty or only whitespace')
        return v.strip()


class BatchPredictionRequest(BaseModel):
    """Request model for batch text prediction."""
    texts: List[str] = Field(..., min_length=1, description="List of texts to analyze")
    
    @field_validator('texts')
    @classmethod
    def texts_must_not_be_empty(cls, v):
        if not v:
            raise ValueError('Texts list cannot be empty')
        return v


class PredictionResponse(BaseModel):
    """Response model for a single prediction."""
    label: str = Field(..., description="Predicted sentiment: 'pos' or 'neg'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    model: str = Field(..., description="Model used: 'ml' or 'vader'")
    tokens_example: List[str] = Field(..., description="Example tokens or features used")


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse] = Field(..., description="List of prediction results")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Additional error details")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")


class MetricsResponse(BaseModel):
    """Response model for model metrics."""
    accuracy: float = Field(..., description="Model accuracy")
    precision: float = Field(..., description="Model precision")
    recall: float = Field(..., description="Model recall")
    f1_score: float = Field(..., description="Model F1 score")
    confusion_matrix: List[List[int]] = Field(..., description="Confusion matrix")
    validation_samples: int = Field(..., description="Number of validation samples")
    training_samples: int = Field(..., description="Number of training samples")


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    model_type: str = Field(..., description="Type of model")
    vectorizer_features: Optional[int] = Field(None, description="Number of features in vectorizer")
    label_mapping: Optional[Dict[str, str]] = Field(None, description="Label mapping")
    vader_threshold: int = Field(..., description="VADER threshold for short texts")
    artifacts_loaded: bool = Field(..., description="Whether model artifacts are loaded")
    error: Optional[str] = Field(None, description="Error message if artifacts not loaded")

