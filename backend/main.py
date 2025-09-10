
"""
FastAPI application for Movie Sentiment Analysis.

Provides REST API endpoints for sentiment analysis with CORS support.
"""

import json
from typing import List, Dict, Any
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas import (
    PredictionRequest, 
    PredictionResponse, 
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    ErrorResponse
)
from model.predict import predict_label, predict_batch, get_model_info

# Try to import advanced inference server (optional)
try:
    from model.serve import get_inference_server
    ADVANCED_INFERENCE_AVAILABLE = True
except ImportError:
    print("Advanced inference server not available (torch not installed)")
    ADVANCED_INFERENCE_AVAILABLE = False
    get_inference_server = None
from api.reviews import router as reviews_router
from api.movies import router as movies_router
from db.database import engine, Base

# Initialize FastAPI app
app = FastAPI(
    title="Movie Sentiment Analysis API",
    description="A production-ready sentiment analysis API for movie reviews",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Include routers
app.include_router(reviews_router)
app.include_router(movies_router)

# Global inference server
inference_server = None

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global inference_server
    
    # Initialize inference server if available
    if ADVANCED_INFERENCE_AVAILABLE and get_inference_server:
        try:
            inference_server = get_inference_server()
            print("✅ Advanced inference server initialized")
        except Exception as e:
            print(f"⚠️ Failed to initialize advanced inference server: {e}")
            inference_server = None
    else:
        print("ℹ️ Using basic inference (advanced server not available)")
        inference_server = None
    
    # Create database tables
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ Database tables created")
    except Exception as e:
        print(f"❌ Database setup failed: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    global inference_server
    
    try:
        if inference_server and ADVANCED_INFERENCE_AVAILABLE:
            await inference_server.stop()
            print("✅ Advanced inference server stopped")
        else:
            print("ℹ️ No advanced inference server to stop")
    except Exception as e:
        print(f"❌ Shutdown error: {e}")



@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_information():
    """Get information about the loaded model."""
    try:
        info = get_model_info()
        return ModelInfoResponse(**info)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model information: {str(e)}"
        )


@app.get("/metrics", response_model=MetricsResponse, tags=["Model"])
async def get_metrics():
    """Get model performance metrics."""
    try:
        metrics_path = Path(__file__).parent / "model" / "artifacts" / "metrics.json"
        
        if not metrics_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Metrics not found. Please train the model first."
            )
        
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        
        return MetricsResponse(**metrics)
    
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Metrics file not found. Please train the model first."
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load metrics: {str(e)}"
        )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_sentiment(request: PredictionRequest):
    """
    Predict sentiment for a single text.
    
    - **text**: The movie review text to analyze
    
    Returns prediction with label, confidence, model used, and example features.
    """
    try:
        result = predict_label(request.text)
        return PredictionResponse(**result)
    
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available. Please train the model first."
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch_sentiment(request: BatchPredictionRequest):
    """
    Predict sentiment for multiple texts in batch.
    
    - **texts**: List of movie review texts to analyze
    
    Returns list of predictions with labels, confidence scores, models used, and example features.
    """
    try:
        results = predict_batch(request.texts)
        
        # Convert to PredictionResponse objects
        predictions = []
        for result in results:
            if "error" in result:
                # Handle individual errors in batch
                predictions.append(PredictionResponse(
                    label="error",
                    confidence=0.0,
                    model="error",
                    tokens_example=[]
                ))
            else:
                predictions.append(PredictionResponse(**result))
        
        return BatchPredictionResponse(predictions=predictions)
    
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available. Please train the model first."
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler for consistent error responses."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            detail=f"Status code: {exc.status_code}"
        ).model_dump()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """General exception handler for unexpected errors."""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc)
        ).model_dump()
    )


# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Movie Sentiment Analysis API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/batch_predict",
            "metrics": "/metrics",
            "model_info": "/model/info"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

