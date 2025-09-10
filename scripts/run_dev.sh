#!/bin/bash
# Movie Sentiment Analyzer - Unix Development Script
# This script sets up the environment and runs the application

set -e  # Exit on any error

echo ""
echo "========================================"
echo " Movie Sentiment Analyzer - Dev Setup"
echo "========================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH"
    echo "Please install Python 3.11+ and try again"
    exit 1
fi

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
echo "Found Python $PYTHON_VERSION"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "Virtual environment created successfully"
else
    echo "Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
python -m pip install --upgrade pip

# Install requirements
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Check if model artifacts exist
if [ ! -f "backend/model/artifacts/model.joblib" ]; then
    echo ""
    echo "Model artifacts not found. Training model..."
    echo "This may take several minutes..."
    python backend/model/train.py
    echo "Model training completed successfully"
else
    echo "Model artifacts found, skipping training"
fi

# Run tests
echo ""
echo "Running tests..."
python -m pytest tests/ -v || echo "WARNING: Some tests failed, but continuing..."

# Start the API server
echo ""
echo "========================================"
echo " Starting Movie Sentiment Analyzer API"
echo "========================================"
echo ""
echo "API will be available at: http://localhost:8000"
echo "API Documentation: http://localhost:8000/docs"
echo ""
echo "To use the frontend:"
echo "1. Open frontend/index.html in your browser, OR"
echo "2. Run: python -m http.server 3000 in the frontend directory"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start the server
cd backend
uvicorn main:app --reload --port 8000 --host 0.0.0.0
