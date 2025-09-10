@echo off
REM Movie Sentiment Analyzer - Windows Development Script
REM This script sets up the environment and runs the application

echo.
echo ========================================
echo  Movie Sentiment Analyzer - Dev Setup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.11+ and try again
    pause
    exit /b 1
)

REM Check Python version
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo Found Python %PYTHON_VERSION%

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo.
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
    echo Virtual environment created successfully
) else (
    echo Virtual environment already exists
)

REM Activate virtual environment
echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

REM Upgrade pip
echo.
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install requirements
echo.
echo Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

REM Check if model artifacts exist
if not exist "backend\model\artifacts\model.joblib" (
    echo.
    echo Model artifacts not found. Training model...
    echo This may take several minutes...
    python backend\model\train.py
    if errorlevel 1 (
        echo ERROR: Model training failed
        pause
        exit /b 1
    )
    echo Model training completed successfully
) else (
    echo Model artifacts found, skipping training
)

REM Run tests
echo.
echo Running tests...
python -m pytest tests\ -v
if errorlevel 1 (
    echo WARNING: Some tests failed, but continuing...
)

REM Start the API server
echo.
echo ========================================
echo  Starting Movie Sentiment Analyzer API
echo ========================================
echo.
echo API will be available at: http://localhost:8000
echo API Documentation: http://localhost:8000/docs
echo.
echo To use the frontend:
echo 1. Open frontend\index.html in your browser, OR
echo 2. Run: python -m http.server 3000 in the frontend directory
echo.
echo Press Ctrl+C to stop the server
echo.

REM Start the server
cd backend
uvicorn main:app --reload --port 8000 --host 0.0.0.0

pause
