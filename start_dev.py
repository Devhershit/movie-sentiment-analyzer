#!/usr/bin/env python3
"""
Development startup script for Movie Review System.

This script helps start all required services for development.
"""

import subprocess
import sys
import time
import os
import signal
from pathlib import Path

def check_redis():
    """Check if Redis is running."""
    try:
        import redis
        r = redis.Redis(host='localhost', port=6379, db=0)
        r.ping()
        print("✅ Redis is running")
        return True
    except:
        print("❌ Redis is not running. Please start Redis first:")
        print("   Windows: redis-server")
        print("   macOS: brew services start redis")
        print("   Linux: sudo systemctl start redis")
        return False

def start_fastapi():
    """Start FastAPI server."""
    print("🚀 Starting FastAPI server...")
    os.chdir("backend")
    return subprocess.Popen([
        sys.executable, "-m", "uvicorn", 
        "main:app", "--reload", "--host", "0.0.0.0", "--port", "8000"
    ])

def start_celery():
    """Start Celery worker."""
    print("🔄 Starting Celery worker...")
    os.chdir("backend")
    return subprocess.Popen([
        sys.executable, "-m", "celery", 
        "-A", "tasks", "worker", "--loglevel=info"
    ])

def start_frontend():
    """Start frontend server."""
    print("🌐 Starting frontend server...")
    os.chdir("frontend")
    return subprocess.Popen([
        sys.executable, "-m", "http.server", "3000"
    ])

def main():
    """Main startup function."""
    print("🎬 Movie Review System - Development Startup")
    print("=" * 50)
    
    # Check Redis
    if not check_redis():
        return
    
    # Change to project root
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    processes = []
    
    try:
        # Start FastAPI
        processes.append(start_fastapi())
        time.sleep(2)
        
        # Start Celery
        processes.append(start_celery())
        time.sleep(2)
        
        # Start Frontend
        processes.append(start_frontend())
        
        print("\n🎉 All services started!")
        print("📊 FastAPI: http://localhost:8000")
        print("📚 API Docs: http://localhost:8000/docs")
        print("🌐 Frontend: http://localhost:3000")
        print("🎬 Movie Page: http://localhost:3000/movie.html")
        print("\nPress Ctrl+C to stop all services")
        
        # Wait for interrupt
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n🛑 Stopping all services...")
        
        # Terminate all processes
        for process in processes:
            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        
        print("✅ All services stopped")

if __name__ == "__main__":
    main()
