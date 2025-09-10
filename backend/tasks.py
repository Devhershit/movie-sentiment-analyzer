"""
Celery tasks for background processing.

Handles movie aggregation updates and other heavy computations.
"""

import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from collections import Counter, defaultdict

try:
    from celery import Celery
    CELERY_AVAILABLE = True
except ImportError:
    print("Celery not available - background tasks disabled")
    CELERY_AVAILABLE = False
    Celery = None

from sqlalchemy.orm import sessionmaker
from sqlalchemy import func, desc

from db.database import engine
from db.models import Movie, Review, MovieAggregate, SentimentLabel, ModerationStatus

# Initialize Celery if available
if CELERY_AVAILABLE:
    celery_app = Celery(
        'movie_reviews',
        broker=os.getenv('REDIS_URL', 'redis://localhost:6379/0'),
        backend=os.getenv('REDIS_URL', 'redis://localhost:6379/0')
    )
else:
    # Create a mock celery app for when Celery is not available
    class MockCeleryApp:
        def task(self, *args, **kwargs):
            def decorator(func):
                def wrapper(*args, **kwargs):
                    print(f"Mock task {func.__name__} called - Celery not available")
                    return func(*args, **kwargs)
                return wrapper
            return decorator
        
        @property
        def conf(self):
            return type('MockConf', (), {'beat_schedule': {}})()
    
    celery_app = MockCeleryApp()

# Celery configuration
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=30 * 60,  # 30 minutes
    task_soft_time_limit=25 * 60,  # 25 minutes
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=1000,
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


@celery_app.task(bind=True, name='update_movie_aggregates')
def update_movie_aggregates(self, movie_id: int) -> Dict[str, Any]:
    """
    Update movie aggregates after new review submission.
    
    Args:
        movie_id: ID of the movie to update
        
    Returns:
        Dictionary with update results
    """
    try:
        db = SessionLocal()
        
        # Get movie
        movie = db.query(Movie).filter(Movie.id == movie_id).first()
        if not movie:
            return {"error": f"Movie {movie_id} not found"}
        
        # Get approved reviews for this movie
        reviews = db.query(Review).filter(
            Review.movie_id == movie_id,
            Review.moderation_status == ModerationStatus.APPROVED
        ).all()
        
        if not reviews:
            return {"message": f"No approved reviews found for movie {movie_id}"}
        
        # Calculate rating statistics
        ratings = [review.rating for review in reviews]
        avg_rating = sum(ratings) / len(ratings) if ratings else None
        count_ratings = len(ratings)
        
        # Calculate sentiment distribution
        sentiment_counts = Counter()
        for review in reviews:
            if review.sentiment_label:
                sentiment_counts[review.sentiment_label.value] += 1
        
        pos_count = sentiment_counts.get('pos', 0)
        neg_count = sentiment_counts.get('neg', 0)
        neutral_count = sentiment_counts.get('neutral', 0)
        
        # Extract and count keywords
        all_keywords = []
        for review in reviews:
            if review.keywords:
                all_keywords.extend(review.keywords)
        
        keyword_counts = Counter(all_keywords)
        top_keywords = [
            {"word": word, "count": count}
            for word, count in keyword_counts.most_common(10)
        ]
        
        # Calculate sentiment trend (last 30 days)
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        recent_reviews = db.query(Review).filter(
            Review.movie_id == movie_id,
            Review.moderation_status == ModerationStatus.APPROVED,
            Review.created_at >= thirty_days_ago
        ).all()
        
        # Group by date
        daily_sentiment = defaultdict(lambda: {"pos": 0, "neg": 0, "neutral": 0})
        for review in recent_reviews:
            if review.sentiment_label:
                date_str = review.created_at.date().isoformat()
                daily_sentiment[date_str][review.sentiment_label.value] += 1
        
        sentiment_trend = [
            {
                "date": date,
                "pos": counts["pos"],
                "neg": counts["neg"],
                "neutral": counts["neutral"]
            }
            for date, counts in sorted(daily_sentiment.items())
        ]
        
        # Update or create movie aggregate
        aggregate = db.query(MovieAggregate).filter(
            MovieAggregate.movie_id == movie_id
        ).first()
        
        if aggregate:
            # Update existing aggregate
            aggregate.avg_rating = avg_rating
            aggregate.count_ratings = count_ratings
            aggregate.pos_count = pos_count
            aggregate.neg_count = neg_count
            aggregate.neutral_count = neutral_count
            aggregate.top_keywords = top_keywords
            aggregate.sentiment_trend = sentiment_trend
            aggregate.last_updated = datetime.utcnow()
        else:
            # Create new aggregate
            aggregate = MovieAggregate(
                movie_id=movie_id,
                avg_rating=avg_rating,
                count_ratings=count_ratings,
                pos_count=pos_count,
                neg_count=neg_count,
                neutral_count=neutral_count,
                top_keywords=top_keywords,
                sentiment_trend=sentiment_trend
            )
            db.add(aggregate)
        
        db.commit()
        
        return {
            "movie_id": movie_id,
            "avg_rating": avg_rating,
            "count_ratings": count_ratings,
            "sentiment_distribution": {
                "positive": pos_count,
                "negative": neg_count,
                "neutral": neutral_count
            },
            "top_keywords": top_keywords,
            "trend_days": len(sentiment_trend)
        }
        
    except Exception as e:
        db.rollback()
        return {"error": f"Failed to update aggregates: {str(e)}"}
    
    finally:
        db.close()


@celery_app.task(name='cleanup_old_data')
def cleanup_old_data() -> Dict[str, Any]:
    """
    Clean up old data and optimize database.
    
    Returns:
        Dictionary with cleanup results
    """
    try:
        db = SessionLocal()
        
        # Clean up old flagged reviews (older than 30 days)
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        old_flagged = db.query(Review).filter(
            Review.moderation_status == ModerationStatus.FLAGGED,
            Review.created_at < thirty_days_ago
        ).delete()
        
        db.commit()
        
        return {
            "cleaned_flagged_reviews": old_flagged,
            "cleanup_date": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        db.rollback()
        return {"error": f"Cleanup failed: {str(e)}"}
    
    finally:
        db.close()


@celery_app.task(name='recalculate_all_aggregates')
def recalculate_all_aggregates() -> Dict[str, Any]:
    """
    Recalculate aggregates for all movies.
    
    Returns:
        Dictionary with recalculation results
    """
    try:
        db = SessionLocal()
        
        # Get all movies
        movies = db.query(Movie).all()
        results = []
        
        for movie in movies:
            result = update_movie_aggregates.delay(movie.id)
            results.append({
                "movie_id": movie.id,
                "title": movie.title,
                "task_id": result.id
            })
        
        return {
            "total_movies": len(movies),
            "tasks_queued": len(results),
            "results": results
        }
        
    except Exception as e:
        return {"error": f"Recalculation failed: {str(e)}"}
    
    finally:
        db.close()


# TMDb sync tasks
@celery_app.task(name='sync_tmdb_popular')
def sync_tmdb_popular(limit: int = 50) -> Dict[str, Any]:
    """
    Sync popular movies from TMDb.
    
    Args:
        limit: Number of popular movies to sync
        
    Returns:
        Dictionary with sync results
    """
    import asyncio
    from scripts.sync_tmdb import sync_popular_movies
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(sync_popular_movies(limit))
            return result
        finally:
            loop.close()
    except Exception as e:
        return {"error": f"TMDb sync failed: {str(e)}"}


@celery_app.task(name='sync_tmdb_now_playing')
def sync_tmdb_now_playing(limit: int = 20) -> Dict[str, Any]:
    """
    Sync now playing movies from TMDb.
    
    Args:
        limit: Number of now playing movies to sync
        
    Returns:
        Dictionary with sync results
    """
    import asyncio
    from scripts.sync_tmdb import sync_now_playing
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(sync_now_playing(limit))
            return result
        finally:
            loop.close()
    except Exception as e:
        return {"error": f"TMDb sync failed: {str(e)}"}


@celery_app.task(name='search_and_sync_movie')
def search_and_sync_movie_task(title: str) -> Dict[str, Any]:
    """
    Search and sync a movie by title from TMDb.
    
    Args:
        title: Movie title to search for
        
    Returns:
        Dictionary with sync results
    """
    import asyncio
    from scripts.sync_tmdb import search_and_sync_movie
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(search_and_sync_movie(title))
            return result
        finally:
            loop.close()
    except Exception as e:
        return {"error": f"Movie search and sync failed: {str(e)}"}


# Periodic tasks
@celery_app.task(name='daily_cleanup')
def daily_cleanup():
    """Daily cleanup task."""
    return cleanup_old_data()


@celery_app.task(name='weekly_recalculation')
def weekly_recalculation():
    """Weekly aggregate recalculation."""
    return recalculate_all_aggregates()


@celery_app.task(name='daily_tmdb_sync')
def daily_tmdb_sync():
    """Daily TMDb sync task."""
    # Sync popular movies
    popular_result = sync_tmdb_popular.delay(30)
    # Sync now playing movies
    now_playing_result = sync_tmdb_now_playing.delay(15)
    
    return {
        "popular_task_id": popular_result.id,
        "now_playing_task_id": now_playing_result.id,
        "message": "TMDb sync tasks queued"
    }


@celery_app.task(name='retrain_model')
def retrain_model_task() -> Dict[str, Any]:
    """
    Retrain the sentiment analysis model.
    
    Returns:
        Dictionary with training results
    """
    import subprocess
    import sys
    from pathlib import Path
    
    try:
        # Get the training script path
        script_path = Path(__file__).parent / "model" / "train_distilbert.py"
        
        # Run training script
        result = subprocess.run([
            sys.executable, str(script_path),
            "--datasets", "imdb", "amazon", "sentiment140",
            "--include-db",
            "--max-samples", "10000",
            "--mlflow"
        ], capture_output=True, text=True, timeout=3600)  # 1 hour timeout
        
        if result.returncode == 0:
            return {
                "success": True,
                "message": "Model retraining completed successfully",
                "stdout": result.stdout,
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            return {
                "success": False,
                "error": f"Training failed with return code {result.returncode}",
                "stderr": result.stderr,
                "timestamp": datetime.utcnow().isoformat()
            }
            
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": "Training timed out after 1 hour",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Training failed: {str(e)}",
            "timestamp": datetime.utcnow().isoformat()
        }


@celery_app.task(name='export_model_onnx')
def export_model_onnx_task() -> Dict[str, Any]:
    """
    Export the trained model to ONNX format.
    
    Returns:
        Dictionary with export results
    """
    import subprocess
    import sys
    from pathlib import Path
    
    try:
        # Get the export script path
        script_path = Path(__file__).parent / "model" / "export_onnx.py"
        
        # Find the latest model directory
        artifacts_dir = Path(__file__).parent / "model" / "artifacts"
        model_dirs = [d for d in artifacts_dir.glob("distilbert_*") if d.is_dir()]
        
        if not model_dirs:
            return {
                "success": False,
                "error": "No trained model found for export",
                "timestamp": datetime.utcnow().isoformat()
            }
        
        # Use the most recent model
        latest_model = max(model_dirs, key=lambda x: x.stat().st_mtime)
        
        # Run export script
        result = subprocess.run([
            sys.executable, str(script_path),
            "--model-path", str(latest_model),
            "--quantize",
            "--test"
        ], capture_output=True, text=True, timeout=600)  # 10 minute timeout
        
        if result.returncode == 0:
            return {
                "success": True,
                "message": "Model exported to ONNX successfully",
                "model_path": str(latest_model),
                "stdout": result.stdout,
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            return {
                "success": False,
                "error": f"Export failed with return code {result.returncode}",
                "stderr": result.stderr,
                "timestamp": datetime.utcnow().isoformat()
            }
            
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": "Export timed out after 10 minutes",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Export failed: {str(e)}",
            "timestamp": datetime.utcnow().isoformat()
        }


@celery_app.task(name='nightly_ml_pipeline')
def nightly_ml_pipeline():
    """
    Nightly ML pipeline: sync data, retrain model, export ONNX.
    
    Returns:
        Dictionary with pipeline results
    """
    results = {
        "pipeline_start": datetime.utcnow().isoformat(),
        "steps": {}
    }
    
    try:
        # Step 1: Sync TMDb data
        logger.info("Starting nightly ML pipeline: TMDb sync")
        tmdb_result = daily_tmdb_sync()
        results["steps"]["tmdb_sync"] = tmdb_result
        
        # Step 2: Retrain model (only if we have enough new data)
        logger.info("Starting nightly ML pipeline: Model retraining")
        retrain_result = retrain_model_task()
        results["steps"]["model_retrain"] = retrain_result
        
        # Step 3: Export to ONNX (only if retraining was successful)
        if retrain_result.get("success", False):
            logger.info("Starting nightly ML pipeline: ONNX export")
            export_result = export_model_onnx_task()
            results["steps"]["onnx_export"] = export_result
        else:
            results["steps"]["onnx_export"] = {
                "skipped": True,
                "reason": "Model retraining failed"
            }
        
        # Step 4: Update all movie aggregates
        logger.info("Starting nightly ML pipeline: Aggregate updates")
        aggregate_result = recalculate_all_aggregates()
        results["steps"]["aggregate_update"] = aggregate_result
        
        results["pipeline_end"] = datetime.utcnow().isoformat()
        results["success"] = True
        results["message"] = "Nightly ML pipeline completed"
        
        logger.info("Nightly ML pipeline completed successfully")
        
    except Exception as e:
        results["pipeline_end"] = datetime.utcnow().isoformat()
        results["success"] = False
        results["error"] = str(e)
        logger.error(f"Nightly ML pipeline failed: {e}")
    
    return results


# Celery beat schedule
celery_app.conf.beat_schedule = {
    'daily-cleanup': {
        'task': 'daily_cleanup',
        'schedule': 60.0 * 60.0 * 24.0,  # Every 24 hours
    },
    'weekly-recalculation': {
        'task': 'weekly_recalculation',
        'schedule': 60.0 * 60.0 * 24.0 * 7.0,  # Every 7 days
    },
    'daily-tmdb-sync': {
        'task': 'daily_tmdb_sync',
        'schedule': 60.0 * 60.0 * 6.0,  # Every 6 hours
    },
    'nightly-ml-pipeline': {
        'task': 'nightly_ml_pipeline',
        'schedule': 60.0 * 60.0 * 24.0,  # Every 24 hours at midnight
    },
    'hourly-model-export': {
        'task': 'export_model_onnx',
        'schedule': 60.0 * 60.0,  # Every hour (for testing)
    },
}
