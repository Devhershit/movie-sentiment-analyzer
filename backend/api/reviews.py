"""
Review API endpoints for the Movie Review System.
"""

from datetime import datetime
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc, asc, func

from db.database import get_db
from db.models import Movie, User, Review, MovieAggregate, SentimentLabel, ModerationStatus
from db.schemas import (
    ReviewCreateRequest, ReviewResponse, ReviewListResponse,
    MovieSummaryResponse, MovieResponse, MovieAggregateResponse,
    ReviewQueryParams, MovieSummaryQueryParams
)
from model.predict import predict_label
from model.aspect import analyze_review_content

# Try to import advanced inference functions (optional)
try:
    from model.serve import predict_sentiment, predict_sentiment_batch
    ADVANCED_INFERENCE_AVAILABLE = True
except ImportError:
    print("Advanced inference not available in reviews API")
    ADVANCED_INFERENCE_AVAILABLE = False
    predict_sentiment = None
    predict_sentiment_batch = None
# Try to import Celery tasks (optional)
try:
    from tasks import update_movie_aggregates
    CELERY_TASKS_AVAILABLE = True
except ImportError:
    print("Celery tasks not available")
    CELERY_TASKS_AVAILABLE = False
    update_movie_aggregates = None

router = APIRouter(prefix="/movies", tags=["Reviews"])


@router.post("/{movie_id}/reviews", response_model=ReviewResponse, status_code=status.HTTP_201_CREATED)
async def create_review(
    movie_id: int,
    review_data: ReviewCreateRequest,
    db: Session = Depends(get_db)
):
    """
    Submit a new review for a movie.
    
    - **movie_id**: ID of the movie
    - **review_data**: Review data including rating, text, and user info
    
    Returns the created review with sentiment analysis.
    """
    # Check if movie exists
    movie = db.query(Movie).filter(Movie.id == movie_id).first()
    if not movie:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie with id {movie_id} not found"
        )
    
    # Validate user if provided
    user = None
    if review_data.user_id:
        user = db.query(User).filter(User.id == review_data.user_id).first()
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"User with id {review_data.user_id} not found"
            )
    
    # Analyze review content
    analysis_result = {}
    sentiment_label = None
    sentiment_score = None
    model_used = None
    moderation_status = ModerationStatus.APPROVED
    
    if review_data.text:
        # Run sentiment analysis using new batched predictor
        try:
            import asyncio
            if ADVANCED_INFERENCE_AVAILABLE and predict_sentiment:
                sentiment_result = asyncio.run(predict_sentiment(review_data.text))
            else:
                raise Exception("Advanced inference not available")
            sentiment_label = SentimentLabel(sentiment_result['label'])
            sentiment_score = sentiment_result['confidence']
            model_used = sentiment_result['model']
        except Exception as e:
            print(f"Batched sentiment analysis failed, falling back to legacy: {e}")
            try:
                # Fallback to legacy predictor
                sentiment_result = predict_label(review_data.text)
                sentiment_label = SentimentLabel(sentiment_result['label'])
                sentiment_score = sentiment_result['confidence']
                model_used = sentiment_result['model']
            except Exception as e2:
                print(f"Legacy sentiment analysis also failed: {e2}")
                sentiment_label = SentimentLabel.NEUTRAL
                sentiment_score = 0.5
                model_used = "error"
        
        # Analyze content for keywords, aspects, and profanity
        analysis_result = analyze_review_content(review_data.text)
        
        # Set moderation status based on profanity check
        if analysis_result.get('has_profanity', False):
            moderation_status = ModerationStatus.FLAGGED
    
    # Create review
    review = Review(
        movie_id=movie_id,
        user_id=review_data.user_id,
        anon_name=review_data.anon_name,
        rating=review_data.rating,
        text=review_data.text,
        sentiment_label=sentiment_label,
        sentiment_score=sentiment_score,
        model=model_used,
        keywords=analysis_result.get('keywords', []),
        aspects=analysis_result.get('aspects', {}),
        moderation_status=moderation_status
    )
    
    db.add(review)
    db.commit()
    db.refresh(review)
    
    # Enqueue background task to update aggregates (if available)
    if CELERY_TASKS_AVAILABLE and update_movie_aggregates:
        try:
            update_movie_aggregates.delay(movie_id)
            print(f"Enqueued aggregation task for movie {movie_id}")
        except Exception as e:
            print(f"Failed to enqueue aggregation task: {e}")
    else:
        print("Celery tasks not available - skipping aggregation update")
    
    return review


@router.get("/{movie_id}/reviews", response_model=ReviewListResponse)
async def get_movie_reviews(
    movie_id: int,
    limit: int = Query(20, ge=1, le=100, description="Number of reviews per page"),
    page: int = Query(1, ge=1, description="Page number"),
    sort: str = Query("recent", description="Sort order: recent, helpful, positive"),
    sentiment: Optional[str] = Query(None, description="Filter by sentiment: pos, neg, neutral"),
    min_rating: Optional[int] = Query(None, ge=1, le=10, description="Minimum rating filter"),
    max_rating: Optional[int] = Query(None, ge=1, le=10, description="Maximum rating filter"),
    db: Session = Depends(get_db)
):
    """
    Get paginated reviews for a movie.
    
    - **movie_id**: ID of the movie
    - **limit**: Number of reviews per page (1-100)
    - **page**: Page number
    - **sort**: Sort order (recent, helpful, positive)
    - **sentiment**: Filter by sentiment
    - **min_rating**: Minimum rating filter
    - **max_rating**: Maximum rating filter
    
    Returns paginated list of reviews.
    """
    # Check if movie exists
    movie = db.query(Movie).filter(Movie.id == movie_id).first()
    if not movie:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie with id {movie_id} not found"
        )
    
    # Build query
    query = db.query(Review).filter(
        Review.movie_id == movie_id,
        Review.moderation_status == ModerationStatus.APPROVED
    )
    
    # Apply filters
    if sentiment:
        try:
            sentiment_enum = SentimentLabel(sentiment)
            query = query.filter(Review.sentiment_label == sentiment_enum)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid sentiment filter. Use 'pos', 'neg', or 'neutral'"
            )
    
    if min_rating is not None:
        query = query.filter(Review.rating >= min_rating)
    
    if max_rating is not None:
        query = query.filter(Review.rating <= max_rating)
    
    # Apply sorting
    if sort == "recent":
        query = query.order_by(desc(Review.created_at))
    elif sort == "helpful":
        # For now, sort by rating (higher rating = more helpful)
        query = query.order_by(desc(Review.rating), desc(Review.created_at))
    elif sort == "positive":
        query = query.order_by(desc(Review.sentiment_score), desc(Review.created_at))
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid sort parameter. Use 'recent', 'helpful', or 'positive'"
        )
    
    # Get total count
    total = query.count()
    
    # Apply pagination
    offset = (page - 1) * limit
    reviews = query.offset(offset).limit(limit).all()
    
    # Calculate total pages
    total_pages = (total + limit - 1) // limit
    
    return ReviewListResponse(
        reviews=reviews,
        total=total,
        page=page,
        limit=limit,
        total_pages=total_pages
    )


@router.get("/{movie_id}/summary", response_model=MovieSummaryResponse)
async def get_movie_summary(
    movie_id: int,
    include: str = Query("all", description="What to include: all, reviews, trend, keywords"),
    limit: int = Query(5, ge=1, le=20, description="Number of sample reviews"),
    db: Session = Depends(get_db)
):
    """
    Get comprehensive movie summary with aggregates and sample reviews.
    
    - **movie_id**: ID of the movie
    - **include**: What data to include (all, reviews, trend, keywords)
    - **limit**: Number of sample reviews to return
    
    Returns movie summary with aggregated statistics.
    """
    # Check if movie exists
    movie = db.query(Movie).filter(Movie.id == movie_id).first()
    if not movie:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie with id {movie_id} not found"
        )
    
    # Get movie aggregate
    aggregate = db.query(MovieAggregate).filter(
        MovieAggregate.movie_id == movie_id
    ).first()
    
    # If no aggregate exists, create a basic one
    if not aggregate:
        aggregate = MovieAggregate(
            movie_id=movie_id,
            avg_rating=None,
            count_ratings=0,
            pos_count=0,
            neg_count=0,
            neutral_count=0,
            top_keywords=[],
            sentiment_trend=[]
        )
    
    # Get sample reviews
    sample_reviews = []
    if include in ["all", "reviews"]:
        sample_reviews = db.query(Review).filter(
            Review.movie_id == movie_id,
            Review.moderation_status == ModerationStatus.APPROVED
        ).order_by(desc(Review.created_at)).limit(limit).all()
    
    # Build response
    movie_response = MovieResponse.from_orm(movie)
    
    aggregate_response = MovieAggregateResponse(
        movie_id=movie_id,
        avg_rating=aggregate.avg_rating,
        count_ratings=aggregate.count_ratings,
        sentiment=aggregate.sentiment_distribution,
        top_keywords=aggregate.top_keywords if include in ["all", "keywords"] else [],
        sentiment_trend=aggregate.sentiment_trend if include in ["all", "trend"] else [],
        last_updated=aggregate.last_updated
    )
    
    return MovieSummaryResponse(
        movie=movie_response,
        aggregate=aggregate_response,
        sample_reviews=sample_reviews
    )


@router.post("/batch-predict")
async def batch_predict_sentiment(
    texts: List[str],
    db: Session = Depends(get_db)
):
    """
    Predict sentiment for multiple texts using the batched inference server.
    
    - **texts**: List of texts to analyze
    
    Returns batch prediction results.
    """
    if not texts or len(texts) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No texts provided"
        )
    
    if len(texts) > 100:  # Limit batch size
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch size too large. Maximum 100 texts per request."
        )
    
    try:
        if ADVANCED_INFERENCE_AVAILABLE and predict_sentiment_batch:
            import asyncio
            results = await predict_sentiment_batch(texts)
            model_type = "batched_distilbert"
        else:
            # Fallback to basic batch prediction
            results = []
            for text in texts:
                result = predict_label(text)
                results.append({
                    "text": text,
                    "label": result['label'],
                    "confidence": result['confidence'],
                    "model": result['model']
                })
            model_type = "basic_batch"
        
        return {
            "predictions": results,
            "count": len(results),
            "model_type": model_type
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@router.get("/{movie_id}/reviews/stats")
async def get_review_stats(
    movie_id: int,
    db: Session = Depends(get_db)
):
    """
    Get detailed review statistics for a movie.
    
    - **movie_id**: ID of the movie
    
    Returns detailed statistics about reviews.
    """
    # Check if movie exists
    movie = db.query(Movie).filter(Movie.id == movie_id).first()
    if not movie:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie with id {movie_id} not found"
        )
    
    # Get review statistics
    stats = db.query(
        func.count(Review.id).label('total_reviews'),
        func.avg(Review.rating).label('avg_rating'),
        func.min(Review.rating).label('min_rating'),
        func.max(Review.rating).label('max_rating'),
        func.count(Review.id).filter(Review.sentiment_label == SentimentLabel.POSITIVE).label('positive_count'),
        func.count(Review.id).filter(Review.sentiment_label == SentimentLabel.NEGATIVE).label('negative_count'),
        func.count(Review.id).filter(Review.sentiment_label == SentimentLabel.NEUTRAL).label('neutral_count')
    ).filter(
        Review.movie_id == movie_id,
        Review.moderation_status == ModerationStatus.APPROVED
    ).first()
    
    return {
        "movie_id": movie_id,
        "total_reviews": stats.total_reviews or 0,
        "average_rating": round(stats.avg_rating, 2) if stats.avg_rating else None,
        "rating_range": {
            "min": stats.min_rating,
            "max": stats.max_rating
        },
        "sentiment_distribution": {
            "positive": stats.positive_count or 0,
            "negative": stats.negative_count or 0,
            "neutral": stats.neutral_count or 0
        }
    }
