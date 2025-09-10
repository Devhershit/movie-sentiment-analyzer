"""
Movie management API endpoints.
"""

import os
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc, asc, func

from db.database import get_db
from db.models import Movie, Review, MovieAggregate
from db.schemas import MovieCreateRequest, MovieResponse

router = APIRouter(prefix="/movies", tags=["Movies"])


@router.post("", response_model=MovieResponse, status_code=status.HTTP_201_CREATED)
async def create_movie(
    movie_data: MovieCreateRequest,
    db: Session = Depends(get_db)
):
    """
    Create a new movie.
    
    - **movie_data**: Movie data including title, release date, and metadata
    
    Returns the created movie.
    """
    # Check if movie with same title already exists
    existing_movie = db.query(Movie).filter(
        func.lower(Movie.title) == func.lower(movie_data.title)
    ).first()
    
    if existing_movie:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Movie with title '{movie_data.title}' already exists"
        )
    
    # Check if TMDb ID already exists
    if movie_data.tmdb_id:
        existing_tmdb = db.query(Movie).filter(Movie.tmdb_id == movie_data.tmdb_id).first()
        if existing_tmdb:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Movie with TMDb ID {movie_data.tmdb_id} already exists"
            )
    
    # Create movie
    movie = Movie(
        tmdb_id=movie_data.tmdb_id,
        title=movie_data.title,
        release_date=movie_data.release_date,
        movie_metadata=movie_data.movie_metadata
    )
    
    db.add(movie)
    db.commit()
    db.refresh(movie)
    
    return movie


@router.get("", response_model=List[MovieResponse])
async def list_movies(
    limit: int = Query(20, ge=1, le=100, description="Number of movies per page"),
    offset: int = Query(0, ge=0, description="Number of movies to skip"),
    search: Optional[str] = Query(None, description="Search by title"),
    sort: str = Query("title", description="Sort order: title, release_date, created"),
    order: str = Query("asc", description="Sort direction: asc, desc"),
    db: Session = Depends(get_db)
):
    """
    List movies with optional filtering and sorting.
    
    - **limit**: Number of movies per page
    - **offset**: Number of movies to skip
    - **search**: Search by title
    - **sort**: Sort field
    - **order**: Sort direction
    
    Returns list of movies.
    """
    # Build query
    query = db.query(Movie)
    
    # Apply search filter
    if search:
        query = query.filter(Movie.title.ilike(f"%{search}%"))
    
    # Apply sorting
    sort_field = getattr(Movie, sort, Movie.title)
    if order == "desc":
        query = query.order_by(desc(sort_field))
    else:
        query = query.order_by(asc(sort_field))
    
    # Apply pagination
    movies = query.offset(offset).limit(limit).all()
    
    return movies


@router.get("/{movie_id}", response_model=MovieResponse)
async def get_movie(
    movie_id: int,
    db: Session = Depends(get_db)
):
    """
    Get a specific movie by ID.
    
    - **movie_id**: ID of the movie
    
    Returns the movie details.
    """
    movie = db.query(Movie).filter(Movie.id == movie_id).first()
    if not movie:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie with id {movie_id} not found"
        )
    
    return movie


@router.get("/{movie_id}/exists")
async def check_movie_exists(
    movie_id: int,
    db: Session = Depends(get_db)
):
    """
    Check if a movie exists.
    
    - **movie_id**: ID of the movie
    
    Returns existence status.
    """
    exists = db.query(Movie).filter(Movie.id == movie_id).first() is not None
    return {"exists": exists, "movie_id": movie_id}


@router.get("/search/by-title")
async def search_movies_by_title(
    title: str = Query(..., description="Title to search for"),
    limit: int = Query(10, ge=1, le=50, description="Maximum number of results"),
    db: Session = Depends(get_db)
):
    """
    Search movies by title.
    
    - **title**: Title to search for
    - **limit**: Maximum number of results
    
    Returns list of matching movies.
    """
    movies = db.query(Movie).filter(
        Movie.title.ilike(f"%{title}%")
    ).limit(limit).all()
    
    return {
        "query": title,
        "count": len(movies),
        "movies": movies
    }


@router.get("/search/tmdb")
async def search_tmdb_movies(
    query: str = Query(..., description="Search query for TMDb"),
    limit: int = Query(10, ge=1, le=20, description="Maximum number of results"),
    db: Session = Depends(get_db)
):
    """
    Search movies on TMDb and optionally sync them.
    
    - **query**: Search query
    - **limit**: Maximum number of results
    
    Returns TMDb search results.
    """
    import asyncio
    from scripts.sync_tmdb import TMDbClient, extract_movie_metadata
    
    tmdb_api_key = os.getenv('TMDB_API_KEY')
    if not tmdb_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMDb API key not configured"
        )
    
    async def search_tmdb():
        async with TMDbClient(tmdb_api_key) as client:
            search_data = await client.search_movies(query)
            return search_data.get("results", [])[:limit]
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            tmdb_results = loop.run_until_complete(search_tmdb())
            
            # Process results to include metadata
            processed_results = []
            for movie_data in tmdb_results:
                metadata = extract_movie_metadata(movie_data)
                processed_results.append({
                    "tmdb_id": movie_data.get("id"),
                    "title": movie_data.get("title"),
                    "original_title": movie_data.get("original_title"),
                    "release_date": movie_data.get("release_date"),
                    "overview": movie_data.get("overview"),
                    "vote_average": movie_data.get("vote_average"),
                    "poster_path": movie_data.get("poster_path"),
                    "metadata": metadata
                })
            
            return {
                "query": query,
                "count": len(processed_results),
                "results": processed_results
            }
        finally:
            loop.close()
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"TMDb search failed: {str(e)}"
        )


@router.post("/sync/tmdb")
async def sync_tmdb_movie(
    tmdb_id: int = Query(..., description="TMDb ID to sync"),
    db: Session = Depends(get_db)
):
    """
    Sync a specific movie from TMDb.
    
    - **tmdb_id**: TMDb ID of the movie to sync
    
    Returns sync result.
    """
    import asyncio
    from scripts.sync_tmdb import sync_movie_from_tmdb
    
    tmdb_api_key = os.getenv('TMDB_API_KEY')
    if not tmdb_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TMDb API key not configured"
        )
    
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            movie = loop.run_until_complete(sync_movie_from_tmdb(tmdb_id, db))
            if movie:
                db.commit()
                return {
                    "success": True,
                    "movie_id": movie.id,
                    "tmdb_id": movie.tmdb_id,
                    "title": movie.title,
                    "message": "Movie synced successfully"
                }
            else:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Movie with TMDb ID {tmdb_id} not found"
                )
        finally:
            loop.close()
    
    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Sync failed: {str(e)}"
        )


@router.get("/popular/trending")
async def get_trending_movies(
    limit: int = Query(10, ge=1, le=50, description="Number of trending movies"),
    days: int = Query(7, ge=1, le=30, description="Number of days to look back"),
    db: Session = Depends(get_db)
):
    """
    Get trending movies based on recent review activity.
    
    - **limit**: Number of trending movies
    - **days**: Number of days to look back
    
    Returns list of trending movies with review counts.
    """
    from datetime import datetime, timedelta
    
    # Calculate date threshold
    threshold_date = datetime.utcnow() - timedelta(days=days)
    
    # Get movies with most reviews in the specified period
    trending = db.query(
        Movie.id,
        Movie.title,
        Movie.release_date,
        func.count(Review.id).label('review_count'),
        func.avg(Review.rating).label('avg_rating')
    ).join(Review).filter(
        Review.created_at >= threshold_date,
        Review.moderation_status == "approved"
    ).group_by(Movie.id, Movie.title, Movie.release_date).order_by(
        desc('review_count')
    ).limit(limit).all()
    
    return {
        "period_days": days,
        "count": len(trending),
        "trending_movies": [
            {
                "movie_id": movie.id,
                "title": movie.title,
                "release_date": movie.release_date,
                "review_count": movie.review_count,
                "avg_rating": round(movie.avg_rating, 2) if movie.avg_rating else None
            }
            for movie in trending
        ]
    }
