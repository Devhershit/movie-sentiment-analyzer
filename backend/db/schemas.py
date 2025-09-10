"""
Pydantic schemas for the Movie Review System API.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field, field_validator


# Request schemas
class ReviewCreateRequest(BaseModel):
    """Request schema for creating a review."""
    rating: int = Field(..., ge=1, le=10, description="Rating from 1 to 10")
    text: Optional[str] = Field(None, min_length=3, description="Review text (minimum 3 characters)")
    user_id: Optional[int] = Field(None, description="User ID (optional for anonymous reviews)")
    anon_name: Optional[str] = Field(None, max_length=100, description="Anonymous name (if no user_id)")

    @field_validator('text')
    @classmethod
    def validate_text_or_rating(cls, v, values):
        """Ensure either text or rating is provided."""
        if not v and not values.data.get('rating'):
            raise ValueError('Either text or rating must be provided')
        return v

    @field_validator('anon_name')
    @classmethod
    def validate_anon_name_without_user(cls, v, values):
        """Ensure anon_name is provided when user_id is not."""
        user_id = values.data.get('user_id')
        if not user_id and not v:
            raise ValueError('Either user_id or anon_name must be provided')
        return v


class MovieCreateRequest(BaseModel):
    """Request schema for creating a movie."""
    tmdb_id: Optional[int] = Field(None, description="TMDb ID")
    title: str = Field(..., min_length=1, max_length=255, description="Movie title")
    release_date: Optional[datetime] = Field(None, description="Release date")
    movie_metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class UserCreateRequest(BaseModel):
    """Request schema for creating a user."""
    username: Optional[str] = Field(None, max_length=50, description="Username")
    email: Optional[str] = Field(None, max_length=100, description="Email address")


# Response schemas
class ReviewResponse(BaseModel):
    """Response schema for a review."""
    id: int
    movie_id: int
    user_id: Optional[int]
    anon_name: Optional[str]
    rating: int
    text: Optional[str]
    sentiment_label: Optional[str]
    sentiment_score: Optional[float]
    model: Optional[str]
    keywords: Optional[List[str]]
    aspects: Optional[Dict[str, str]]
    moderation_status: str
    created_at: datetime

    class Config:
        from_attributes = True


class MovieResponse(BaseModel):
    """Response schema for a movie."""
    id: int
    tmdb_id: Optional[int]
    title: str
    release_date: Optional[datetime]
    movie_metadata: Optional[Dict[str, Any]]

    class Config:
        from_attributes = True


class UserResponse(BaseModel):
    """Response schema for a user."""
    id: int
    username: Optional[str]
    email: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class MovieAggregateResponse(BaseModel):
    """Response schema for movie aggregates."""
    movie_id: int
    avg_rating: Optional[float]
    count_ratings: int
    sentiment: Dict[str, float]  # {"positive": 0.72, "negative": 0.10, "neutral": 0.18}
    top_keywords: Optional[List[Dict[str, Any]]]  # [{"word": "acting", "count": 432}, ...]
    sentiment_trend: Optional[List[Dict[str, Any]]]  # [{"date": "2025-01-01", "pos": 40, "neg": 5}, ...]
    last_updated: Optional[datetime]

    class Config:
        from_attributes = True


class MovieSummaryResponse(BaseModel):
    """Response schema for movie summary page."""
    movie: MovieResponse
    aggregate: MovieAggregateResponse
    sample_reviews: List[ReviewResponse]


class ReviewListResponse(BaseModel):
    """Response schema for paginated review list."""
    reviews: List[ReviewResponse]
    total: int
    page: int
    limit: int
    total_pages: int


# Query parameter schemas
class ReviewQueryParams(BaseModel):
    """Query parameters for review listing."""
    limit: int = Field(20, ge=1, le=100, description="Number of reviews per page")
    page: int = Field(1, ge=1, description="Page number")
    sort: str = Field("recent", description="Sort order: recent, helpful, positive")
    sentiment: Optional[str] = Field(None, description="Filter by sentiment: pos, neg, neutral")
    min_rating: Optional[int] = Field(None, ge=1, le=10, description="Minimum rating filter")
    max_rating: Optional[int] = Field(None, ge=1, le=10, description="Maximum rating filter")


class MovieSummaryQueryParams(BaseModel):
    """Query parameters for movie summary."""
    include: Optional[str] = Field("all", description="What to include: all, reviews, trend, keywords")
