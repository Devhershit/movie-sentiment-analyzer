"""
SQLAlchemy models for the Movie Review System.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from sqlalchemy import Column, Integer, String, Text, Float, DateTime, ForeignKey, JSON, Enum, CheckConstraint
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
import enum

from .database import Base


class SentimentLabel(str, enum.Enum):
    """Sentiment label enumeration."""
    POSITIVE = "pos"
    NEGATIVE = "neg"
    NEUTRAL = "neutral"


class ModerationStatus(str, enum.Enum):
    """Moderation status enumeration."""
    APPROVED = "approved"
    PENDING = "pending"
    FLAGGED = "flagged"


class Movie(Base):
    """Movie model."""
    __tablename__ = "movies"

    id = Column(Integer, primary_key=True, index=True)
    tmdb_id = Column(Integer, unique=True, index=True, nullable=True)
    title = Column(String(255), nullable=False, index=True)
    release_date = Column(DateTime, nullable=True)
    movie_metadata = Column(JSON, nullable=True)  # Store additional movie metadata
    
    # Relationships
    reviews = relationship("Review", back_populates="movie", cascade="all, delete-orphan")
    aggregate = relationship("MovieAggregate", back_populates="movie", uselist=False, cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Movie(id={self.id}, title='{self.title}')>"


class User(Base):
    """User model (minimal for now)."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=True)
    email = Column(String(100), unique=True, index=True, nullable=True)
    created_at = Column(DateTime, default=func.now())

    # Relationships
    reviews = relationship("Review", back_populates="user")

    def __repr__(self):
        return f"<User(id={self.id}, username='{self.username}')>"


class Review(Base):
    """Review model."""
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, index=True)
    movie_id = Column(Integer, ForeignKey("movies.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    anon_name = Column(String(100), nullable=True)  # For anonymous reviews
    
    # Review content
    rating = Column(Integer, nullable=False)
    text = Column(Text, nullable=True)
    
    # Sentiment analysis results
    sentiment_label = Column(Enum(SentimentLabel), nullable=True, index=True)
    sentiment_score = Column(Float, nullable=True)
    model = Column(String(50), nullable=True)  # "ml", "vader", "distilbert"
    
    # Extracted features
    keywords = Column(JSON, nullable=True)  # List of extracted keywords
    aspects = Column(JSON, nullable=True)  # {"acting": "pos", "story": "neg", ...}
    
    # Moderation
    moderation_status = Column(Enum(ModerationStatus), default=ModerationStatus.APPROVED, index=True)
    
    # Timestamps
    created_at = Column(DateTime, default=func.now(), index=True)

    # Relationships
    movie = relationship("Movie", back_populates="reviews")
    user = relationship("User", back_populates="reviews")

    # Constraints
    __table_args__ = (
        CheckConstraint('rating >= 1 AND rating <= 10', name='check_rating_range'),
        CheckConstraint('sentiment_score >= 0 AND sentiment_score <= 1', name='check_sentiment_score_range'),
    )

    def __repr__(self):
        return f"<Review(id={self.id}, movie_id={self.movie_id}, rating={self.rating})>"


class MovieAggregate(Base):
    """Movie aggregation model for cached statistics."""
    __tablename__ = "movie_aggregates"

    id = Column(Integer, primary_key=True, index=True)
    movie_id = Column(Integer, ForeignKey("movies.id"), nullable=False, unique=True, index=True)
    
    # Rating statistics
    avg_rating = Column(Float, nullable=True)
    count_ratings = Column(Integer, default=0)
    
    # Sentiment distribution
    pos_count = Column(Integer, default=0)
    neg_count = Column(Integer, default=0)
    neutral_count = Column(Integer, default=0)
    
    # Extracted insights
    top_keywords = Column(JSON, nullable=True)  # [{"word": "acting", "count": 432}, ...]
    sentiment_trend = Column(JSON, nullable=True)  # [{"date": "2025-01-01", "pos": 40, "neg": 5}, ...]
    
    # Timestamps
    last_updated = Column(DateTime, default=func.now(), onupdate=func.now())

    # Relationships
    movie = relationship("Movie", back_populates="aggregate")

    def __repr__(self):
        return f"<MovieAggregate(movie_id={self.movie_id}, avg_rating={self.avg_rating})>"

    @property
    def sentiment_distribution(self) -> Dict[str, float]:
        """Calculate sentiment distribution as percentages."""
        total = self.pos_count + self.neg_count + self.neutral_count
        if total == 0:
            return {"positive": 0.0, "negative": 0.0, "neutral": 0.0}
        
        return {
            "positive": round(self.pos_count / total, 3),
            "negative": round(self.neg_count / total, 3),
            "neutral": round(self.neutral_count / total, 3)
        }
