#!/usr/bin/env python3
"""
TMDb synchronization script for Movie Sentiment App.

Fetches movie metadata from The Movie Database (TMDb) and syncs with local database.
Supports both one-time sync and periodic updates via Celery Beat.
"""

import os
import sys
import asyncio
import aiohttp
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent / "backend"))

from sqlalchemy.orm import sessionmaker
from sqlalchemy import func, desc
from db.database import engine
from db.models import Movie, MovieAggregate

# TMDb API configuration
TMDB_API_KEY = os.getenv('TMDB_API_KEY')
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p"

# Database session
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class TMDbClient:
    """TMDb API client for fetching movie data."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = TMDB_BASE_URL
        self.image_base_url = TMDB_IMAGE_BASE_URL
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def _make_request(self, endpoint: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Make a request to TMDb API."""
        if not self.session:
            raise RuntimeError("Client not initialized. Use async context manager.")
        
        url = f"{self.base_url}{endpoint}"
        params = params or {}
        params['api_key'] = self.api_key
        
        async with self.session.get(url, params=params) as response:
            if response.status == 200:
                return await response.json()
            elif response.status == 429:
                # Rate limit hit, wait and retry
                await asyncio.sleep(1)
                return await self._make_request(endpoint, params)
            else:
                response.raise_for_status()
    
    async def search_movies(self, query: str, page: int = 1) -> Dict[str, Any]:
        """Search for movies by title."""
        return await self._make_request("/search/movie", {
            "query": query,
            "page": page,
            "include_adult": False
        })
    
    async def get_movie_details(self, tmdb_id: int) -> Dict[str, Any]:
        """Get detailed movie information."""
        return await self._make_request(f"/movie/{tmdb_id}")
    
    async def get_popular_movies(self, page: int = 1) -> Dict[str, Any]:
        """Get popular movies."""
        return await self._make_request("/movie/popular", {"page": page})
    
    async def get_now_playing(self, page: int = 1) -> Dict[str, Any]:
        """Get movies currently playing in theaters."""
        return await self._make_request("/movie/now_playing", {"page": page})
    
    async def get_upcoming(self, page: int = 1) -> Dict[str, Any]:
        """Get upcoming movies."""
        return await self._make_request("/movie/upcoming", {"page": page})
    
    def build_image_url(self, path: str, size: str = "w500") -> str:
        """Build full image URL from TMDb path."""
        if not path:
            return None
        return f"{self.image_base_url}/{size}{path}"


def extract_movie_metadata(tmdb_data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract relevant metadata from TMDb response."""
    return {
        "tmdb_id": tmdb_data.get("id"),
        "title": tmdb_data.get("title"),
        "original_title": tmdb_data.get("original_title"),
        "overview": tmdb_data.get("overview"),
        "release_date": tmdb_data.get("release_date"),
        "adult": tmdb_data.get("adult", False),
        "vote_average": tmdb_data.get("vote_average"),
        "vote_count": tmdb_data.get("vote_count"),
        "popularity": tmdb_data.get("popularity"),
        "poster_path": tmdb_data.get("poster_path"),
        "backdrop_path": tmdb_data.get("backdrop_path"),
        "original_language": tmdb_data.get("original_language"),
        "genre_ids": tmdb_data.get("genre_ids", []),
        "video": tmdb_data.get("video", False),
        "images": {
            "poster_url": TMDbClient(None).build_image_url(tmdb_data.get("poster_path")),
            "backdrop_url": TMDbClient(None).build_image_url(tmdb_data.get("backdrop_path")),
            "poster_small": TMDbClient(None).build_image_url(tmdb_data.get("poster_path"), "w200"),
            "backdrop_small": TMDbClient(None).build_image_url(tmdb_data.get("backdrop_path"), "w300")
        },
        "last_synced": datetime.utcnow().isoformat()
    }


async def sync_movie_from_tmdb(tmdb_id: int, db_session) -> Optional[Movie]:
    """Sync a single movie from TMDb."""
    if not TMDB_API_KEY:
        print("Warning: TMDB_API_KEY not set, skipping TMDb sync")
        return None
    
    async with TMDbClient(TMDB_API_KEY) as client:
        try:
            # Get movie details from TMDb
            tmdb_data = await client.get_movie_details(tmdb_id)
            
            # Extract metadata
            metadata = extract_movie_metadata(tmdb_data)
            
            # Check if movie already exists
            existing_movie = db_session.query(Movie).filter(
                Movie.tmdb_id == tmdb_id
            ).first()
            
            if existing_movie:
                # Update existing movie
                existing_movie.movie_metadata = metadata
                existing_movie.title = tmdb_data.get("title", existing_movie.title)
                if tmdb_data.get("release_date"):
                    existing_movie.release_date = datetime.fromisoformat(tmdb_data["release_date"])
                print(f"Updated movie: {existing_movie.title}")
                return existing_movie
            else:
                # Create new movie
                movie = Movie(
                    tmdb_id=tmdb_id,
                    title=tmdb_data.get("title"),
                    release_date=datetime.fromisoformat(tmdb_data["release_date"]) if tmdb_data.get("release_date") else None,
                    movie_metadata=metadata
                )
                db_session.add(movie)
                print(f"Created movie: {movie.title}")
                return movie
                
        except Exception as e:
            print(f"Error syncing movie {tmdb_id}: {e}")
            return None


async def sync_popular_movies(limit: int = 50) -> Dict[str, Any]:
    """Sync popular movies from TMDb."""
    if not TMDB_API_KEY:
        return {"error": "TMDB_API_KEY not set"}
    
    db = SessionLocal()
    results = {"created": 0, "updated": 0, "errors": 0}
    
    try:
        async with TMDbClient(TMDB_API_KEY) as client:
            # Get popular movies
            popular_data = await client.get_popular_movies()
            movies = popular_data.get("results", [])[:limit]
            
            for movie_data in movies:
                tmdb_id = movie_data.get("id")
                if not tmdb_id:
                    continue
                
                try:
                    movie = await sync_movie_from_tmdb(tmdb_id, db)
                    if movie:
                        if movie.id:  # Existing movie
                            results["updated"] += 1
                        else:  # New movie
                            results["created"] += 1
                    else:
                        results["errors"] += 1
                except Exception as e:
                    print(f"Error processing movie {tmdb_id}: {e}")
                    results["errors"] += 1
            
            db.commit()
            
    except Exception as e:
        db.rollback()
        print(f"Error in sync_popular_movies: {e}")
        results["error"] = str(e)
    
    finally:
        db.close()
    
    return results


async def sync_now_playing(limit: int = 20) -> Dict[str, Any]:
    """Sync currently playing movies from TMDb."""
    if not TMDB_API_KEY:
        return {"error": "TMDB_API_KEY not set"}
    
    db = SessionLocal()
    results = {"created": 0, "updated": 0, "errors": 0}
    
    try:
        async with TMDbClient(TMDB_API_KEY) as client:
            # Get now playing movies
            now_playing_data = await client.get_now_playing()
            movies = now_playing_data.get("results", [])[:limit]
            
            for movie_data in movies:
                tmdb_id = movie_data.get("id")
                if not tmdb_id:
                    continue
                
                try:
                    movie = await sync_movie_from_tmdb(tmdb_id, db)
                    if movie:
                        if movie.id:  # Existing movie
                            results["updated"] += 1
                        else:  # New movie
                            results["created"] += 1
                    else:
                        results["errors"] += 1
                except Exception as e:
                    print(f"Error processing movie {tmdb_id}: {e}")
                    results["errors"] += 1
            
            db.commit()
            
    except Exception as e:
        db.rollback()
        print(f"Error in sync_now_playing: {e}")
        results["error"] = str(e)
    
    finally:
        db.close()
    
    return results


async def search_and_sync_movie(title: str) -> Dict[str, Any]:
    """Search for a movie by title and sync it."""
    if not TMDB_API_KEY:
        return {"error": "TMDB_API_KEY not set"}
    
    db = SessionLocal()
    
    try:
        async with TMDbClient(TMDB_API_KEY) as client:
            # Search for movie
            search_data = await client.search_movies(title)
            movies = search_data.get("results", [])
            
            if not movies:
                return {"error": f"No movies found for '{title}'"}
            
            # Get the first result
            movie_data = movies[0]
            tmdb_id = movie_data.get("id")
            
            if not tmdb_id:
                return {"error": "No valid TMDb ID found"}
            
            # Sync the movie
            movie = await sync_movie_from_tmdb(tmdb_id, db)
            
            if movie:
                db.commit()
                return {
                    "success": True,
                    "movie_id": movie.id,
                    "tmdb_id": movie.tmdb_id,
                    "title": movie.title
                }
            else:
                return {"error": "Failed to sync movie"}
                
    except Exception as e:
        db.rollback()
        return {"error": f"Search and sync failed: {e}"}
    
    finally:
        db.close()


def update_movie_metadata(movie_id: int) -> Dict[str, Any]:
    """Update metadata for an existing movie."""
    if not TMDB_API_KEY:
        return {"error": "TMDB_API_KEY not set"}
    
    db = SessionLocal()
    
    try:
        movie = db.query(Movie).filter(Movie.id == movie_id).first()
        if not movie:
            return {"error": f"Movie {movie_id} not found"}
        
        if not movie.tmdb_id:
            return {"error": f"Movie {movie_id} has no TMDb ID"}
        
        # Run async sync
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            updated_movie = loop.run_until_complete(sync_movie_from_tmdb(movie.tmdb_id, db))
            if updated_movie:
                db.commit()
                return {
                    "success": True,
                    "movie_id": movie_id,
                    "title": updated_movie.title,
                    "last_synced": updated_movie.movie_metadata.get("last_synced")
                }
            else:
                return {"error": "Failed to update movie metadata"}
        finally:
            loop.close()
            
    except Exception as e:
        db.rollback()
        return {"error": f"Update failed: {e}"}
    
    finally:
        db.close()


async def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Sync movies from TMDb")
    parser.add_argument("--popular", type=int, help="Sync N popular movies")
    parser.add_argument("--now-playing", type=int, help="Sync N now playing movies")
    parser.add_argument("--search", type=str, help="Search and sync movie by title")
    parser.add_argument("--update", type=int, help="Update metadata for movie ID")
    parser.add_argument("--all", action="store_true", help="Sync popular + now playing")
    
    args = parser.parse_args()
    
    if not TMDB_API_KEY:
        print("Error: TMDB_API_KEY environment variable not set")
        print("Get your API key from: https://www.themoviedb.org/settings/api")
        sys.exit(1)
    
    if args.popular:
        print(f"Syncing {args.popular} popular movies...")
        result = await sync_popular_movies(args.popular)
        print(f"Result: {result}")
    
    elif args.now_playing:
        print(f"Syncing {args.now_playing} now playing movies...")
        result = await sync_now_playing(args.now_playing)
        print(f"Result: {result}")
    
    elif args.search:
        print(f"Searching for '{args.search}'...")
        result = await search_and_sync_movie(args.search)
        print(f"Result: {result}")
    
    elif args.update:
        print(f"Updating movie {args.update}...")
        result = update_movie_metadata(args.update)
        print(f"Result: {result}")
    
    elif args.all:
        print("Syncing popular and now playing movies...")
        popular_result = await sync_popular_movies(50)
        now_playing_result = await sync_now_playing(20)
        print(f"Popular: {popular_result}")
        print(f"Now Playing: {now_playing_result}")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    asyncio.run(main())
