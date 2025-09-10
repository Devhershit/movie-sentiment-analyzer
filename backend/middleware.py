"""
Middleware for Movie Sentiment Analysis API

Includes rate limiting, caching, and security middleware.
"""

import time
import json
import hashlib
from typing import Optional, Dict, Any
from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
import redis
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import logging

logger = logging.getLogger(__name__)

# Redis connection
redis_client = None

def get_redis_client():
    """Get Redis client instance."""
    global redis_client
    if redis_client is None:
        redis_url = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
        redis_client = redis.from_url(redis_url, decode_responses=True)
    return redis_client

# Rate limiter
limiter = Limiter(key_func=get_remote_address)

class CacheMiddleware(BaseHTTPMiddleware):
    """Redis-based caching middleware."""
    
    def __init__(self, app, cache_ttl: int = 3600):
        super().__init__(app)
        self.cache_ttl = cache_ttl
        self.redis = get_redis_client()
    
    async def dispatch(self, request: Request, call_next):
        # Only cache GET requests
        if request.method != "GET":
            response = await call_next(request)
            return response
        
        # Generate cache key
        cache_key = self._generate_cache_key(request)
        
        try:
            # Try to get from cache
            cached_response = self.redis.get(cache_key)
            if cached_response:
                logger.info(f"Cache hit for {request.url}")
                return JSONResponse(
                    content=json.loads(cached_response),
                    status_code=200
                )
        except Exception as e:
            logger.warning(f"Cache read error: {e}")
        
        # Process request
        response = await call_next(request)
        
        # Cache successful responses
        if response.status_code == 200:
            try:
                response_body = response.body
                self.redis.setex(
                    cache_key,
                    self.cache_ttl,
                    response_body.decode('utf-8')
                )
                logger.info(f"Cached response for {request.url}")
            except Exception as e:
                logger.warning(f"Cache write error: {e}")
        
        return response
    
    def _generate_cache_key(self, request: Request) -> str:
        """Generate cache key from request."""
        key_data = {
            "method": request.method,
            "url": str(request.url),
            "query_params": dict(request.query_params)
        }
        key_string = json.dumps(key_data, sort_keys=True)
        return f"cache:{hashlib.md5(key_string.encode()).hexdigest()}"

class SecurityMiddleware(BaseHTTPMiddleware):
    """Security middleware for common attacks."""
    
    async def dispatch(self, request: Request, call_next):
        # Add security headers
        response = await call_next(request)
        
        # Security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        
        return response

class LoggingMiddleware(BaseHTTPMiddleware):
    """Request logging middleware."""
    
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        # Log request
        logger.info(f"Request: {request.method} {request.url}")
        
        # Process request
        response = await call_next(request)
        
        # Log response
        process_time = time.time() - start_time
        logger.info(
            f"Response: {response.status_code} - "
            f"{request.method} {request.url} - "
            f"{process_time:.3f}s"
        )
        
        # Add timing header
        response.headers["X-Process-Time"] = str(process_time)
        
        return response

class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware."""
    
    def __init__(self, app, requests_per_minute: int = 60):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.redis = get_redis_client()
    
    async def dispatch(self, request: Request, call_next):
        # Get client IP
        client_ip = get_remote_address(request)
        
        # Check rate limit
        if not self._check_rate_limit(client_ip):
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Rate limit exceeded",
                    "detail": f"Maximum {self.requests_per_minute} requests per minute"
                }
            )
        
        response = await call_next(request)
        return response
    
    def _check_rate_limit(self, client_ip: str) -> bool:
        """Check if client is within rate limit."""
        try:
            key = f"rate_limit:{client_ip}"
            current_requests = self.redis.get(key)
            
            if current_requests is None:
                # First request
                self.redis.setex(key, 60, 1)  # 60 seconds TTL
                return True
            
            current_requests = int(current_requests)
            if current_requests >= self.requests_per_minute:
                return False
            
            # Increment counter
            self.redis.incr(key)
            return True
            
        except Exception as e:
            logger.warning(f"Rate limit check error: {e}")
            return True  # Allow request if Redis is down

# Import os for environment variables
import os
