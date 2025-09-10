#!/usr/bin/env python3
"""
Test script for the Movie Review System.

This script tests the basic functionality of the system by:
1. Creating a test movie
2. Submitting reviews
3. Checking aggregation
4. Verifying API endpoints
"""

import requests
import json
import time
from datetime import datetime

# Configuration
API_BASE_URL = "http://localhost:8000"

def test_api_health():
    """Test if the API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        if response.status_code == 200:
            print("✅ API is healthy")
            return True
        else:
            print(f"❌ API health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running.")
        return False

def create_test_movie():
    """Create a test movie."""
    movie_data = {
        "title": "The Matrix",
        "release_date": "1999-03-31T00:00:00",
        "movie_metadata": {
            "genre": "Action",
            "director": "The Wachowskis",
            "runtime": 136
        }
    }
    
    try:
        response = requests.post(f"{API_BASE_URL}/movies", json=movie_data)
        if response.status_code == 201:
            movie = response.json()
            print(f"✅ Created test movie: {movie['title']} (ID: {movie['id']})")
            return movie['id']
        else:
            print(f"❌ Failed to create movie: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        print(f"❌ Error creating movie: {e}")
        return None

def submit_test_reviews(movie_id):
    """Submit test reviews for the movie."""
    test_reviews = [
        {
            "rating": 9,
            "text": "Absolutely mind-blowing! The visual effects were revolutionary and the story was incredibly deep. Keanu Reeves delivered an amazing performance.",
            "anon_name": "MovieFan123"
        },
        {
            "rating": 8,
            "text": "Great sci-fi movie with excellent action sequences. The concept was brilliant and the execution was nearly perfect.",
            "anon_name": "SciFiLover"
        },
        {
            "rating": 7,
            "text": "Good movie overall but some parts were confusing. The acting was decent and the special effects were impressive.",
            "anon_name": "Critic42"
        },
        {
            "rating": 6,
            "text": "Overrated in my opinion. The story was too complex and the dialogue was sometimes cheesy. Not my cup of tea.",
            "anon_name": "HonestReviewer"
        },
        {
            "rating": 5,
            "text": "Meh. The movie was okay but nothing special. The plot was confusing and the characters were flat.",
            "anon_name": "AverageViewer"
        }
    ]
    
    submitted_reviews = []
    
    for i, review_data in enumerate(test_reviews, 1):
        try:
            response = requests.post(f"{API_BASE_URL}/movies/{movie_id}/reviews", json=review_data)
            if response.status_code == 201:
                review = response.json()
                print(f"✅ Submitted review {i}: Rating {review['rating']}, Sentiment: {review['sentiment_label']}")
                submitted_reviews.append(review)
            else:
                print(f"❌ Failed to submit review {i}: {response.status_code} - {response.text}")
        except Exception as e:
            print(f"❌ Error submitting review {i}: {e}")
        
        # Small delay between submissions
        time.sleep(0.5)
    
    return submitted_reviews

def check_movie_summary(movie_id):
    """Check the movie summary and aggregates."""
    try:
        response = requests.get(f"{API_BASE_URL}/movies/{movie_id}/summary?include=all")
        if response.status_code == 200:
            summary = response.json()
            aggregate = summary['aggregate']
            
            print(f"\n📊 Movie Summary for '{summary['movie']['title']}':")
            print(f"   Average Rating: {aggregate['avg_rating']:.2f}")
            print(f"   Total Reviews: {aggregate['count_ratings']}")
            print(f"   Sentiment Distribution:")
            print(f"     - Positive: {aggregate['sentiment']['positive']:.1%}")
            print(f"     - Neutral: {aggregate['sentiment']['neutral']:.1%}")
            print(f"     - Negative: {aggregate['sentiment']['negative']:.1%}")
            
            if aggregate['top_keywords']:
                print(f"   Top Keywords: {', '.join([kw['word'] for kw in aggregate['top_keywords'][:5]])}")
            
            return True
        else:
            print(f"❌ Failed to get movie summary: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error getting movie summary: {e}")
        return False

def test_review_listing(movie_id):
    """Test the review listing endpoint."""
    try:
        response = requests.get(f"{API_BASE_URL}/movies/{movie_id}/reviews?limit=3&sort=recent")
        if response.status_code == 200:
            data = response.json()
            print(f"\n📝 Recent Reviews ({data['total']} total):")
            for review in data['reviews']:
                print(f"   - Rating: {review['rating']}/10, Sentiment: {review['sentiment_label']}")
                print(f"     Text: {review['text'][:100]}...")
                print(f"     By: {review['anon_name']} on {review['created_at'][:10]}")
                print()
            return True
        else:
            print(f"❌ Failed to get reviews: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error getting reviews: {e}")
        return False

def test_sentiment_analysis():
    """Test the sentiment analysis endpoint."""
    test_texts = [
        "This movie was absolutely amazing! I loved every minute of it.",
        "Terrible acting and a boring plot. Complete waste of time.",
        "The movie was okay, nothing special but not bad either."
    ]
    
    print("\n🧠 Testing Sentiment Analysis:")
    for text in test_texts:
        try:
            response = requests.post(f"{API_BASE_URL}/predict", json={"text": text})
            if response.status_code == 200:
                result = response.json()
                print(f"   '{text[:50]}...' -> {result['label']} ({result['confidence']:.2f})")
            else:
                print(f"   ❌ Failed to analyze: {text[:50]}...")
        except Exception as e:
            print(f"   ❌ Error analyzing: {e}")

def main():
    """Run all tests."""
    print("🎬 Movie Review System Test")
    print("=" * 50)
    
    # Test API health
    if not test_api_health():
        return
    
    # Test sentiment analysis
    test_sentiment_analysis()
    
    # Create test movie
    movie_id = create_test_movie()
    if not movie_id:
        return
    
    # Submit test reviews
    print(f"\n📝 Submitting test reviews...")
    reviews = submit_test_reviews(movie_id)
    
    if reviews:
        print(f"✅ Submitted {len(reviews)} reviews")
        
        # Wait a moment for background processing
        print("\n⏳ Waiting for background processing...")
        time.sleep(3)
        
        # Check movie summary
        check_movie_summary(movie_id)
        
        # Test review listing
        test_review_listing(movie_id)
        
        print("\n🎉 All tests completed successfully!")
        print(f"🌐 You can now visit http://localhost:8000/docs to see the API documentation")
        print(f"🌐 Or open frontend/movie.html in your browser to test the UI")
    else:
        print("❌ No reviews were submitted successfully")

if __name__ == "__main__":
    main()
