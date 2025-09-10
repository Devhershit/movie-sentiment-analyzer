"""
Aspect extraction and analysis for movie reviews.

Extracts aspects like acting, story, direction, music, etc. from review text
and determines sentiment for each aspect.
"""

import re
from typing import Dict, List, Tuple, Optional
from collections import defaultdict, Counter
import yake
from rake_nltk import Rake
from better_profanity import profanity

from .predict import predict_label


# Aspect keywords dictionary
ASPECT_KEYWORDS = {
    "acting": [
        "acting", "actor", "actress", "performance", "performances", "cast", "casting",
        "character", "characters", "role", "roles", "portrayal", "portrayed", "played",
        "delivery", "dialogue", "line", "lines", "scene", "scenes", "emotion", "emotional"
    ],
    "story": [
        "story", "plot", "storyline", "narrative", "script", "writing", "written",
        "storytelling", "tale", "tales", "ending", "endings", "beginning", "middle",
        "twist", "twists", "surprise", "surprises", "climax", "resolution", "pacing"
    ],
    "direction": [
        "direction", "director", "directed", "filmmaking", "film", "cinematography",
        "camera", "shot", "shots", "visual", "visually", "style", "stylistic",
        "editing", "cut", "cuts", "sequence", "sequences", "scene", "scenes"
    ],
    "music": [
        "music", "musical", "score", "soundtrack", "song", "songs", "sound", "audio",
        "melody", "melodies", "rhythm", "beat", "instrumental", "vocal", "vocals",
        "composer", "composed", "orchestra", "orchestral"
    ],
    "vfx": [
        "effects", "special effects", "vfx", "visual effects", "cgi", "animation",
        "animated", "graphics", "digital", "computer", "rendering", "rendered",
        "spectacle", "spectacular", "stunning", "impressive", "realistic"
    ],
    "production": [
        "production", "produced", "budget", "quality", "professional", "polished",
        "technical", "technically", "execution", "executed", "craft", "craftsmanship",
        "attention", "detail", "details", "care", "effort", "work", "works"
    ]
}

# Synonyms and variations
ASPECT_SYNONYMS = {
    "acting": ["performance", "performing", "actor", "actress"],
    "story": ["plot", "narrative", "script", "storyline"],
    "direction": ["directing", "filmmaking", "cinematography"],
    "music": ["score", "soundtrack", "audio"],
    "vfx": ["effects", "special effects", "visual effects"],
    "production": ["producing", "production value", "quality"]
}


def extract_keywords_yake(text: str, max_keywords: int = 10) -> List[str]:
    """
    Extract keywords using YAKE algorithm.
    
    Args:
        text: Input text
        max_keywords: Maximum number of keywords to extract
        
    Returns:
        List of extracted keywords
    """
    try:
        # Initialize YAKE
        kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=3,  # n-gram size
            dedupLim=0.7,  # deduplication threshold
            top=max_keywords,
            features=None
        )
        
        # Extract keywords
        keywords = kw_extractor.extract_keywords(text)
        
        # Return just the keywords (without scores)
        return [kw[1] for kw in keywords]
    
    except Exception as e:
        print(f"YAKE extraction failed: {e}")
        return []


def extract_keywords_rake(text: str, max_keywords: int = 10) -> List[str]:
    """
    Extract keywords using RAKE algorithm.
    
    Args:
        text: Input text
        max_keywords: Maximum number of keywords to extract
        
    Returns:
        List of extracted keywords
    """
    try:
        # Initialize RAKE
        r = Rake()
        
        # Extract keywords
        r.extract_keywords_from_text(text)
        
        # Get ranked phrases
        ranked_phrases = r.get_ranked_phrases()
        
        # Return top keywords
        return ranked_phrases[:max_keywords]
    
    except Exception as e:
        print(f"RAKE extraction failed: {e}")
        return []


def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    """
    Extract keywords using the best available method.
    
    Args:
        text: Input text
        max_keywords: Maximum number of keywords to extract
        
    Returns:
        List of extracted keywords
    """
    if not text or len(text.strip()) < 10:
        return []
    
    # Try YAKE first, fallback to RAKE
    keywords = extract_keywords_yake(text, max_keywords)
    if not keywords:
        keywords = extract_keywords_rake(text, max_keywords)
    
    # Clean and filter keywords
    cleaned_keywords = []
    for kw in keywords:
        # Ensure kw is a string
        if not isinstance(kw, str):
            kw = str(kw)
        # Clean keyword
        clean_kw = re.sub(r'[^\w\s]', '', kw.lower().strip())
        if len(clean_kw) > 2 and clean_kw not in cleaned_keywords:
            cleaned_keywords.append(clean_kw)
    
    return cleaned_keywords[:max_keywords]


def extract_aspects(text: str) -> Dict[str, str]:
    """
    Extract aspects and their sentiment from review text.
    
    Args:
        text: Review text
        
    Returns:
        Dictionary mapping aspect names to sentiment labels
    """
    if not text:
        return {}
    
    text_lower = text.lower()
    aspects = {}
    
    # Check each aspect category
    for aspect_name, keywords in ASPECT_KEYWORDS.items():
        # Find sentences containing aspect keywords
        aspect_sentences = []
        
        for keyword in keywords:
            # Simple keyword matching
            if keyword in text_lower:
                # Extract sentence containing the keyword
                sentences = re.split(r'[.!?]+', text)
                for sentence in sentences:
                    if keyword in sentence.lower():
                        aspect_sentences.append(sentence.strip())
        
        # If we found sentences for this aspect, analyze sentiment
        if aspect_sentences:
            # Combine sentences for this aspect
            aspect_text = ' '.join(aspect_sentences)
            
            try:
                # Get sentiment for this aspect
                sentiment_result = predict_label(aspect_text)
                aspects[aspect_name] = sentiment_result['label']
            except Exception as e:
                print(f"Sentiment analysis failed for aspect {aspect_name}: {e}")
                aspects[aspect_name] = "neutral"
    
    return aspects


def check_profanity(text: str) -> Tuple[bool, List[str]]:
    """
    Check for profanity in text.
    
    Args:
        text: Text to check
        
    Returns:
        Tuple of (has_profanity, profane_words)
    """
    try:
        # Load profanity filter
        profanity.load_censor_words()
        
        # Check for profanity
        has_profanity = profanity.contains_profanity(text)
        
        # Get profane words
        profane_words = []
        if has_profanity:
            words = text.split()
            for word in words:
                if profanity.contains_profanity(word):
                    profane_words.append(word)
        
        return has_profanity, profane_words
    
    except Exception as e:
        print(f"Profanity check failed: {e}")
        return False, []


def analyze_review_content(text: str) -> Dict[str, any]:
    """
    Comprehensive analysis of review content.
    
    Args:
        text: Review text
        
    Returns:
        Dictionary with analysis results
    """
    if not text or len(text.strip()) < 3:
        return {
            "keywords": [],
            "aspects": {},
            "has_profanity": False,
            "profane_words": [],
            "moderation_status": "approved"
        }
    
    # Extract keywords
    keywords = extract_keywords(text, max_keywords=10)
    
    # Extract aspects
    aspects = extract_aspects(text)
    
    # Check profanity
    has_profanity, profane_words = check_profanity(text)
    
    # Determine moderation status
    moderation_status = "flagged" if has_profanity else "approved"
    
    return {
        "keywords": keywords,
        "aspects": aspects,
        "has_profanity": has_profanity,
        "profane_words": profane_words,
        "moderation_status": moderation_status
    }


# Test the module when run directly
if __name__ == "__main__":
    # Test aspect extraction
    test_review = """
    The acting in this movie was absolutely fantastic! The lead actor delivered 
    an incredible performance that really brought the character to life. However, 
    the story was quite weak and the plot had several holes. The direction was 
    decent but nothing special. The music was beautiful and really enhanced the 
    emotional scenes. The visual effects were stunning and very realistic.
    """
    
    print("🎬 Testing Aspect Extraction")
    print("=" * 40)
    
    result = analyze_review_content(test_review)
    
    print(f"Keywords: {result['keywords']}")
    print(f"Aspects: {result['aspects']}")
    print(f"Has profanity: {result['has_profanity']}")
    print(f"Moderation status: {result['moderation_status']}")
