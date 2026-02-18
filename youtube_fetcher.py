"""
YouTube Comment Fetcher Module.

Fetches comments from YouTube videos using the YouTube Data API v3.
Requires a valid API key set in .env file.
"""

import os
import re
from typing import List, Dict, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def extract_video_id(url: str) -> Optional[str]:
    """
    Extract video ID from various YouTube URL formats.
    
    Supported formats:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/embed/VIDEO_ID
    - https://www.youtube.com/v/VIDEO_ID
    
    Args:
        url: YouTube URL
        
    Returns:
        Video ID string or None if not found
    """
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/|youtube\.com\/v\/)([a-zA-Z0-9_-]{11})',
        r'(?:youtube\.com\/watch\?.*v=)([a-zA-Z0-9_-]{11})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    
    return None


def fetch_comments(
    video_id: str, 
    api_key: Optional[str] = None, 
    max_results: int = 50
) -> List[Dict]:
    """
    Fetch comments from a YouTube video.
    
    Args:
        video_id: YouTube video ID
        api_key: YouTube Data API key (uses env var if not provided)
        max_results: Maximum number of comments to fetch (max 100)
        
    Returns:
        List of comment dicts with keys: 
        - username: Author display name
        - comment_text: Comment content
        - like_count: Number of likes
        - published_at: Publish timestamp
        - profile_image: Author profile image URL
    """
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    
    # Get API key
    if api_key is None:
        api_key = os.getenv('YOUTUBE_API_KEY')
    
    if not api_key or api_key == 'your_youtube_api_key_here':
        raise ValueError(
            "YouTube API key not configured. "
            "Please set YOUTUBE_API_KEY in your .env file."
        )
    
    # Build YouTube API client
    youtube = build('youtube', 'v3', developerKey=api_key)
    
    comments = []
    next_page_token = None
    
    try:
        while len(comments) < max_results:
            # Fetch comment threads
            request = youtube.commentThreads().list(
                part='snippet',
                videoId=video_id,
                maxResults=min(100, max_results - len(comments)),
                pageToken=next_page_token,
                textFormat='plainText',
                order='relevance'
            )
            response = request.execute()
            
            # Extract comment data
            for item in response.get('items', []):
                snippet = item['snippet']['topLevelComment']['snippet']
                comments.append({
                    'username': snippet['authorDisplayName'],
                    'comment_text': snippet['textDisplay'],
                    'like_count': snippet.get('likeCount', 0),
                    'published_at': snippet['publishedAt'],
                    'profile_image': snippet.get('authorProfileImageUrl', '')
                })
            
            # Check for more pages
            next_page_token = response.get('nextPageToken')
            if not next_page_token:
                break
                
    except HttpError as e:
        if e.resp.status == 403:
            raise PermissionError(
                "API access denied. Check your API key and ensure "
                "YouTube Data API v3 is enabled in Google Cloud Console."
            )
        elif e.resp.status == 404:
            raise ValueError(f"Video not found: {video_id}")
        else:
            raise RuntimeError(f"YouTube API error: {e}")
    
    return comments


def get_video_info(video_id: str, api_key: Optional[str] = None) -> Dict:
    """
    Get basic info about a YouTube video.
    
    Args:
        video_id: YouTube video ID
        api_key: YouTube Data API key
        
    Returns:
        Dict with video title, channel, thumbnail, etc.
    """
    from googleapiclient.discovery import build
    
    if api_key is None:
        api_key = os.getenv('YOUTUBE_API_KEY')
    
    if not api_key or api_key == 'your_youtube_api_key_here':
        raise ValueError("YouTube API key not configured.")
    
    youtube = build('youtube', 'v3', developerKey=api_key)
    
    request = youtube.videos().list(
        part='snippet,statistics',
        id=video_id
    )
    response = request.execute()
    
    if not response.get('items'):
        raise ValueError(f"Video not found: {video_id}")
    
    video = response['items'][0]
    snippet = video['snippet']
    stats = video.get('statistics', {})
    
    return {
        'title': snippet['title'],
        'channel': snippet['channelTitle'],
        'description': snippet['description'][:200] + '...' if len(snippet['description']) > 200 else snippet['description'],
        'thumbnail': snippet['thumbnails'].get('high', {}).get('url', ''),
        'published_at': snippet['publishedAt'],
        'view_count': int(stats.get('viewCount', 0)),
        'like_count': int(stats.get('likeCount', 0)),
        'comment_count': int(stats.get('commentCount', 0))
    }


# Test function
if __name__ == "__main__":
    print("Testing YouTube Fetcher...")
    
    # Test URL parsing
    test_urls = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
    ]
    
    for url in test_urls:
        video_id = extract_video_id(url)
        print(f"URL: {url}")
        print(f"  Video ID: {video_id}")
    
    # Test comment fetching (requires API key)
    print("\nTesting API connection...")
    try:
        # Using the "Me at the zoo" video (first video on YouTube)
        test_video_id = "jNQXAC9IVRw"
        info = get_video_info(test_video_id)
        print(f"Video Found: {info['title']}")
        print(f"Channel: {info['channel']}")
        print("API Connection Successful! ✅")
    except Exception as e:
        print(f"API Connection Failed ❌: {e}")
