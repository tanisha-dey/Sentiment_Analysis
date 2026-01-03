"""
Policy-focused web scrapers for Bangalore sentiment analysis
Collects policy debates, images, and public reactions
"""
import requests
import json
import time
import re
from typing import List, Dict, Optional
from datetime import datetime
import random
from urllib.parse import quote

class RedditJSONScraper:
    """
    Scrape Reddit using JSON API (no authentication required)
    Focused on policy discussions
    """
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.base_url = 'https://www.reddit.com'
    
    def search_policy_keywords(self, query: str, subreddit: str = 'bangalore', 
                               limit: int = 100) -> List[Dict]:
        """
        Search r/bangalore for policy keywords using JSON API
        Example: https://www.reddit.com/r/bangalore/search.json?q=BBMP&restrict_sr=1&sort=new
        """
        posts = []
        
        # Encode query for URL
        encoded_query = quote(query)
        url = f'{self.base_url}/r/{subreddit}/search.json?q={encoded_query}&restrict_sr=1&sort=new&limit={limit}'
        
        try:
            print(f"Searching r/{subreddit} for: {query}")
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            if 'data' in data and 'children' in data['data']:
                for post in data['data']['children']:
                    post_data = post['data']
                    
                    # Extract all relevant fields
                    post_info = {
                        'text': post_data.get('title', ''),
                        'selftext': post_data.get('selftext', ''),
                        'full_text': f"{post_data.get('title', '')}. {post_data.get('selftext', '')}",
                        'author': post_data.get('author', 'unknown'),
                        'score': post_data.get('score', 0),
                        'upvote_ratio': post_data.get('upvote_ratio', 0),
                        'num_comments': post_data.get('num_comments', 0),
                        'created_utc': post_data.get('created_utc', None),
                        'url': post_data.get('url', ''),
                        'permalink': f"{self.base_url}{post_data.get('permalink', '')}",
                        'is_image': post_data.get('post_hint', '') == 'image',
                        'image_url': post_data.get('url', '') if post_data.get('post_hint', '') == 'image' else None,
                        'source': f'reddit_r_{subreddit}',
                        'query': query,
                        'platform': 'reddit',
                        'engagement': post_data.get('score', 0) + post_data.get('num_comments', 0) * 2
                    }
                    
                    # Convert timestamp
                    if post_info['created_utc']:
                        post_info['timestamp'] = datetime.fromtimestamp(post_info['created_utc']).isoformat()
                    else:
                        post_info['timestamp'] = datetime.now().isoformat()
                    
                    posts.append(post_info)
            
            print(f"  ✓ Found {len(posts)} posts for '{query}'")
            time.sleep(random.uniform(2, 4))  # Rate limiting
            
        except Exception as e:
            print(f"  ✗ Error searching for '{query}': {e}")
        
        return posts
    
    def get_post_comments(self, post_permalink: str, limit: int = 50) -> List[Dict]:
        """
        Get comments for a specific post (for deeper sentiment analysis)
        """
        comments = []
        
        try:
            url = f"{self.base_url}{post_permalink}.json?limit={limit}"
            response = requests.get(url, headers=self.headers, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            # Comments are in the second element of the response
            if len(data) > 1 and 'data' in data[1] and 'children' in data[1]['data']:
                for comment in data[1]['data']['children']:
                    if comment['kind'] == 't1':  # It's a comment
                        comment_data = comment['data']
                        comments.append({
                            'text': comment_data.get('body', ''),
                            'score': comment_data.get('score', 0),
                            'author': comment_data.get('author', 'unknown'),
                            'created_utc': comment_data.get('created_utc', None)
                        })
            
            time.sleep(random.uniform(1, 2))
            
        except Exception as e:
            print(f"Error getting comments: {e}")
        
        return comments


class BlueskyAPIScraper:
    """
    Scrape Bluesky using their free API
    Perfect for real-time civic sentiment
    """
    
    def __init__(self):
        self.base_url = 'https://public.api.bsky.app'
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
    
    def search_posts(self, query: str, limit: int = 50) -> List[Dict]:
        """
        Search Bluesky posts (completely free API)
        """
        posts = []
        
        try:
            url = f'{self.base_url}/xrpc/app.bsky.feed.searchPosts'
            params = {
                'q': query,
                'limit': limit
            }
            
            print(f"Searching Bluesky for: {query}")
            response = requests.get(url, headers=self.headers, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            if 'posts' in data:
                for post in data['posts']:
                    post_info = {
                        'text': post.get('record', {}).get('text', ''),
                        'author': post.get('author', {}).get('handle', 'unknown'),
                        'likes': post.get('likeCount', 0),
                        'reposts': post.get('repostCount', 0),
                        'replies': post.get('replyCount', 0),
                        'timestamp': post.get('record', {}).get('createdAt', datetime.now().isoformat()),
                        'source': 'bluesky',
                        'query': query,
                        'platform': 'bluesky',
                        'engagement': post.get('likeCount', 0) + post.get('repostCount', 0) * 2
                    }
                    posts.append(post_info)
            
            print(f"  ✓ Found {len(posts)} Bluesky posts")
            time.sleep(random.uniform(1, 2))
            
        except Exception as e:
            print(f"  ✗ Error searching Bluesky: {e}")
        
        return posts


class MastodonScraper:
    """
    Scrape Mastodon India instance (india.social)
    """
    
    def __init__(self):
        self.instance = 'https://india.social'
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
    
    def search_hashtag(self, hashtag: str, limit: int = 40) -> List[Dict]:
        """
        Search Mastodon by hashtag (no API key required for public posts)
        """
        posts = []
        
        try:
            # Remove # if present
            hashtag = hashtag.lstrip('#')
            
            url = f'{self.instance}/api/v1/timelines/tag/{hashtag}'
            params = {'limit': limit}
            
            print(f"Searching Mastodon for: #{hashtag}")
            response = requests.get(url, headers=self.headers, params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            for post in data:
                post_info = {
                    'text': post.get('content', ''),
                    'author': post.get('account', {}).get('username', 'unknown'),
                    'favourites': post.get('favourites_count', 0),
                    'reblogs': post.get('reblogs_count', 0),
                    'replies': post.get('replies_count', 0),
                    'timestamp': post.get('created_at', datetime.now().isoformat()),
                    'source': 'mastodon',
                    'query': hashtag,
                    'platform': 'mastodon',
                    'engagement': post.get('favourites_count', 0) + post.get('reblogs_count', 0)
                }
                posts.append(post_info)
            
            print(f"  ✓ Found {len(posts)} Mastodon posts")
            time.sleep(random.uniform(1, 2))
            
        except Exception as e:
            print(f"  ✗ Error searching Mastodon: {e}")
        
        return posts


class LocalNewsCommentScraper:
    """
    Scrape comments from local news social media pages
    Note: For Facebook/YouTube, you may need to use browser automation
    This is a basic implementation
    """
    
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
    
    def scrape_news_headlines(self, news_sources: List[str]) -> List[Dict]:
        """
        Scrape news headlines related to Bangalore policies
        """
        articles = []
        
        # Basic news scraping from RSS feeds or direct pages
        news_urls = {
            'Deccan Herald': 'https://www.deccanherald.com/bangalore',
            'The Hindu': 'https://www.thehindu.com/news/cities/bangalore/',
            'Bangalore Mirror': 'https://bangaloremirror.indiatimes.com/'
        }
        
        for source, url in news_urls.items():
            try:
                print(f"Scraping {source}...")
                # This is a placeholder - actual implementation would parse the page
                # For production, consider using newspaper3k or similar library
                print(f"  ℹ Note: {source} requires manual setup or API access")
                time.sleep(1)
                
            except Exception as e:
                print(f"  ✗ Error scraping {source}: {e}")
        
        return articles


class IIScDatasetLoader:
    """
    Load the UVH-26 dataset from IISc (via Hugging Face)
    Contains 26,000+ infrastructure images
    """
    
    def __init__(self):
        self.dataset_id = 'AIM-IISc/UVH-26'
    
    def load_dataset_metadata(self) -> Dict:
        """
        Load metadata about the UVH-26 dataset
        """
        try:
            from datasets import load_dataset_builder
            
            print("Loading UVH-26 dataset information...")
            ds_builder = load_dataset_builder(self.dataset_id)
            
            info = {
                'name': 'UVH-26',
                'description': ds_builder.info.description,
                'features': str(ds_builder.info.features),
                'total_images': 'Approximately 26,000+',
                'source': 'IISc Bangalore',
                'categories': ['Traffic', 'Infrastructure', 'Urban scenes']
            }
            
            print("  ✓ UVH-26 dataset metadata loaded")
            return info
            
        except Exception as e:
            print(f"  ℹ Note: Install 'datasets' library to load UVH-26: pip install datasets")
            print(f"  Error: {e}")
            return {}
    
    def download_sample_images(self, num_samples: int = 100) -> List[Dict]:
        """
        Download sample images from UVH-26
        """
        try:
            from datasets import load_dataset
            import os
            
            print(f"Downloading {num_samples} sample images from UVH-26...")
            
            # Load dataset
            dataset = load_dataset(self.dataset_id, split=f'train[:{num_samples}]')
            
            images = []
            for idx, item in enumerate(dataset):
                images.append({
                    'image': item.get('image'),
                    'metadata': item,
                    'index': idx,
                    'source': 'UVH-26',
                    'location': 'Bangalore (Infrastructure)'
                })
            
            print(f"  ✓ Downloaded {len(images)} images")
            return images
            
        except Exception as e:
            print(f"  ℹ Install datasets library: pip install datasets")
            print(f"  Error: {e}")
            return []