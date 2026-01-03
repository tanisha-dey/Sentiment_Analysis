"""
Policy-focused data collection pipeline for Bangalore sentiment analysis
Focuses on infrastructure, water, and urban planning policies
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from datetime import datetime
import json
from typing import List, Dict
from scrapers.web_scrapers import (
    RedditJSONScraper, 
    BlueskyAPIScraper, 
    MastodonScraper,
    IIScDatasetLoader
)
from utils.geo_utils import GeoMatcher
import config

class PolicyDataPipeline:
    """
    Main pipeline for collecting policy-focused Bangalore sentiment data
    """
    
    def __init__(self):
        self.reddit_scraper = RedditJSONScraper()
        self.bluesky_scraper = BlueskyAPIScraper()
        self.mastodon_scraper = MastodonScraper()
        self.iisc_loader = IIScDatasetLoader()
        self.geo_matcher = GeoMatcher()
        
        # Create output directories
        os.makedirs(config.DATA_DIR, exist_ok=True)
        os.makedirs(config.IMAGES_DIR, exist_ok=True)
        os.makedirs(config.LOGS_DIR, exist_ok=True)
    
    def collect_reddit_policy_data(self) -> List[Dict]:
        """
        Collect policy-focused data from Reddit using JSON API
        """
        print("\n" + "="*70)
        print("COLLECTING REDDIT POLICY DISCUSSIONS")
        print("="*70)
        
        all_posts = []
        
        # Search for each policy keyword
        for query in config.REDDIT_POLICY_QUERIES:
            posts = self.reddit_scraper.search_policy_keywords(
                query=query,
                subreddit='bangalore',
                limit=config.MAX_POSTS_PER_QUERY
            )
            all_posts.extend(posts)
        
        # Also search in r/india for Bangalore-specific policy posts
        bangalore_india_queries = ['Bangalore BBMP', 'Bengaluru water', 'Bangalore metro']
        for query in bangalore_india_queries:
            posts = self.reddit_scraper.search_policy_keywords(
                query=query,
                subreddit='india',
                limit=50
            )
            all_posts.extend(posts)
        
        # Remove duplicates based on permalink
        unique_posts = {}
        for post in all_posts:
            permalink = post.get('permalink', '')
            if permalink and permalink not in unique_posts:
                unique_posts[permalink] = post
        
        all_posts = list(unique_posts.values())
        
        print(f"\n✓ Total unique Reddit posts collected: {len(all_posts)}")
        
        # Categorize by policy type
        policy_counts = self._categorize_by_policy(all_posts)
        print("\nPosts by policy category:")
        for category, count in policy_counts.items():
            print(f"  {category}: {count}")
        
        return all_posts
    
    def _categorize_by_policy(self, posts: List[Dict]) -> Dict[str, int]:
        """
        Categorize posts by policy type (infrastructure, water, urban planning)
        """
        counts = {
            'infrastructure': 0,
            'water': 0,
            'urban_planning': 0,
            'general': 0
        }
        
        for post in posts:
            text = post.get('full_text', '').lower()
            categorized = False
            
            # Check infrastructure keywords
            for keyword in config.POLICY_KEYWORDS['infrastructure']:
                if keyword.lower() in text:
                    counts['infrastructure'] += 1
                    categorized = True
                    break
            
            if not categorized:
                # Check water keywords
                for keyword in config.POLICY_KEYWORDS['water']:
                    if keyword.lower() in text:
                        counts['water'] += 1
                        categorized = True
                        break
            
            if not categorized:
                # Check urban planning keywords
                for keyword in config.POLICY_KEYWORDS['urban_planning']:
                    if keyword.lower() in text:
                        counts['urban_planning'] += 1
                        categorized = True
                        break
            
            if not categorized:
                counts['general'] += 1
        
        return counts
    
    def add_policy_category(self, data: List[Dict]) -> List[Dict]:
        """
        Add policy category to each post
        """
        for item in data:
            text = item.get('full_text', '') or item.get('text', '')
            text_lower = text.lower()
            
            item['policy_category'] = 'general'
            
            # Check each category
            for category, keywords in config.POLICY_KEYWORDS.items():
                if any(keyword.lower() in text_lower for keyword in keywords):
                    item['policy_category'] = category
                    break
        
        return data
    
    def add_geolocation(self, data: List[Dict]) -> List[Dict]:
        """
        Add geographic coordinates to data
        """
        print("\n" + "="*70)
        print("ADDING GEOLOCATION")
        print("="*70)
        
        geo_data = []
        
        for item in data:
            text = item.get('full_text', '') or item.get('text', '')
            
            # Try to assign coordinates
            geo_result = self.geo_matcher.assign_coordinates(text)
            
            if geo_result:
                lat, lon, location = geo_result
                item['latitude'] = lat
                item['longitude'] = lon
                item['location'] = location
                item['geo_confidence'] = 'high'
            else:
                # Assign to Bangalore center with low confidence
                item['latitude'] = config.BANGALORE_CENTER['lat']
                item['longitude'] = config.BANGALORE_CENTER['lon']
                item['location'] = 'Bangalore (General)'
                item['geo_confidence'] = 'low'
            
            geo_data.append(item)
        
        high_conf = sum(1 for d in geo_data if d['geo_confidence'] == 'high')
        print(f"✓ Geolocated {high_conf}/{len(geo_data)} posts with high confidence")
        
        return geo_data
    
    def extract_engagement_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract and normalize engagement metrics across platforms
        """
        print("\n" + "="*70)
        print("CALCULATING ENGAGEMENT METRICS")
        print("="*70)
        
        # Normalize engagement score (0-100 scale)
        if 'engagement' in df.columns:
            max_engagement = df['engagement'].max()
            if max_engagement > 0:
                df['engagement_normalized'] = (df['engagement'] / max_engagement * 100).round(2)
            else:
                df['engagement_normalized'] = 0
        
        # Calculate controversy score (for Reddit)
        if 'upvote_ratio' in df.columns:
            df['controversy_score'] = df.apply(
                lambda row: (1 - row['upvote_ratio']) * 100 
                if pd.notna(row.get('upvote_ratio')) else 0,
                axis=1
            ).round(2)
        
        print("✓ Engagement metrics calculated")
        return df
    
    def collect_all_data(self) -> pd.DataFrame:
        """
        Main function to collect all policy-focused data
        """
        print("\n" + "="*70)
        print("BANGALORE POLICY SENTIMENT DATA COLLECTION")
        print("="*70)
        print("Focus: Infrastructure | Water | Urban Planning")
        print("="*70)
        
        all_data = []
        
        # Collect from all sources
        try:
            reddit_data = self.collect_reddit_policy_data()
            all_data.extend(reddit_data)
        except Exception as e:
            print(f"Error collecting Reddit data: {e}")
        

        print(f"\n{'='*70}")
        print(f"TOTAL DATA COLLECTED: {len(all_data)} items")
        print(f"{'='*70}")
        
        if not all_data:
            print("WARNING: No data collected. Please check your internet connection.")
            return pd.DataFrame()
        
        # Add policy categories
        all_data = self.add_policy_category(all_data)
        
        # Add geolocation
        geo_data = self.add_geolocation(all_data)
        
        # Convert to DataFrame
        df = pd.DataFrame(geo_data)
        
        # Extract engagement metrics
        df = self.extract_engagement_metrics(df)
        
        # Add metadata
        df['collection_date'] = datetime.now().isoformat()
        df['id'] = range(len(df))
        
        # Save raw data
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = os.path.join(config.DATA_DIR, f'policy_data_{timestamp}.csv')
        df.to_csv(output_file, index=False)
        
        # Also save as JSON
        json_file = os.path.join(config.DATA_DIR, f'policy_data_{timestamp}.json')
        df.to_json(json_file, orient='records', indent=2)
        
        print(f"\n{'='*70}")
        print(f"DATA SAVED")
        print(f"{'='*70}")
        print(f"CSV: {output_file}")
        print(f"JSON: {json_file}")
        
        # Print summary
        self._print_summary(df)
        
        return df
    
    def _print_summary(self, df: pd.DataFrame):
        """
        Print comprehensive data collection summary
        """
        print("\n" + "="*70)
        print("DATA COLLECTION SUMMARY")
        print("="*70)
        
        print(f"\nTotal records: {len(df)}")
        
        print(f"\nBy platform:")
        if 'platform' in df.columns:
            print(df['platform'].value_counts().to_string())
        
        print(f"\nBy policy category:")
        if 'policy_category' in df.columns:
            print(df['policy_category'].value_counts().to_string())
        
        print(f"\nBy location (top 10):")
        if 'location' in df.columns:
            print(df['location'].value_counts().head(10).to_string())
        
        print(f"\nEngagement statistics:")
        if 'engagement' in df.columns:
            print(f"  Average engagement: {df['engagement'].mean():.2f}")
            print(f"  Median engagement: {df['engagement'].median():.2f}")
            print(f"  Max engagement: {df['engagement'].max():.0f}")
        
        print(f"\nPosts with images:")
        if 'is_image' in df.columns:
            image_count = df['is_image'].sum()
            print(f"  {image_count} posts with images ({image_count/len(df)*100:.1f}%)")
        
        print(f"\nGeo-confidence distribution:")
        if 'geo_confidence' in df.columns:
            print(df['geo_confidence'].value_counts().to_string())
        
        print("="*70)


def main():
    """Main execution function"""
    pipeline = PolicyDataPipeline()
    df = pipeline.collect_all_data()
    
    if len(df) > 0:
        print("\n" + "="*70)
        print("✓ DATA COLLECTION COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"✓ Collected {len(df)} policy-focused data points")
        print(f"✓ Focus areas: Infrastructure, Water, Urban Planning")
        print("="*70)
        return df
    else:
        print("\n✗ Data collection failed. Please check logs.")
        return None


if __name__ == "__main__":
    main()