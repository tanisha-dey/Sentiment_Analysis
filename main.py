"""
Main pipeline for Bangalore Policy Sentiment Analysis
Executes complete workflow from data collection to visualization
"""
import os
import sys
import pandas as pd
from datetime import datetime
import config

# Import pipeline components
from nlp.data_pipeline import PolicyDataPipeline
from nlp.sentiment_preprocessing import TextPreprocessor
from nlp.sentiment_analyzer import SentimentAnalyzer
from visualization.heatmap_generator import SentimentHeatmapGenerator

def setup_directories():
    """Create necessary directories"""
    directories = [
        config.DATA_DIR,
        config.IMAGES_DIR,
        config.MODELS_DIR,
        config.OUTPUTS_DIR,
        config.LOGS_DIR,
        'scrapers',
        'nlp',
        'utils',
        'visualization'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✓ Directories created")

def run_complete_pipeline():
    """
    Execute complete policy sentiment analysis pipeline
    """
    print("\n" + "="*70)
    print(" BANGALORE POLICY SENTIMENT ANALYSIS - COMPLETE PIPELINE")
    print("="*70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Focus: Infrastructure | Water | Urban Planning")
    print("="*70 + "\n")
    
    # Setup
    setup_directories()
    
    # Step 1: Policy Data Collection
    print("\n" + "="*70)
    print("STEP 1: POLICY DATA COLLECTION")
    print("="*70)
    
    data_pipeline = PolicyDataPipeline()
    df = data_pipeline.collect_all_data()
    
    if df is None or len(df) == 0:
        print("\n✗ ERROR: No data collected. Exiting pipeline.")
        print("\nPossible reasons:")
        print("  1. Internet connection issue")
        print("  2. Reddit may be temporarily unavailable")
        print("  3. Bluesky/Mastodon may be down")
        print("\nTry running again in a few minutes.")
        return None
    
    print(f"\n✓ Collected {len(df)} policy-focused data points")
    
    # Step 2: Text Preprocessing
    print("\n" + "="*70)
    print("STEP 2: TEXT PREPROCESSING")
    print("="*70)
    
    preprocessor = TextPreprocessor()
    
    # Handle different text column names
    text_column = 'full_text' if 'full_text' in df.columns else 'text'
    df = preprocessor.process_dataframe(df, text_column=text_column)
    
    print(f"\n✓ Preprocessed {len(df)} texts")
    
    # Step 3: Sentiment Analysis
    print("\n" + "="*70)
    print("STEP 3: SENTIMENT ANALYSIS")
    print("="*70)
    
    analyzer = SentimentAnalyzer()
    df = analyzer.analyze_dataframe(df)
    
    print(f"\n✓ Analyzed sentiment for {len(df)} texts")
    
    # Step 4: Generate Visualizations
    print("\n" + "="*70)
    print("STEP 4: GENERATING VISUALIZATIONS")
    print("="*70)
    
    heatmap_generator = SentimentHeatmapGenerator()
    
    # Generate all visualizations
    try:
        heatmap_generator.create_folium_heatmap(df)
        heatmap_generator.create_plotly_heatmap(df)
        heatmap_generator.create_zone_comparison(df)
        heatmap_generator.generate_sentiment_report(df)
        print(f"\n✓ Generated visualizations")
    except Exception as e:
        print(f"\n⚠ Warning: Some visualizations failed: {e}")
        print("Continuing with data export...")
    
    # Step 5: Save Final Results
    print("\n" + "="*70)
    print("STEP 5: SAVING RESULTS")
    print("="*70)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save processed data
    output_csv = os.path.join(config.DATA_DIR, f'processed_policy_data_{timestamp}.csv')
    df.to_csv(output_csv, index=False)
    print(f"✓ Processed data saved to: {output_csv}")
    
    # Save summary statistics
    summary_file = os.path.join(config.OUTPUTS_DIR, f'policy_summary_{timestamp}.txt')
    with open(summary_file, 'w') as f:
        f.write("BANGALORE POLICY SENTIMENT ANALYSIS SUMMARY\n")
        f.write("="*60 + "\n\n")
        f.write(f"Execution time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("DATA STATISTICS:\n")
        f.write(f"Total records: {len(df)}\n")
        f.write(f"Unique locations: {df['location'].nunique()}\n\n")
        
        f.write("POLICY CATEGORY DISTRIBUTION:\n")
        if 'policy_category' in df.columns:
            policy_counts = df['policy_category'].value_counts()
            for category, count in policy_counts.items():
                percentage = (count / len(df)) * 100
                f.write(f"{category.title()}: {count} ({percentage:.1f}%)\n")
        
        f.write("\nSENTIMENT DISTRIBUTION:\n")
        if 'sentiment_normalized' in df.columns:
            sentiment_counts = df['sentiment_normalized'].value_counts()
            for sentiment, count in sentiment_counts.items():
                percentage = (count / len(df)) * 100
                f.write(f"{sentiment.capitalize()}: {count} ({percentage:.1f}%)\n")
        
        if 'sentiment_confidence' in df.columns:
            f.write(f"\nAverage confidence: {df['sentiment_confidence'].mean():.3f}\n\n")
        
        f.write("ENGAGEMENT STATISTICS:\n")
        if 'engagement' in df.columns:
            f.write(f"Average engagement: {df['engagement'].mean():.2f}\n")
            f.write(f"Median engagement: {df['engagement'].median():.2f}\n")
            f.write(f"Max engagement: {df['engagement'].max():.0f}\n\n")
        
        if 'controversy_score' in df.columns:
            high_controversy = len(df[df['controversy_score'] > 50])
            f.write(f"Controversial posts (>50% controversy): {high_controversy}\n\n")
        
        f.write("TOP LOCATIONS BY POST COUNT:\n")
        top_locations = df['location'].value_counts().head(10)
        for loc, count in top_locations.items():
            f.write(f"{loc}: {count} posts\n")
        
        if 'is_image' in df.columns:
            image_count = df['is_image'].sum()
            f.write(f"\nPosts with images: {image_count} ({image_count/len(df)*100:.1f}%)\n")
    
    print(f"✓ Summary saved to: {summary_file}")
    
    # Final Summary
    print("\n" + "="*70)
    print("PIPELINE EXECUTION COMPLETE!")
    print("="*70)
    print(f"\nResults:")
    print(f"  • Data collected: {len(df)} posts")
    print(f"  • Unique locations: {df['location'].nunique()}")
    
    if 'policy_category' in df.columns:
        print(f"\n  • Policy distribution:")
        for category, count in df['policy_category'].value_counts().items():
            print(f"      - {category.title()}: {count} ({count/len(df)*100:.1f}%)")
    
    if 'sentiment_normalized' in df.columns:
        print(f"\n  • Sentiment distribution:")
        for sentiment, count in df['sentiment_normalized'].value_counts().items():
            print(f"      - {sentiment.capitalize()}: {count} ({count/len(df)*100:.1f}%)")
    
    if 'engagement' in df.columns:
        print(f"\n  • Average engagement: {df['engagement'].mean():.1f}")
        print(f"  • Highly engaged posts (>100): {len(df[df['engagement'] > 100])}")
    
    print(f"\nOutput files location: {config.OUTPUTS_DIR}/")
    print(f"Data files location: {config.DATA_DIR}/")
    print(f"\nEnd time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70 + "\n")
    
    return df

def run_with_existing_data(data_file: str):
    """
    Run analysis on existing collected data
    
    Args:
        data_file: Path to CSV file with collected data
    """
    print(f"\nLoading data from: {data_file}")
    df = pd.read_csv(data_file)
    
    print(f"Loaded {len(df)} records")
    
    # Check if data is already preprocessed
    if 'cleaned_text' not in df.columns:
        print("\nPreprocessing data...")
        preprocessor = TextPreprocessor()
        text_column = 'full_text' if 'full_text' in df.columns else 'text'
        df = preprocessor.process_dataframe(df, text_column=text_column)
    
    # Check if sentiment is already analyzed
    if 'sentiment' not in df.columns:
        print("\nAnalyzing sentiment...")
        analyzer = SentimentAnalyzer()
        df = analyzer.analyze_dataframe(df)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    heatmap_generator = SentimentHeatmapGenerator()
    heatmap_generator.create_folium_heatmap(df)
    heatmap_generator.create_plotly_heatmap(df)
    heatmap_generator.create_zone_comparison(df)
    heatmap_generator.generate_sentiment_report(df)
    
    print("\n✓ Analysis complete!")
    return df

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Bangalore Policy Sentiment Analysis Pipeline'
    )
    parser.add_argument(
        '--data-file',
        type=str,
        help='Path to existing data file (skips data collection)'
    )
    parser.add_argument(
        '--skip-collection',
        action='store_true',
        help='Skip data collection and use most recent data file'
    )
    
    args = parser.parse_args()
    
    try:
        if args.data_file:
            # Run with existing data file
            df = run_with_existing_data(args.data_file)
        elif args.skip_collection:
            # Find most recent data file
            data_files = [f for f in os.listdir(config.DATA_DIR) 
                         if f.startswith('policy_data_') and f.endswith('.csv')]
            if not data_files:
                print("No existing data files found. Running full pipeline...")
                df = run_complete_pipeline()
            else:
                latest_file = sorted(data_files)[-1]
                file_path = os.path.join(config.DATA_DIR, latest_file)
                df = run_with_existing_data(file_path)
        else:
            # Run complete pipeline
            df = run_complete_pipeline()
        
        if df is not None:
            print("\n" + "="*70)
            print("SUCCESS! All outputs generated.")
            print(f"Check the '{config.OUTPUTS_DIR}' directory for heatmaps and reports.")
            print("="*70)
    
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)