"""
BERT-based sentiment analysis for Bangalore urban sentiment
Classifies text into positive, neutral, or negative sentiment
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import List, Dict, Tuple
from tqdm import tqdm
import config

class SentimentAnalyzer:
    """
    BERT-based sentiment analyzer for urban sentiment analysis
    """
    
    def __init__(self, model_name: str = None, device: str = None):
        """
        Initialize sentiment analyzer
        
        Args:
            model_name: HuggingFace model name (default: RoBERTa sentiment model)
            device: 'cuda' or 'cpu' (auto-detected if None)
        """
        self.model_name = model_name or config.SENTIMENT_MODEL
        
        # Auto-detect device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Loading sentiment model: {self.model_name}")
        print(f"Using device: {self.device}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Label mapping (model-specific)
        self.id2label = self.model.config.id2label
        print(f"Sentiment labels: {self.id2label}")
    
    def predict_sentiment(self, text: str) -> Dict[str, float]:
        """
        Predict sentiment for a single text
        
        Returns:
            Dictionary with sentiment scores and label
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
        
        # Convert to CPU and numpy
        probs = probs.cpu().numpy()[0]
        
        # Map to labels
        sentiment_scores = {
            self.id2label[i]: float(probs[i]) 
            for i in range(len(probs))
        }
        
        # Get dominant sentiment
        predicted_label = max(sentiment_scores, key=sentiment_scores.get)
        confidence = sentiment_scores[predicted_label]
        
        return {
            'sentiment': predicted_label,
            'confidence': confidence,
            'scores': sentiment_scores
        }
    
    def predict_batch(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        """
        Predict sentiment for a batch of texts
        """
        all_predictions = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Analyzing sentiment"):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                truncation=True,
                max_length=512,
                padding=True
            )
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
            
            # Process each item in batch
            probs = probs.cpu().numpy()
            
            for prob in probs:
                sentiment_scores = {
                    self.id2label[j]: float(prob[j])
                    for j in range(len(prob))
                }
                
                predicted_label = max(sentiment_scores, key=sentiment_scores.get)
                confidence = sentiment_scores[predicted_label]
                
                all_predictions.append({
                    'sentiment': predicted_label,
                    'confidence': confidence,
                    'scores': sentiment_scores
                })
        
        return all_predictions
    
    def analyze_dataframe(self, df: pd.DataFrame, text_column: str = 'cleaned_text') -> pd.DataFrame:
        """
        Analyze sentiment for entire DataFrame
        
        Args:
            df: DataFrame with text data
            text_column: Name of column containing text to analyze
        
        Returns:
            DataFrame with sentiment predictions added
        """
        print(f"\n{'='*60}")
        print("SENTIMENT ANALYSIS")
        print(f"{'='*60}")
        print(f"Analyzing {len(df)} texts...")
        
        # Get texts
        texts = df[text_column].fillna('').tolist()
        
        # Predict sentiment
        predictions = self.predict_batch(texts)
        
        # Add predictions to DataFrame
        df['sentiment'] = [p['sentiment'] for p in predictions]
        df['sentiment_confidence'] = [p['confidence'] for p in predictions]
        
        # Add individual sentiment scores
        for label in self.id2label.values():
            df[f'score_{label}'] = [p['scores'].get(label, 0) for p in predictions]
        
        # Normalize sentiment labels to standard format
        df['sentiment_normalized'] = df['sentiment'].map({
            'positive': 'positive',
            'negative': 'negative',
            'neutral': 'neutral',
            'POSITIVE': 'positive',
            'NEGATIVE': 'negative',
            'NEUTRAL': 'neutral'
        })
        
        # Print summary
        print(f"\n{'='*60}")
        print("SENTIMENT ANALYSIS RESULTS")
        print(f"{'='*60}")
        print("\nSentiment distribution:")
        print(df['sentiment_normalized'].value_counts())
        print(f"\nAverage confidence: {df['sentiment_confidence'].mean():.3f}")
        print(f"{'='*60}")
        
        return df
    
    def calculate_sentiment_score(self, sentiment: str, confidence: float) -> float:
        """
        Convert sentiment to numerical score (-1 to 1)
        
        Args:
            sentiment: 'positive', 'neutral', or 'negative'
            confidence: confidence score (0 to 1)
        
        Returns:
            Sentiment score between -1 (very negative) and 1 (very positive)
        """
        sentiment_lower = sentiment.lower()
        
        if sentiment_lower == 'positive':
            return confidence
        elif sentiment_lower == 'negative':
            return -confidence
        else:  # neutral
            return 0.0


def main():
    """Test sentiment analyzer"""
    print("="*60)
    print("SENTIMENT ANALYZER TEST")
    print("="*60)
    
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    # Test with Bangalore-specific examples
    test_texts = [
        "Traffic on Outer Ring Road is absolutely terrible! Stuck for hours.",
        "The new metro line has made commuting so much easier. Great job!",
        "Whitefield has good IT infrastructure but terrible traffic management.",
        "Love the parks and greenery in Jayanagar. Perfect for morning walks.",
        "Constant construction noise in HSR Layout is affecting sleep quality.",
        "Bangalore weather is the best! Pleasant and comfortable year-round.",
        "Public transport needs improvement but at least metro is expanding.",
        "Horrible air quality today. Can barely breathe with all the pollution."
    ]
    
    print("\n--- Testing Individual Predictions ---")
    for i, text in enumerate(test_texts, 1):
        print(f"\n{i}. Text: {text}")
        result = analyzer.predict_sentiment(text)
        print(f"   Sentiment: {result['sentiment']} (confidence: {result['confidence']:.3f})")
        print(f"   Scores: {result['scores']}")
    
    # Test with DataFrame
    print("\n--- Testing DataFrame Analysis ---")
    df = pd.DataFrame({
        'text': test_texts,
        'cleaned_text': test_texts
    })
    
    df = analyzer.analyze_dataframe(df)
    
    print("\nSample results:")
    print(df[['text', 'sentiment', 'sentiment_confidence']].to_string())
    
    print("\n✓ Sentiment analysis test completed successfully!")


if __name__ == "__main__":
    main()