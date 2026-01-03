"""
Text preprocessing pipeline for sentiment analysis
Handles tokenization, cleaning, and preparation for BERT
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import spacy
from transformers import AutoTokenizer
import config

class TextPreprocessor:
    """Preprocessing pipeline for Bangalore sentiment text"""
    
    def __init__(self, model_name: str = None):
        print("Initializing Text Preprocessor...")
        
        # Load spaCy model for advanced NLP
        try:
            self.nlp = spacy.load('en_core_web_sm')
        except:
            print("Downloading spaCy model...")
            os.system('python -m spacy download en_core_web_sm')
            self.nlp = spacy.load('en_core_web_sm')
        
        # Load BERT tokenizer
        model_name = model_name or config.SENTIMENT_MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Urban stress keywords for context
        self.stress_keywords = {
            'traffic': ['traffic', 'congestion', 'jam', 'stuck', 'gridlock'],
            'pollution': ['pollution', 'smog', 'air quality', 'dust', 'smoke'],
            'noise': ['noise', 'loud', 'honking', 'construction', 'disturbance'],
            'infrastructure': ['potholes', 'roads', 'maintenance', 'broken', 'repair'],
            'commute': ['commute', 'travel time', 'distance', 'transit'],
            'development': ['development', 'construction', 'building', 'project']
        }
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove user mentions (@username)
        text = re.sub(r'@\w+', '', text)
        
        # Remove hashtags but keep the text
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s.,!?-]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def remove_stopwords(self, text: str) -> str:
        """Remove stopwords using spaCy"""
        doc = self.nlp(text)
        tokens = [token.text for token in doc if not token.is_stop and not token.is_punct]
        return ' '.join(tokens)
    
    def lemmatize(self, text: str) -> str:
        """Lemmatize text using spaCy"""
        doc = self.nlp(text)
        lemmas = [token.lemma_ for token in doc if not token.is_punct]
        return ' '.join(lemmas)
    
    def extract_urban_features(self, text: str) -> Dict[str, int]:
        """Extract urban stress-related features"""
        text_lower = text.lower()
        features = {}
        
        for category, keywords in self.stress_keywords.items():
            count = sum(1 for keyword in keywords if keyword in text_lower)
            features[f'mentions_{category}'] = count
        
        return features
    
    def preprocess_for_sentiment(self, text: str, keep_stopwords: bool = True) -> str:
        """
        Preprocess text for sentiment analysis
        For BERT-based models, we typically keep stopwords as they carry sentiment
        """
        # Clean text
        cleaned = self.clean_text(text)
        
        # For BERT, we usually don't remove stopwords or lemmatize
        # as the model is trained on natural text
        if not keep_stopwords:
            cleaned = self.remove_stopwords(cleaned)
        
        return cleaned
    
    def tokenize_for_bert(self, text: str, max_length: int = 512) -> Dict:
        """
        Tokenize text for BERT model
        Returns tokenized inputs ready for model
        """
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'],
            'attention_mask': encoding['attention_mask']
        }
    
    def preprocess_batch(self, texts: List[str]) -> Dict:
        """Preprocess a batch of texts"""
        cleaned_texts = [self.preprocess_for_sentiment(text) for text in texts]
        
        encodings = self.tokenizer(
            cleaned_texts,
            add_special_tokens=True,
            max_length=512,
            padding=True,
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return encodings
    
    def process_dataframe(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Process entire DataFrame with text preprocessing
        """
        print(f"\nPreprocessing {len(df)} texts...")
        
        # Create cleaned text column
        df['cleaned_text'] = df[text_column].apply(self.preprocess_for_sentiment)
        
        # Extract urban stress features
        urban_features = df[text_column].apply(self.extract_urban_features)
        urban_features_df = pd.DataFrame(urban_features.tolist())
        
        # Merge features
        df = pd.concat([df, urban_features_df], axis=1)
        
        # Calculate text statistics
        df['text_length'] = df['cleaned_text'].str.len()
        df['word_count'] = df['cleaned_text'].str.split().str.len()
        
        # Filter out very short texts (likely not meaningful)
        original_len = len(df)
        df = df[df['word_count'] >= 3].copy()
        removed = original_len - len(df)
        
        if removed > 0:
            print(f"Removed {removed} texts with fewer than 3 words")
        
        print(f"Preprocessing complete. {len(df)} texts ready for sentiment analysis.")
        
        return df
    
    def create_bert_inputs(self, df: pd.DataFrame, batch_size: int = 32) -> List[Dict]:
        """
        Create batched BERT inputs from DataFrame
        """
        texts = df['cleaned_text'].tolist()
        batches = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_encoding = self.preprocess_batch(batch_texts)
            batches.append(batch_encoding)
        
        return batches


def main():
    """Test preprocessing pipeline"""
    print("="*60)
    print("TEXT PREPROCESSING PIPELINE TEST")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Test with sample Bangalore texts
    sample_texts = [
        "The traffic on Outer Ring Road is absolutely terrible today! Stuck for 2 hours #Bangalore",
        "Beautiful weather in Koramangala! Perfect day for a walk in the park.",
        "Metro connectivity to Whitefield is a game changer. Much needed development!",
        "Noise pollution from construction is driving me crazy. Can't sleep at night in HSR Layout.",
        "Silk Board junction needs immediate attention. Daily commute nightmare."
    ]
    
    print("\n--- Testing Individual Text Processing ---")
    for i, text in enumerate(sample_texts, 1):
        print(f"\nText {i}: {text}")
        cleaned = preprocessor.preprocess_for_sentiment(text)
        print(f"Cleaned: {cleaned}")
        
        features = preprocessor.extract_urban_features(text)
        print(f"Urban features: {features}")
    
    # Test with DataFrame
    print("\n--- Testing DataFrame Processing ---")
    df = pd.DataFrame({'text': sample_texts})
    processed_df = preprocessor.process_dataframe(df)
    
    print("\nProcessed DataFrame columns:")
    print(processed_df.columns.tolist())
    print("\nSample processed data:")
    print(processed_df[['text', 'cleaned_text', 'word_count']].head())
    
    print("\n✓ Preprocessing pipeline test completed successfully!")


if __name__ == "__main__":
    main()