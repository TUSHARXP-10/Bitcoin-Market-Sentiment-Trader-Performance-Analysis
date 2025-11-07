#!/usr/bin/env python3
"""
Test script to verify data loading functionality
"""

from src.data_loader import DataLoader
from src.data_preprocessor import DataPreprocessor

def test_data_loading():
    """Test basic data loading functionality"""
    print("Testing data loading...")
    
    # Initialize data loader
    loader = DataLoader()
    
    # Load sentiment data
    print("Loading Bitcoin sentiment data...")
    sentiment_df = loader.load_sentiment_data()
    
    if sentiment_df is not None:
        print(f"✓ Sentiment data loaded successfully: {sentiment_df.shape}")
        print(f"  Columns: {list(sentiment_df.columns)}")
        # Check which date column exists
        date_col = 'date' if 'date' in sentiment_df.columns else 'Date'
        if date_col in sentiment_df.columns:
            print(f"  Date range: {sentiment_df[date_col].min()} to {sentiment_df[date_col].max()}")
        print(f"  Sample data:")
        print(sentiment_df.head())
    else:
        print("✗ Failed to load sentiment data")
        return False
    
    # Load trader data
    print("\nLoading Hyperliquid trader data...")
    trader_df = loader.load_trader_data()
    
    if trader_df is not None:
        print(f"✓ Trader data loaded successfully: {trader_df.shape}")
        print(f"  Columns: {list(trader_df.columns)}")
        print(f"  Sample data:")
        print(trader_df.head())
    else:
        print("✗ Failed to load trader data")
        return False
    
    # Test data preprocessing
    print("Testing data preprocessing...")
    preprocessor = DataPreprocessor()
    
    sentiment_processed = preprocessor.preprocess_sentiment_data(sentiment_df)
    trader_processed = preprocessor.preprocess_trader_data(trader_df)
    
    if sentiment_processed is not None:
        print(f"✓ Sentiment data preprocessed: {sentiment_processed.shape}")
    else:
        print("✗ Failed to preprocess sentiment data")
        return False
    
    if trader_processed is not None:
        print(f"✓ Trader data preprocessed: {trader_processed.shape}")
    else:
        print("✗ Failed to preprocess trader data")
        return False
    
    print("\n✓ All tests passed successfully!")
    return True

if __name__ == "__main__":
    test_data_loading()