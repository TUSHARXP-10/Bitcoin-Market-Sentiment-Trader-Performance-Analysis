import pandas as pd
import numpy as np
from datetime import datetime
import gdown
import os

class DataLoader:
    """
    Data loading utility for Bitcoin sentiment and Hyperliquid trader data
    """
    
    def __init__(self, data_dir='data/'):
        self.data_dir = data_dir
        self.sentiment_data = None
        self.trader_data = None
        
        # Create data directory if it doesn't exist
        os.makedirs(self.data_dir, exist_ok=True)
    
    def download_from_drive(self, file_id, output_path):
        """Download file from Google Drive"""
        try:
            url = f'https://drive.google.com/uc?id={file_id}'
            gdown.download(url, output_path, quiet=False)
            print(f"Successfully downloaded: {output_path}")
            return True
        except Exception as e:
            print(f"Error downloading file: {e}")
            return False
    
    def load_sentiment_data(self, file_path=None, file_id='1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf'):
        """Load Bitcoin sentiment data"""
        if file_path is None:
            file_path = os.path.join(self.data_dir, 'bitcoin_sentiment.csv')
            
        if not os.path.exists(file_path):
            print(f"Downloading sentiment data to {file_path}")
            self.download_from_drive(file_id, file_path)
        
        try:
            self.sentiment_data = pd.read_csv(file_path)
            print(f"Sentiment data loaded: {self.sentiment_data.shape}")
            return self.sentiment_data
        except Exception as e:
            print(f"Error loading sentiment data: {e}")
            return None
    
    def load_trader_data(self, file_path=None, file_id='1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs'):
        """Load Hyperliquid trader data"""
        if file_path is None:
            file_path = os.path.join(self.data_dir, 'hyperliquid_trader_data.csv')
            
        if not os.path.exists(file_path):
            print(f"Downloading trader data to {file_path}")
            self.download_from_drive(file_id, file_path)
        
        try:
            self.trader_data = pd.read_csv(file_path)
            print(f"Trader data loaded: {self.trader_data.shape}")
            return self.trader_data
        except Exception as e:
            print(f"Error loading trader data: {e}")
            return None
    
    def get_data_info(self):
        """Get basic information about loaded datasets"""
        info = {}
        
        if self.sentiment_data is not None:
            info['sentiment'] = {
                'shape': self.sentiment_data.shape,
                'columns': self.sentiment_data.columns.tolist(),
                'dtypes': self.sentiment_data.dtypes.to_dict(),
                'missing_values': self.sentiment_data.isnull().sum().to_dict()
            }
        
        if self.trader_data is not None:
            info['trader'] = {
                'shape': self.trader_data.shape,
                'columns': self.trader_data.columns.tolist(),
                'dtypes': self.trader_data.dtypes.to_dict(),
                'missing_values': self.trader_data.isnull().sum().to_dict()
            }
        
        return info
    
    def preview_data(self, dataset='both', n_rows=5):
        """Preview loaded datasets"""
        if dataset in ['sentiment', 'both'] and self.sentiment_data is not None:
            print("\n=== SENTIMENT DATA PREVIEW ===")
            print(self.sentiment_data.head(n_rows))
            print(f"\nShape: {self.sentiment_data.shape}")
            print(f"Missing values: {self.sentiment_data.isnull().sum().sum()}")
        
        if dataset in ['trader', 'both'] and self.trader_data is not None:
            print("\n=== TRADER DATA PREVIEW ===")
            print(self.trader_data.head(n_rows))
            print(f"\nShape: {self.trader_data.shape}")
            print(f"Missing values: {self.trader_data.isnull().sum().sum()}")

# Example usage
if __name__ == "__main__":
    loader = DataLoader()
    
    # Load both datasets
    sentiment_df = loader.load_sentiment_data()
    trader_df = loader.load_trader_data()
    
    # Preview data
    loader.preview_data()