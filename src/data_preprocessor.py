import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    Data cleaning and preprocessing utility
    """
    
    def __init__(self):
        self.sentiment_processed = None
        self.trader_processed = None
    
    def preprocess_sentiment_data(self, df):
        """Clean and preprocess sentiment data"""
        print("Preprocessing sentiment data...")
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Convert date column to datetime
        if 'Date' in df_clean.columns:
            df_clean['Date'] = pd.to_datetime(df_clean['Date'])
        elif 'date' in df_clean.columns:
            df_clean['date'] = pd.to_datetime(df_clean['date'])
            df_clean = df_clean.rename(columns={'date': 'Date'})
        
        # Handle classification column
        if 'Classification' in df_clean.columns:
            # Map sentiment to numeric values
            sentiment_mapping = {
                'Extreme Fear': 0,
                'Fear': 1,
                'Neutral': 2,
                'Greed': 3,
                'Extreme Greed': 4
            }
            df_clean['sentiment_numeric'] = df_clean['Classification'].map(sentiment_mapping)
        
        # Create additional features
        df_clean['year'] = df_clean['Date'].dt.year
        df_clean['month'] = df_clean['Date'].dt.month
        df_clean['day_of_week'] = df_clean['Date'].dt.dayofweek
        df_clean['quarter'] = df_clean['Date'].dt.quarter
        
        # Sort by date
        df_clean = df_clean.sort_values('Date').reset_index(drop=True)
        
        self.sentiment_processed = df_clean
        print(f"Sentiment data preprocessing complete. Shape: {df_clean.shape}")
        return df_clean
    
    def preprocess_trader_data(self, df):
        """Clean and preprocess trader data"""
        print("Preprocessing trader data...")
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Convert time column to datetime (handle different column names)
        time_col = None
        if 'Timestamp IST' in df_clean.columns:
            time_col = 'Timestamp IST'
        elif 'time' in df_clean.columns:
            time_col = 'time'
        elif 'Timestamp' in df_clean.columns:
            time_col = 'Timestamp'
        elif 'Time' in df_clean.columns:
            time_col = 'Time'
        
        if time_col:
            # Try different date formats
            try:
                df_clean['time'] = pd.to_datetime(df_clean[time_col], format='%d-%m-%Y %H:%M')
            except:
                try:
                    df_clean['time'] = pd.to_datetime(df_clean[time_col], format='%m-%d-%Y %H:%M')
                except:
                    # Let pandas infer the format
                    df_clean['time'] = pd.to_datetime(df_clean[time_col], dayfirst=True)
        
        # Convert numeric columns (handle different column names)
        price_col = 'Execution Price' if 'Execution Price' in df_clean.columns else 'execution_price'
        size_col = 'Size USD' if 'Size USD' in df_clean.columns else 'size'
        pnl_col = 'Closed PnL' if 'Closed PnL' in df_clean.columns else 'closedPnL'
        leverage_col = 'Leverage' if 'Leverage' in df_clean.columns else 'leverage'
        
        numeric_mappings = {
            price_col: 'execution_price',
            size_col: 'size_usd',
            'Start Position': 'start_position',
            pnl_col: 'closedPnL',
            leverage_col: 'leverage'
        }
        
        for old_col, new_col in numeric_mappings.items():
            if old_col in df_clean.columns:
                df_clean[new_col] = pd.to_numeric(df_clean[old_col], errors='coerce')
        
        # Handle account and symbol columns (different names)
        account_col = 'Account' if 'Account' in df_clean.columns else 'account'
        symbol_col = 'Coin' if 'Coin' in df_clean.columns else 'symbol'
        
        # Remove rows with missing critical data
        critical_cols = []
        if account_col in df_clean.columns:
            critical_cols.append(account_col)
        if 'time' in df_clean.columns:
            critical_cols.append('time')
        if symbol_col in df_clean.columns:
            critical_cols.append(symbol_col)
        
        if critical_cols:
            df_clean = df_clean.dropna(subset=critical_cols)
        
        # Create additional features
        df_clean['year'] = df_clean['time'].dt.year
        df_clean['month'] = df_clean['time'].dt.month
        df_clean['day_of_week'] = df_clean['time'].dt.dayofweek
        df_clean['hour'] = df_clean['time'].dt.hour
        df_clean['quarter'] = df_clean['time'].dt.quarter
        
        # Calculate additional metrics
        if 'closedPnL' in df_clean.columns:
            df_clean['is_profitable'] = df_clean['closedPnL'] > 0
            df_clean['pnl_category'] = pd.cut(df_clean['closedPnL'], 
                                              bins=[-np.inf, -1000, -100, 0, 100, 1000, np.inf],
                                              labels=['Large Loss', 'Medium Loss', 'Small Loss', 
                                                     'Small Profit', 'Medium Profit', 'Large Profit'])
        
        # Sort by time
        df_clean = df_clean.sort_values('time').reset_index(drop=True)
        
        self.trader_processed = df_clean
        print(f"Trader data preprocessing complete. Shape: {df_clean.shape}")
        return df_clean
    
    def merge_datasets(self, sentiment_df, trader_df, merge_type='daily'):
        """Merge sentiment and trader data based on date"""
        print("Merging datasets...")
        
        if merge_type == 'daily':
            # Create date column for merging
            trader_df['date'] = trader_df['time'].dt.date
            sentiment_df['date'] = sentiment_df['Date'].dt.date
            
            # Aggregate trader data by date
            trader_daily = trader_df.groupby('date').agg({
                'closedPnL': ['sum', 'mean', 'count'],
                'size': ['sum', 'mean'],
                'leverage': ['mean', 'max'],
                'is_profitable': ['sum', 'mean']
            }).reset_index()
            
            # Flatten column names
            trader_daily.columns = ['date'] + ['_'.join(col).strip() for col in trader_daily.columns[1:]]
            
            # Merge with sentiment data
            merged_df = pd.merge(trader_daily, sentiment_df, on='date', how='inner')
            
            print(f"Merged dataset shape: {merged_df.shape}")
            return merged_df
        
        return None
    
    def get_summary_stats(self, df, dataset_type='sentiment'):
        """Get summary statistics for the dataset"""
        if dataset_type == 'sentiment':
            print("=== SENTIMENT DATA SUMMARY ===")
            print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
            print(f"Total records: {len(df)}")
            if 'Classification' in df.columns:
                print("\nSentiment distribution:")
                print(df['Classification'].value_counts())
        
        elif dataset_type == 'trader':
            print("=== TRADER DATA SUMMARY ===")
            print(f"Time range: {df['time'].min()} to {df['time'].max()}")
            print(f"Total records: {len(df)}")
            print(f"Unique accounts: {df['account'].nunique()}")
            print(f"Unique symbols: {df['symbol'].nunique()}")
            
            if 'closedPnL' in df.columns:
                print(f"\nPnL Statistics:")
                print(df['closedPnL'].describe())
                
                print(f"\nWin Rate: {(df['closedPnL'] > 0).mean():.2%}")
                print(f"Average PnL: ${df['closedPnL'].mean():.2f}")
                print(f"Total PnL: ${df['closedPnL'].sum():.2f}")

# Example usage
if __name__ == "__main__":
    from data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    sentiment_df = loader.load_sentiment_data()
    trader_df = loader.load_trader_data()
    
    # Preprocess
    preprocessor = DataPreprocessor()
    sentiment_clean = preprocessor.preprocess_sentiment_data(sentiment_df)
    trader_clean = preprocessor.preprocess_trader_data(trader_df)
    
    # Get summary stats
    preprocessor.get_summary_stats(sentiment_clean, 'sentiment')
    preprocessor.get_summary_stats(trader_clean, 'trader')