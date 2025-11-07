import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class TraderAnalyzer:
    """
    Hyperliquid trader performance analysis and visualization
    """
    
    def __init__(self):
        self.trader_data = None
        self.analysis_results = {}
    
    def load_data(self, df):
        """Load trader data"""
        self.trader_data = df.copy()
        print(f"Loaded trader data: {df.shape}")
    
    def analyze_trader_performance(self):
        """Analyze overall trader performance metrics"""
        if self.trader_data is None:
            print("No trader data loaded!")
            return None
        
        print("Analyzing trader performance...")
        
        performance_metrics = {}
        
        # Basic PnL statistics
        if 'closedPnL' in self.trader_data.columns:
            pnl_stats = self.trader_data['closedPnL'].describe()
            performance_metrics['pnl_stats'] = pnl_stats
            
            # Win rate
            win_rate = (self.trader_data['closedPnL'] > 0).mean()
            performance_metrics['win_rate'] = win_rate
            
            # Profit factor
            gross_profit = self.trader_data[self.trader_data['closedPnL'] > 0]['closedPnL'].sum()
            gross_loss = abs(self.trader_data[self.trader_data['closedPnL'] < 0]['closedPnL'].sum())
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
            performance_metrics['profit_factor'] = profit_factor
            
            # Maximum drawdown (simplified)
            cumulative_pnl = self.trader_data['closedPnL'].cumsum()
            running_max = cumulative_pnl.expanding().max()
            drawdown = cumulative_pnl - running_max
            max_drawdown = drawdown.min()
            performance_metrics['max_drawdown'] = max_drawdown
        
        # Trading volume analysis
        if 'size' in self.trader_data.columns:
            volume_stats = self.trader_data['size'].describe()
            performance_metrics['volume_stats'] = volume_stats
        
        # Leverage analysis
        if 'leverage' in self.trader_data.columns:
            leverage_stats = self.trader_data['leverage'].describe()
            performance_metrics['leverage_stats'] = leverage_stats
        
        self.analysis_results['performance_metrics'] = performance_metrics
        return performance_metrics
    
    def analyze_trader_behavior(self):
        """Analyze trader behavior patterns"""
        if self.trader_data is None:
            print("No trader data loaded!")
            return None
        
        print("Analyzing trader behavior...")
        
        behavior_patterns = {}
        
        # Trading frequency by hour
        hourly_trades = self.trader_data.groupby('hour').size()
        behavior_patterns['hourly_trading'] = hourly_trades
        
        # Trading frequency by day of week
        daily_trades = self.trader_data.groupby('day_of_week').size()
        behavior_patterns['daily_trading'] = daily_trades
        
        # Trading frequency by month
        monthly_trades = self.trader_data.groupby('month').size()
        behavior_patterns['monthly_trading'] = monthly_trades
        
        # Symbol preferences
        symbol_trades = self.trader_data['symbol'].value_counts()
        behavior_patterns['symbol_preferences'] = symbol_trades
        
        # Side analysis (Long vs Short)
        if 'side' in self.trader_data.columns:
            side_distribution = self.trader_data['side'].value_counts()
            behavior_patterns['side_distribution'] = side_distribution
        
        self.analysis_results['behavior_patterns'] = behavior_patterns
        return behavior_patterns
    
    def analyze_account_performance(self):
        """Analyze performance by individual accounts"""
        if self.trader_data is None:
            print("No trader data loaded!")
            return None
        
        print("Analyzing account performance...")
        
        account_analysis = {}
        
        # Group by account
        account_stats = self.trader_data.groupby('account').agg({
            'closedPnL': ['sum', 'mean', 'count', 'std'],
            'size': ['sum', 'mean'],
            'leverage': ['mean', 'max']
        }).round(4)
        
        # Flatten column names
        account_stats.columns = ['_'.join(col).strip() for col in account_stats.columns]
        
        # Calculate additional metrics
        account_stats['win_rate'] = self.trader_data.groupby('account').apply(
            lambda x: (x['closedPnL'] > 0).mean()
        )
        
        account_stats['profit_factor'] = self.trader_data.groupby('account').apply(
            lambda x: self.calculate_profit_factor(x['closedPnL'])
        )
        
        account_analysis['account_stats'] = account_stats
        
        # Top performers
        top_performers = account_stats.nlargest(10, 'closedPnL_sum')
        account_analysis['top_performers'] = top_performers
        
        # Worst performers
        worst_performers = account_stats.nsmallest(10, 'closedPnL_sum')
        account_analysis['worst_performers'] = worst_performers
        
        self.analysis_results['account_analysis'] = account_analysis
        return account_analysis
    
    def calculate_profit_factor(self, pnl_series):
        """Calculate profit factor for a PnL series"""
        gross_profit = pnl_series[pnl_series > 0].sum()
        gross_loss = abs(pnl_series[pnl_series < 0].sum())
        return gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    def create_trader_visualizations(self, save_path='visualizations/'):
        """Create comprehensive trader performance visualizations"""
        if self.trader_data is None:
            print("No trader data loaded!")
            return None
        
        print("Creating trader visualizations...")
        
        # Create directory if it doesn't exist
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 1. PnL Distribution
        if 'closedPnL' in self.trader_data.columns:
            plt.figure(figsize=(12, 8))
            
            plt.subplot(2, 2, 1)
            plt.hist(self.trader_data['closedPnL'], bins=50, alpha=0.7, color='blue', edgecolor='black')
            plt.title('PnL Distribution')
            plt.xlabel('PnL ($)')
            plt.ylabel('Frequency')
            plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
            
            plt.subplot(2, 2, 2)
            plt.boxplot(self.trader_data['closedPnL'])
            plt.title('PnL Box Plot')
            plt.ylabel('PnL ($)')
            
            plt.subplot(2, 2, 3)
            cumulative_pnl = self.trader_data['closedPnL'].cumsum()
            plt.plot(cumulative_pnl.index, cumulative_pnl.values, color='green', linewidth=2)
            plt.title('Cumulative PnL Over Time')
            plt.xlabel('Trade Index')
            plt.ylabel('Cumulative PnL ($)')
            
            plt.subplot(2, 2, 4)
            if 'pnl_category' in self.trader_data.columns:
                pnl_counts = self.trader_data['pnl_category'].value_counts()
                plt.pie(pnl_counts.values, labels=pnl_counts.index, autopct='%1.1f%%', startangle=90)
                plt.title('PnL Categories Distribution')
            
            plt.tight_layout()
            plt.savefig(f'{save_path}trader_pnl_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 2. Trading Patterns
        plt.figure(figsize=(15, 10))
        
        plt.subplot(2, 3, 1)
        if 'hour' in self.trader_data.columns:
            hourly_trades = self.trader_data.groupby('hour').size()
            plt.bar(hourly_trades.index, hourly_trades.values, color='skyblue', alpha=0.7)
            plt.title('Trading Frequency by Hour')
            plt.xlabel('Hour of Day')
            plt.ylabel('Number of Trades')
        
        plt.subplot(2, 3, 2)
        if 'day_of_week' in self.trader_data.columns:
            daily_trades = self.trader_data.groupby('day_of_week').size()
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            plt.bar(range(7), daily_trades.values, color='lightgreen', alpha=0.7)
            plt.title('Trading Frequency by Day of Week')
            plt.xlabel('Day of Week')
            plt.ylabel('Number of Trades')
            plt.xticks(range(7), days)
        
        plt.subplot(2, 3, 3)
        if 'symbol' in self.trader_data.columns:
            symbol_counts = self.trader_data['symbol'].value_counts().head(10)
            plt.barh(range(len(symbol_counts)), symbol_counts.values, color='coral', alpha=0.7)
            plt.title('Top 10 Trading Symbols')
            plt.xlabel('Number of Trades')
            plt.yticks(range(len(symbol_counts)), symbol_counts.index)
        
        plt.subplot(2, 3, 4)
        if 'side' in self.trader_data.columns:
            side_counts = self.trader_data['side'].value_counts()
            plt.pie(side_counts.values, labels=side_counts.index, autopct='%1.1f%%', startangle=90)
            plt.title('Long vs Short Distribution')
        
        plt.subplot(2, 3, 5)
        if 'leverage' in self.trader_data.columns:
            plt.hist(self.trader_data['leverage'], bins=30, alpha=0.7, color='purple', edgecolor='black')
            plt.title('Leverage Distribution')
            plt.xlabel('Leverage')
            plt.ylabel('Frequency')
        
        plt.subplot(2, 3, 6)
        if 'size' in self.trader_data.columns:
            plt.hist(self.trader_data['size'], bins=30, alpha=0.7, color='orange', edgecolor='black')
            plt.title('Trade Size Distribution')
            plt.xlabel('Trade Size')
            plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(f'{save_path}trader_behavior_patterns.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Account Performance
        if 'account_analysis' in self.analysis_results:
            account_stats = self.analysis_results['account_analysis']['account_stats']
            
            plt.figure(figsize=(15, 8))
            
            plt.subplot(2, 2, 1)
            top_10_pnl = account_stats.nlargest(10, 'closedPnL_sum')
            plt.barh(range(len(top_10_pnl)), top_10_pnl['closedPnL_sum'], color='green', alpha=0.7)
            plt.title('Top 10 Accounts by Total PnL')
            plt.xlabel('Total PnL ($)')
            
            plt.subplot(2, 2, 2)
            top_10_win_rate = account_stats.nlargest(10, 'win_rate')
            plt.barh(range(len(top_10_win_rate)), top_10_win_rate['win_rate'], color='blue', alpha=0.7)
            plt.title('Top 10 Accounts by Win Rate')
            plt.xlabel('Win Rate')
            
            plt.subplot(2, 2, 3)
            plt.scatter(account_stats['closedPnL_count'], account_stats['closedPnL_sum'], 
                       alpha=0.6, color='red')
            plt.title('Trade Count vs Total PnL')
            plt.xlabel('Number of Trades')
            plt.ylabel('Total PnL ($)')
            
            plt.subplot(2, 2, 4)
            plt.scatter(account_stats['win_rate'], account_stats['closedPnL_sum'], 
                       alpha=0.6, color='purple')
            plt.title('Win Rate vs Total PnL')
            plt.xlabel('Win Rate')
            plt.ylabel('Total PnL ($)')
            
            plt.tight_layout()
            plt.savefig(f'{save_path}account_performance_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"Trader visualizations saved to {save_path}")
        return True
    
    def get_trader_insights(self):
        """Generate key insights from trader analysis"""
        if self.trader_data is None:
            print("No trader data loaded!")
            return None
        
        insights = {}
        
        # Basic statistics
        insights['total_trades'] = len(self.trader_data)
        insights['unique_accounts'] = self.trader_data['account'].nunique()
        insights['unique_symbols'] = self.trader_data['symbol'].nunique()
        
        # Performance metrics
        if 'performance_metrics' in self.analysis_results:
            metrics = self.analysis_results['performance_metrics']
            if 'win_rate' in metrics:
                insights['win_rate'] = metrics['win_rate']
            if 'profit_factor' in metrics:
                insights['profit_factor'] = metrics['profit_factor']
            if 'max_drawdown' in metrics:
                insights['max_drawdown'] = metrics['max_drawdown']
        
        # Top performing accounts
        if 'account_analysis' in self.analysis_results:
            top_performer = self.analysis_results['account_analysis']['top_performers'].iloc[0]
            insights['top_performer_pnl'] = top_performer['closedPnL_sum']
            insights['top_performer_win_rate'] = top_performer['win_rate']
        
        # Trading patterns
        if 'behavior_patterns' in self.analysis_results:
            patterns = self.analysis_results['behavior_patterns']
            if 'hourly_trading' in patterns:
                insights['peak_trading_hour'] = patterns['hourly_trading'].idxmax()
            if 'daily_trading' in patterns:
                insights['peak_trading_day'] = patterns['daily_trading'].idxmax()
        
        return insights

# Example usage
if __name__ == "__main__":
    from data_loader import DataLoader
    from data_preprocessor import DataPreprocessor
    
    # Load and preprocess data
    loader = DataLoader()
    trader_df = loader.load_trader_data()
    
    preprocessor = DataPreprocessor()
    trader_clean = preprocessor.preprocess_trader_data(trader_df)
    
    # Analyze trader performance
    analyzer = TraderAnalyzer()
    analyzer.load_data(trader_clean)
    analyzer.analyze_trader_performance()
    analyzer.analyze_trader_behavior()
    analyzer.analyze_account_performance()
    analyzer.create_trader_visualizations()
    
    # Get insights
    insights = analyzer.get_trader_insights()
    print("\n=== TRADER INSIGHTS ===")
    for key, value in insights.items():
        print(f"{key}: {value}")