import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class SentimentAnalyzer:
    """
    Bitcoin market sentiment analysis and visualization
    """
    
    def __init__(self):
        self.sentiment_data = None
        self.analysis_results = {}
    
    def load_data(self, df):
        """Load sentiment data"""
        self.sentiment_data = df.copy()
        print(f"Loaded sentiment data: {df.shape}")
    
    def analyze_sentiment_trends(self):
        """Analyze sentiment trends over time"""
        if self.sentiment_data is None:
            print("No sentiment data loaded!")
            return None
        
        print("Analyzing sentiment trends...")
        
        # Calculate sentiment distribution over time
        sentiment_by_date = self.sentiment_data.groupby(['Date', 'classification']).size().unstack(fill_value=0)
        
        # Calculate rolling averages
        if 'sentiment_numeric' in self.sentiment_data.columns:
            daily_sentiment = self.sentiment_data.groupby('Date')['sentiment_numeric'].mean()
            rolling_sentiment = daily_sentiment.rolling(window=7).mean()
        
        # Store results
        self.analysis_results['sentiment_by_date'] = sentiment_by_date
        self.analysis_results['daily_sentiment'] = daily_sentiment if 'sentiment_numeric' in self.sentiment_data.columns else None
        self.analysis_results['rolling_sentiment'] = rolling_sentiment if 'sentiment_numeric' in self.sentiment_data.columns else None
        
        return self.analysis_results
    
    def analyze_sentiment_patterns(self):
        """Analyze sentiment patterns by different time periods"""
        if self.sentiment_data is None:
            print("No sentiment data loaded!")
            return None
        
        print("Analyzing sentiment patterns...")
        
        patterns = {}
        
        # Monthly patterns
        monthly_sentiment = self.sentiment_data.groupby(['year', 'month', 'classification']).size().unstack(fill_value=0)
        patterns['monthly'] = monthly_sentiment
        
        # Day of week patterns
        dow_sentiment = self.sentiment_data.groupby(['day_of_week', 'classification']).size().unstack(fill_value=0)
        patterns['day_of_week'] = dow_sentiment
        
        # Quarterly patterns
        quarterly_sentiment = self.sentiment_data.groupby(['quarter', 'classification']).size().unstack(fill_value=0)
        patterns['quarterly'] = quarterly_sentiment
        
        self.analysis_results['patterns'] = patterns
        return patterns
    
    def create_sentiment_visualizations(self, save_path='visualizations/'):
        """Create comprehensive sentiment visualizations"""
        if self.sentiment_data is None:
            print("No sentiment data loaded!")
            return None
        
        print("Creating sentiment visualizations...")
        
        # Create directory if it doesn't exist
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 1. Sentiment distribution pie chart
        plt.figure(figsize=(10, 8))
        sentiment_counts = self.sentiment_data['classification'].value_counts()
        plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title('Bitcoin Market Sentiment Distribution', fontsize=16, fontweight='bold')
        plt.savefig(f'{save_path}sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Sentiment over time
        if self.analysis_results.get('daily_sentiment') is not None:
            plt.figure(figsize=(15, 8))
            plt.plot(self.analysis_results['daily_sentiment'].index, 
                    self.analysis_results['daily_sentiment'].values, 
                    alpha=0.7, label='Daily Sentiment', color='blue')
            
            if self.analysis_results.get('rolling_sentiment') is not None:
                plt.plot(self.analysis_results['rolling_sentiment'].index, 
                        self.analysis_results['rolling_sentiment'].values, 
                        color='red', linewidth=2, label='7-Day Moving Average')
            
            plt.title('Bitcoin Market Sentiment Over Time', fontsize=16, fontweight='bold')
            plt.xlabel('Date')
            plt.ylabel('Sentiment Score')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(f'{save_path}sentiment_timeline.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Sentiment heatmap by month and year
        if 'patterns' in self.analysis_results:
            monthly_data = self.analysis_results['patterns']['monthly']
            
            plt.figure(figsize=(12, 8))
            sns.heatmap(monthly_data.T, annot=True, fmt='d', cmap='YlOrRd', cbar_kws={'label': 'Count'})
            plt.title('Sentiment Heatmap by Month and Year', fontsize=16, fontweight='bold')
            plt.xlabel('Month-Year')
            plt.ylabel('Sentiment Classification')
            plt.tight_layout()
            plt.savefig(f'{save_path}sentiment_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 4. Interactive Plotly visualization
        self.create_interactive_sentiment_plot(save_path)
        
        print(f"Visualizations saved to {save_path}")
        return True
    
    def create_interactive_sentiment_plot(self, save_path):
        """Create interactive Plotly visualizations"""
        # Time series plot
        fig = go.Figure()
        
        # Add sentiment over time
        if self.analysis_results.get('daily_sentiment') is not None:
            fig.add_trace(go.Scatter(
                x=self.analysis_results['daily_sentiment'].index,
                y=self.analysis_results['daily_sentiment'].values,
                mode='lines',
                name='Daily Sentiment',
                line=dict(color='blue', width=1)
            ))
            
            # Add moving average
            if self.analysis_results.get('rolling_sentiment') is not None:
                fig.add_trace(go.Scatter(
                    x=self.analysis_results['rolling_sentiment'].index,
                    y=self.analysis_results['rolling_sentiment'].values,
                    mode='lines',
                    name='7-Day MA',
                    line=dict(color='red', width=2)
                ))
        
        fig.update_layout(
            title='Bitcoin Market Sentiment Analysis',
            xaxis_title='Date',
            yaxis_title='Sentiment Score',
            hovermode='x unified',
            template='plotly_white'
        )
        
        # Save as HTML
        fig.write_html(f'{save_path}interactive_sentiment.html')
        
        # Create sentiment distribution bar chart
        sentiment_counts = self.sentiment_data['classification'].value_counts()
        
        fig2 = go.Figure(data=[
            go.Bar(x=sentiment_counts.index, y=sentiment_counts.values, 
                   marker_color=['red', 'orange', 'yellow', 'lightgreen', 'green'])
        ])
        
        fig2.update_layout(
            title='Bitcoin Market Sentiment Distribution',
            xaxis_title='Sentiment Classification',
            yaxis_title='Count',
            template='plotly_white'
        )
        
        fig2.write_html(f'{save_path}sentiment_distribution_interactive.html')
    
    def get_sentiment_insights(self):
        """Generate key insights from sentiment analysis"""
        if self.sentiment_data is None:
            print("No sentiment data loaded!")
            return None
        
        insights = {}
        
        # Basic statistics
        sentiment_counts = self.sentiment_data['classification'].value_counts()
        insights['dominant_sentiment'] = sentiment_counts.index[0]
        insights['sentiment_distribution'] = sentiment_counts.to_dict()
        
        # Calculate sentiment volatility (if numeric data available)
        if 'sentiment_numeric' in self.sentiment_data.columns:
            daily_sentiment = self.sentiment_data.groupby('Date')['sentiment_numeric'].mean()
            insights['sentiment_volatility'] = daily_sentiment.std()
            insights['average_sentiment'] = daily_sentiment.mean()
            insights['sentiment_range'] = daily_sentiment.max() - daily_sentiment.min()
        
        # Time-based insights
        date_range = self.sentiment_data['Date'].max() - self.sentiment_data['Date'].min()
        insights['analysis_period_days'] = date_range.days
        insights['total_observations'] = len(self.sentiment_data)
        
        return insights

# Example usage
if __name__ == "__main__":
    from data_loader import DataLoader
    from data_preprocessor import DataPreprocessor
    
    # Load and preprocess data
    loader = DataLoader()
    sentiment_df = loader.load_sentiment_data()
    
    preprocessor = DataPreprocessor()
    sentiment_clean = preprocessor.preprocess_sentiment_data(sentiment_df)
    
    # Analyze sentiment
    analyzer = SentimentAnalyzer()
    analyzer.load_data(sentiment_clean)
    analyzer.analyze_sentiment_trends()
    analyzer.analyze_sentiment_patterns()
    analyzer.create_sentiment_visualizations()
    
    # Get insights
    insights = analyzer.get_sentiment_insights()
    print("\n=== SENTIMENT INSIGHTS ===")
    for key, value in insights.items():
        print(f"{key}: {value}")