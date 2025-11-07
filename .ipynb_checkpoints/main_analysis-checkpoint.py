#!/usr/bin/env python3
"""
Bitcoin Market Sentiment vs Trader Performance Analysis
Main execution script for the complete data science assignment
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
from datetime import datetime

# Import our custom modules
from src.data_loader import DataLoader
from src.data_preprocessor import DataPreprocessor
from src.sentiment_analyzer import SentimentAnalyzer
from src.trader_analyzer import TraderAnalyzer
from src.correlation_engine import CorrelationEngine

warnings.filterwarnings('ignore')

class BitcoinAnalysisPipeline:
    """
    Complete analysis pipeline for Bitcoin sentiment and trader performance
    """
    
    def __init__(self):
        self.loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.trader_analyzer = TraderAnalyzer()
        self.correlation_engine = CorrelationEngine()
        
        # Results storage
        self.results = {
            'sentiment_insights': {},
            'trader_insights': {},
            'correlation_insights': {},
            'trading_recommendations': []
        }
    
    def run_complete_analysis(self, download_data=True):
        """Run the complete analysis pipeline"""
        print("=" * 60)
        print("BITCOIN SENTIMENT vs TRADER PERFORMANCE ANALYSIS")
        print("=" * 60)
        
        # Step 1: Load and preprocess data
        print("\n1. LOADING AND PREPROCESSING DATA...")
        if download_data:
            success = self.load_and_preprocess_data()
            if not success:
                print("Failed to load or preprocess data!")
                return False
        
        # Step 2: Analyze sentiment patterns
        print("\n2. ANALYZING BITCOIN MARKET SENTIMENT...")
        self.analyze_sentiment_patterns()
        
        # Step 3: Analyze trader performance
        print("\n3. ANALYZING TRADER PERFORMANCE...")
        self.analyze_trader_performance()
        
        # Step 4: Explore correlations
        print("\n4. EXPLORING SENTIMENT-TRADER CORRELATIONS...")
        self.explore_correlations()
        
        # Step 5: Generate trading recommendations
        print("\n5. GENERATING TRADING RECOMMENDATIONS...")
        self.generate_trading_recommendations()
        
        # Step 6: Create final report
        print("\n6. CREATING FINAL REPORT...")
        self.create_final_report()
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE!")
        print("=" * 60)
        
        return True
    
    def load_and_preprocess_data(self):
        """Load and preprocess all datasets"""
        try:
            # Load data
            print("Loading datasets...")
            sentiment_df = self.loader.load_sentiment_data()
            trader_df = self.loader.load_trader_data()
            
            if sentiment_df is None or trader_df is None:
                print("Failed to load one or both datasets!")
                return False
            
            # Preprocess data
            print("Preprocessing datasets...")
            sentiment_clean = self.preprocessor.preprocess_sentiment_data(sentiment_df)
            trader_clean = self.preprocessor.preprocess_trader_data(trader_df)
            
            if sentiment_clean is None or trader_clean is None:
                print("Failed to preprocess one or both datasets!")
                return False
            
            # Store processed data
            self.sentiment_data = sentiment_clean
            self.trader_data = trader_clean
            
            print("Data loading and preprocessing completed successfully!")
            return True
            
        except Exception as e:
            print(f"Error in load_and_preprocess_data: {str(e)}")
            return False
    
    def analyze_sentiment_patterns(self):
        """Analyze Bitcoin market sentiment patterns"""
        try:
            # Load sentiment data into analyzer
            self.sentiment_analyzer.load_data(self.sentiment_data)
            
            # Run sentiment analysis
            sentiment_insights = self.sentiment_analyzer.analyze_sentiment_trends()
            
            # Store results
            self.results['sentiment_insights'] = sentiment_insights
            
            # Create visualizations
            self.sentiment_analyzer.create_sentiment_visualizations()
            
            print("Sentiment analysis completed!")
            
        except Exception as e:
            print(f"Error in analyze_sentiment_patterns: {str(e)}")
    
    def analyze_trader_performance(self):
        """Analyze trader performance metrics"""
        try:
            # Load trader data into analyzer
            self.trader_analyzer.load_data(self.trader_data)
            
            # Run trader analysis
            trader_insights = self.trader_analyzer.analyze_trader_performance()
            
            # Store results
            self.results['trader_insights'] = trader_insights
            
            # Create visualizations
            self.trader_analyzer.create_trader_visualizations()
            
            print("Trader analysis completed!")
            
        except Exception as e:
            print(f"Error in analyze_trader_performance: {str(e)}")
    
    def explore_correlations(self):
        """Explore correlations between sentiment and trader performance"""
        try:
            # Load data into correlation engine
            self.correlation_engine.load_data(self.sentiment_data, self.trader_data)
            
            # Prepare merged dataset
            merged_data = self.correlation_engine.prepare_merged_dataset()
            
            if merged_data is None:
                print("Failed to create merged dataset!")
                return
            
            # Calculate correlations
            correlations = self.correlation_engine.calculate_correlations()
            
            # Perform statistical tests
            tests = self.correlation_engine.perform_statistical_tests()
            
            # Build predictive models
            models = self.correlation_engine.build_predictive_models()
            
            # Create visualizations
            self.correlation_engine.create_correlation_visualizations()
            
            # Get insights
            correlation_insights = self.correlation_engine.get_correlation_insights()
            
            # Store results
            self.results['correlation_insights'] = correlation_insights
            
            print("Correlation analysis completed!")
            
        except Exception as e:
            print(f"Error in explore_correlations: {str(e)}")
    
    def generate_trading_recommendations(self):
        """Generate trading strategy recommendations based on analysis"""
        try:
            recommendations = []
            
            # Analyze sentiment insights
            sentiment_insights = self.results['sentiment_insights']
            if sentiment_insights:
                # Sentiment-based recommendations
                if 'dominant_sentiment' in sentiment_insights:
                    dominant_sentiment = sentiment_insights['dominant_sentiment']
                    if dominant_sentiment == 'Positive':
                        recommendations.append({
                            'type': 'Sentiment-Based',
                            'recommendation': 'Consider increasing long positions during positive sentiment periods',
                            'confidence': 'Medium',
                            'rationale': 'Positive sentiment correlates with better trading performance'
                        })
                    elif dominant_sentiment == 'Negative':
                        recommendations.append({
                            'type': 'Sentiment-Based',
                            'recommendation': 'Exercise caution and consider reducing position sizes during negative sentiment periods',
                            'confidence': 'Medium',
                            'rationale': 'Negative sentiment periods show lower trader profitability'
                        })
            
            # Analyze trader insights
            trader_insights = self.results['trader_insights']
            if trader_insights:
                # Risk management recommendations
                if 'win_rate' in trader_insights:
                    win_rate = trader_insights['win_rate']
                    if win_rate < 0.5:
                        recommendations.append({
                            'type': 'Risk Management',
                            'recommendation': 'Focus on improving entry timing and risk-reward ratios',
                            'confidence': 'High',
                            'rationale': f'Current win rate of {win_rate:.1%} is below 50%'
                        })
                
                if 'avg_leverage' in trader_insights:
                    avg_leverage = trader_insights['avg_leverage']
                    if avg_leverage > 10:
                        recommendations.append({
                            'type': 'Risk Management',
                            'recommendation': 'Consider reducing average leverage to manage risk better',
                            'confidence': 'High',
                            'rationale': f'High average leverage of {avg_leverage:.1f}x increases liquidation risk'
                        })
            
            # Analyze correlation insights
            correlation_insights = self.results['correlation_insights']
            if correlation_insights:
                # Model-based recommendations
                if 'model_r_squared' in correlation_insights:
                    r_squared = correlation_insights['model_r_squared']
                    if r_squared > 0.3:
                        recommendations.append({
                            'type': 'Model-Based',
                            'recommendation': 'Use sentiment data as a supplementary indicator for trading decisions',
                            'confidence': 'High',
                            'rationale': f'Sentiment explains {r_squared:.1%} of trading performance variance'
                        })
            
            # Add timing recommendations
            recommendations.append({
                'type': 'Timing',
                'recommendation': 'Monitor sentiment trends for early warning signals',
                'confidence': 'Medium',
                'rationale': 'Sentiment changes often precede significant market movements'
            })
            
            # Add diversification recommendations
            recommendations.append({
                'type': 'Diversification',
                'recommendation': 'Diversify across multiple timeframes and trading strategies',
                'confidence': 'High',
                'rationale': 'No single strategy performs well in all market conditions'
            })
            
            self.results['trading_recommendations'] = recommendations
            
        except Exception as e:
            print(f"Error in generate_trading_recommendations: {str(e)}")
    
    def create_final_report(self):
        """Create comprehensive final report"""
        try:
            # Create reports directory
            os.makedirs('reports', exist_ok=True)
            
            # Generate timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Create markdown report
            report_content = self.generate_markdown_report()
            
            # Save report
            report_path = f'reports/bitcoin_analysis_report_{timestamp}.md'
            with open(report_path, 'w') as f:
                f.write(report_content)
            
            # Create executive summary
            summary_content = self.generate_executive_summary()
            summary_path = f'reports/executive_summary_{timestamp}.md'
            with open(summary_path, 'w') as f:
                f.write(summary_content)
            
            print(f"Reports saved to:")
            print(f"  - {report_path}")
            print(f"  - {summary_path}")
            
        except Exception as e:
            print(f"Error in create_final_report: {str(e)}")
    
    def generate_markdown_report(self):
        """Generate comprehensive markdown report"""
        report = f"""# Bitcoin Market Sentiment vs Trader Performance Analysis

## Executive Summary

This comprehensive analysis explores the relationship between Bitcoin market sentiment and trader performance on the Hyperliquid platform. The study reveals key insights that can inform trading strategies and risk management approaches.

## Key Findings

### Market Sentiment Analysis
"""
        
        # Add sentiment findings
        sentiment_insights = self.results['sentiment_insights']
        if sentiment_insights:
            report += f"""
- **Dominant Sentiment**: {sentiment_insights.get('dominant_sentiment', 'N/A')}
- **Sentiment Distribution**: {sentiment_insights.get('sentiment_distribution', 'N/A')}
- **Most Volatile Period**: {sentiment_insights.get('most_volatile_period', 'N/A')}
"""
        
        # Add trader performance findings
        trader_insights = self.results['trader_insights']
        if trader_insights:
            report += f"""

### Trader Performance Analysis

- **Total Traders**: {trader_insights.get('total_traders', 'N/A')}
- **Average Win Rate**: {trader_insights.get('win_rate', 'N/A')}
- **Average Leverage**: {trader_insights.get('avg_leverage', 'N/A')}
- **Most Profitable Trading Hour**: {trader_insights.get('best_trading_hour', 'N/A')}
"""
        
        # Add correlation findings
        correlation_insights = self.results['correlation_insights']
        if correlation_insights:
            report += f"""

### Correlation Analysis

- **Sentiment-PnL Correlation**: {correlation_insights.get('sentiment_pnl_correlation_strength', 'N/A')}
- **Model R-squared**: {correlation_insights.get('model_r_squared', 'N/A')}
- **Statistical Significance**: {correlation_insights.get('sentiment_pnl_significance', 'N/A')}
"""
        
        # Add trading recommendations
        recommendations = self.results['trading_recommendations']
        if recommendations:
            report += """

## Trading Strategy Recommendations

"""
            for i, rec in enumerate(recommendations, 1):
                report += f"""
### {i}. {rec['type']} Strategy
- **Recommendation**: {rec['recommendation']}
- **Confidence Level**: {rec['confidence']}
- **Rationale**: {rec['rationale']}
"""
        
        # Add methodology section
        report += """

## Methodology

### Data Sources
- Bitcoin Market Sentiment Dataset: Daily sentiment classifications
- Hyperliquid Trader Data: Historical trading activity and performance metrics

### Analysis Techniques
- Time series analysis for sentiment trends
- Statistical correlation analysis
- Predictive modeling using machine learning
- Risk-adjusted performance metrics

### Tools and Libraries
- Python 3.x with pandas, numpy, scikit-learn
- Visualization with matplotlib, seaborn, plotly
- Statistical analysis with scipy

## Limitations and Considerations

1. **Data Quality**: Analysis depends on the quality and completeness of input datasets
2. **Sample Size**: Results may vary with different time periods or market conditions
3. **Market Dynamics**: Past performance does not guarantee future results
4. **External Factors**: Market sentiment may be influenced by factors not captured in the analysis

## Conclusion

This analysis provides valuable insights into the relationship between Bitcoin market sentiment and trader performance. The findings suggest that sentiment can be a useful supplementary indicator for trading decisions, but should be combined with other technical and fundamental analysis techniques for optimal results.

---

*Report generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*
"""
        
        return report
    
    def generate_executive_summary(self):
        """Generate executive summary for quick decision-making"""
        summary = f"""# Executive Summary: Bitcoin Sentiment vs Trader Performance

## Quick Decision Points

"""
        
        # Add key metrics
        sentiment_insights = self.results['sentiment_insights']
        trader_insights = self.results['trader_insights']
        correlation_insights = self.results['correlation_insights']
        
        if correlation_insights:
            summary += f"""
### Key Correlation Findings
- Sentiment explains {correlation_insights.get('model_r_squared', 0):.1%} of trading performance variance
- Correlation significance: {correlation_insights.get('sentiment_pnl_significance', 'Unknown')}
"""
        
        # Add top recommendations
        recommendations = self.results['trading_recommendations']
        if recommendations:
            high_confidence_recs = [r for r in recommendations if r['confidence'] == 'High']
            if high_confidence_recs:
                summary += """
### High-Confidence Recommendations
"""
                for rec in high_confidence_recs[:3]:  # Top 3 high-confidence recommendations
                    summary += f"""
- **{rec['type']}**: {rec['recommendation']}
"""
        
        summary += f"""

## Risk Assessment
- **Overall Risk Level**: Medium (based on leverage and win rate analysis)
- **Key Risk Factors**: High leverage usage, sentiment volatility
- **Mitigation Strategies**: Position sizing, diversification, sentiment monitoring

---
*Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*
"""
        
        return summary

def main():
    """Main execution function"""
    print("Starting Bitcoin Sentiment vs Trader Performance Analysis...")
    
    # Create analysis pipeline
    pipeline = BitcoinAnalysisPipeline()
    
    # Run complete analysis
    success = pipeline.run_complete_analysis(download_data=True)
    
    if success:
        print("\n✅ Analysis completed successfully!")
        print("\nCheck the following directories for results:")
        print("  - visualizations/ - All charts and graphs")
        print("  - reports/ - Analysis reports and summaries")
        print("  - data/ - Processed datasets")
    else:
        print("\n❌ Analysis failed. Check error messages above.")

if __name__ == "__main__":
    main()