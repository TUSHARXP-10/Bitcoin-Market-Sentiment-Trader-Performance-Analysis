import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

class CorrelationEngine:
    """
    Correlation analysis between Bitcoin sentiment and trader performance
    """
    
    def __init__(self):
        self.sentiment_data = None
        self.trader_data = None
        self.merged_data = None
        self.correlation_results = {}
        self.predictive_models = {}
    
    def load_data(self, sentiment_df, trader_df):
        """Load sentiment and trader data"""
        self.sentiment_data = sentiment_df.copy()
        self.trader_data = trader_df.copy()
        print(f"Loaded sentiment data: {sentiment_df.shape}")
        print(f"Loaded trader data: {trader_df.shape}")
    
    def prepare_merged_dataset(self):
        """Prepare merged dataset for correlation analysis"""
        if self.sentiment_data is None or self.trader_data is None:
            print("Both sentiment and trader data must be loaded!")
            return None
        
        print("Preparing merged dataset...")
        
        # Create date columns for merging
        self.sentiment_data['date'] = pd.to_datetime(self.sentiment_data['Date']).dt.date
        self.trader_data['date'] = pd.to_datetime(self.trader_data['time']).dt.date
        
        # Aggregate trader data by date
        # Map actual column names to expected analysis columns
        agg_dict = {}
        
        # PnL data (using Closed PnL)
        if 'Closed PnL' in self.trader_data.columns:
            agg_dict['Closed PnL'] = ['sum', 'mean', 'count', 'std']
        
        # Size data (using Size USD)
        if 'Size USD' in self.trader_data.columns:
            agg_dict['Size USD'] = ['sum', 'mean']
        elif 'Size Tokens' in self.trader_data.columns:
            agg_dict['Size Tokens'] = ['sum', 'mean']
        
        # Execution price
        if 'Execution Price' in self.trader_data.columns:
            agg_dict['Execution Price'] = ['mean', 'std']
        
        trader_daily = self.trader_data.groupby('date').agg(agg_dict).reset_index()
        
        # Flatten column names
        trader_daily.columns = ['date'] + ['_'.join(col).strip() for col in trader_daily.columns[1:]]
        
        # Merge with sentiment data
        self.merged_data = pd.merge(trader_daily, self.sentiment_data, on='date', how='inner')
        
        print(f"Merged dataset shape: {self.merged_data.shape}")
        print(f"Date range: {self.merged_data['date'].min()} to {self.merged_data['date'].max()}")
        
        return self.merged_data
    
    def calculate_correlations(self):
        """Calculate correlations between sentiment and trading metrics"""
        if self.merged_data is None:
            print("Merged data must be prepared first!")
            return None
        
        print("Calculating correlations...")
        
        # Select numeric columns for correlation
        numeric_cols = self.merged_data.select_dtypes(include=[np.number]).columns
        # Remove date-related columns from correlation
        numeric_cols = [col for col in numeric_cols if 'date' not in col.lower()]
        correlation_matrix = self.merged_data[numeric_cols].corr()
        
        # Extract sentiment correlations
        if 'sentiment_numeric' in correlation_matrix.columns:
            sentiment_correlations = correlation_matrix['sentiment_numeric'].sort_values(key=abs, ascending=False)
            self.correlation_results['sentiment_correlations'] = sentiment_correlations
        
        self.correlation_results['correlation_matrix'] = correlation_matrix
        
        # Statistical significance testing
        self.test_correlation_significance()
        
        return self.correlation_results
    
    def test_correlation_significance(self):
        """Test statistical significance of correlations"""
        if self.merged_data is None:
            return None
        
        print("Testing correlation significance...")
        
        significance_results = {}
        
        # Test correlations with sentiment
        if 'sentiment_numeric' in self.merged_data.columns:
            sentiment_col = 'sentiment_numeric'
            
            for col in self.merged_data.select_dtypes(include=[np.number]).columns:
                if col != sentiment_col and col != 'date':
                    # Remove NaN values
                    clean_data = self.merged_data[[sentiment_col, col]].dropna()
                    
                    if len(clean_data) > 10:  # Minimum sample size
                        corr_coef, p_value = stats.pearsonr(clean_data[sentiment_col], clean_data[col])
                        significance_results[col] = {
                            'correlation': corr_coef,
                            'p_value': p_value,
                            'significant': p_value < 0.05
                        }
        
        self.correlation_results['significance_tests'] = significance_results
        return significance_results
    
    def build_predictive_models(self):
        """Build predictive models to forecast trading performance from sentiment"""
        if self.merged_data is None:
            print("Merged data must be prepared first!")
            return None
        
        print("Building predictive models...")
        
        # Prepare features and targets
        feature_cols = ['sentiment_numeric']
        # Map actual column names to analysis targets
        target_cols = []
        for col in self.merged_data.columns:
            if any(keyword in col.lower() for keyword in ['pnl', 'profit', 'size', 'volume']):
                target_cols.append(col)
        
        # Available target columns
        available_targets = [col for col in target_cols if col in self.merged_data.columns]
        
        if not available_targets:
            print("No suitable target variables found!")
            return None
        
        models = {}
        
        for target in available_targets:
            # Prepare data
            model_data = self.merged_data[feature_cols + [target]].dropna()
            
            if len(model_data) < 10:
                continue
            
            X = model_data[feature_cols].values
            y = model_data[target].values
            
            # Split data (simple approach)
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # Train models
            # Linear Regression
            lr_model = LinearRegression()
            lr_model.fit(X_train, y_train)
            lr_pred = lr_model.predict(X_test)
            lr_r2 = r2_score(y_test, lr_pred)
            lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
            
            # Random Forest
            rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
            rf_model.fit(X_train, y_train)
            rf_pred = rf_model.predict(X_test)
            rf_r2 = r2_score(y_test, rf_pred)
            rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
            
            models[target] = {
                'linear_regression': {
                    'model': lr_model,
                    'r2_score': lr_r2,
                    'rmse': lr_rmse,
                    'predictions': lr_pred
                },
                'random_forest': {
                    'model': rf_model,
                    'r2_score': rf_r2,
                    'rmse': rf_rmse,
                    'predictions': rf_pred,
                    'feature_importance': dict(zip(feature_cols, rf_model.feature_importances_))
                },
                'actual_values': y_test
            }
        
        self.predictive_models = models
        return models
    
    def create_correlation_visualizations(self, save_path='visualizations/'):
        """Create correlation analysis visualizations"""
        if self.correlation_results is None:
            print("Correlations must be calculated first!")
            return None
        
        print("Creating correlation visualizations...")
        
        # Create directory if it doesn't exist
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 1. Correlation heatmap
        plt.figure(figsize=(14, 12))
        correlation_matrix = self.correlation_results['correlation_matrix']
        
        # Remove perfect correlations and select top correlations
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix: Sentiment vs Trading Performance', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{save_path}correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Sentiment correlations bar chart
        if 'sentiment_correlations' in self.correlation_results:
            plt.figure(figsize=(12, 8))
            sentiment_corr = self.correlation_results['sentiment_correlations']
            
            # Filter out sentiment with itself and date columns
            sentiment_corr = sentiment_corr[~sentiment_corr.index.isin(['sentiment_numeric', 'date'])]
            
            colors = ['red' if x < 0 else 'green' for x in sentiment_corr.values]
            plt.barh(range(len(sentiment_corr)), sentiment_corr.values, color=colors, alpha=0.7)
            plt.yticks(range(len(sentiment_corr)), sentiment_corr.index, rotation=0)
            plt.xlabel('Correlation with Sentiment')
            plt.title('Trading Metrics Correlation with Bitcoin Sentiment', fontsize=16, fontweight='bold')
            plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{save_path}sentiment_correlations.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Scatter plots for significant correlations
        if 'significance_tests' in self.correlation_results:
            significant_correlations = {k: v for k, v in self.correlation_results['significance_tests'].items() 
                                      if v['significant'] and abs(v['correlation']) > 0.1}
            
            if significant_correlations:
                n_plots = min(len(significant_correlations), 6)  # Limit to 6 plots
                fig, axes = plt.subplots(2, 3, figsize=(18, 12))
                axes = axes.flatten()
                
                for i, (metric, stats) in enumerate(list(significant_correlations.items())[:n_plots]):
                    clean_data = self.merged_data[['sentiment_numeric', metric]].dropna()
                    
                    axes[i].scatter(clean_data['sentiment_numeric'], clean_data[metric], 
                                   alpha=0.6, color='blue', s=30)
                    
                    # Add trend line
                    z = np.polyfit(clean_data['sentiment_numeric'], clean_data[metric], 1)
                    p = np.poly1d(z)
                    axes[i].plot(clean_data['sentiment_numeric'], p(clean_data['sentiment_numeric']), 
                                "r--", alpha=0.8, linewidth=2)
                    
                    axes[i].set_xlabel('Sentiment Score')
                    axes[i].set_ylabel(metric.replace('_', ' ').title())
                    axes[i].set_title(f'Correlation: {stats["correlation"]:.3f}\np-value: {stats["p_value"]:.4f}')
                    axes[i].grid(True, alpha=0.3)
                
                # Hide unused subplots
                for j in range(n_plots, 6):
                    axes[j].set_visible(False)
                
                plt.suptitle('Significant Correlations: Sentiment vs Trading Metrics', 
                           fontsize=16, fontweight='bold')
                plt.tight_layout()
                plt.savefig(f'{save_path}significant_correlations_scatter.png', dpi=300, bbox_inches='tight')
                plt.close()
        
        # 4. Model performance visualization
        if self.predictive_models:
            self.create_model_visualizations(save_path)
        
        print(f"Correlation visualizations saved to {save_path}")
        return True
    
    def create_model_visualizations(self, save_path):
        """Create predictive model performance visualizations"""
        if not self.predictive_models:
            print("No predictive models available!")
            return None
        
        plt.figure(figsize=(15, 10))
        
        n_models = len(self.predictive_models)
        fig, axes = plt.subplots(2, n_models, figsize=(6*n_models, 12))
        
        if n_models == 1:
            axes = axes.reshape(2, 1)
        
        for i, (target, models) in enumerate(self.predictive_models.items()):
            actual = models['actual_values']
            
            # Linear Regression predictions
            lr_pred = models['linear_regression']['predictions']
            lr_r2 = models['linear_regression']['r2_score']
            
            # Random Forest predictions
            rf_pred = models['random_forest']['predictions']
            rf_r2 = models['random_forest']['r2_score']
            
            # Plot Linear Regression
            axes[0, i].scatter(actual, lr_pred, alpha=0.6, color='blue', s=30)
            axes[0, i].plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
            axes[0, i].set_xlabel('Actual Values')
            axes[0, i].set_ylabel('Predicted Values')
            axes[0, i].set_title(f'Linear Regression: {target}\nR² = {lr_r2:.3f}')
            axes[0, i].grid(True, alpha=0.3)
            
            # Plot Random Forest
            axes[1, i].scatter(actual, rf_pred, alpha=0.6, color='green', s=30)
            axes[1, i].plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
            axes[1, i].set_xlabel('Actual Values')
            axes[1, i].set_ylabel('Predicted Values')
            axes[1, i].set_title(f'Random Forest: {target}\nR² = {rf_r2:.3f}')
            axes[1, i].grid(True, alpha=0.3)
        
        plt.suptitle('Predictive Model Performance: Sentiment → Trading Performance', 
                   fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{save_path}model_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def get_correlation_insights(self):
        """Generate key insights from correlation analysis"""
        if self.correlation_results is None:
            print("Correlations must be calculated first!")
            return None
        
        insights = {}
        
        # Strongest correlations
        if 'sentiment_correlations' in self.correlation_results:
            sentiment_corr = self.correlation_results['sentiment_correlations']
            sentiment_corr = sentiment_corr[~sentiment_corr.index.isin(['sentiment_numeric', 'date'])]
            
            insights['strongest_positive_correlation'] = sentiment_corr[sentiment_corr > 0].iloc[0] if any(sentiment_corr > 0) else None
            insights['strongest_negative_correlation'] = sentiment_corr[sentiment_corr < 0].iloc[0] if any(sentiment_corr < 0) else None
        
        # Significant correlations
        if 'significance_tests' in self.correlation_results:
            significant = {k: v for k, v in self.correlation_results['significance_tests'].items() if v['significant']}
            insights['significant_correlations_count'] = len(significant)
            insights['significant_correlations'] = significant
        
        # Model performance
        if self.predictive_models:
            model_performance = {}
            for target, models in self.predictive_models.items():
                model_performance[target] = {
                    'linear_regression_r2': models['linear_regression']['r2_score'],
                    'random_forest_r2': models['random_forest']['r2_score']
                }
            insights['model_performance'] = model_performance
        
        # Data coverage
        if self.merged_data is not None:
            insights['merged_data_points'] = len(self.merged_data)
            insights['date_range_days'] = (self.merged_data['date'].max() - self.merged_data['date'].min()).days
        
        return insights

# Example usage
if __name__ == "__main__":
    from data_loader import DataLoader
    from data_preprocessor import DataPreprocessor
    
    # Load and preprocess data
    loader = DataLoader()
    sentiment_df = loader.load_sentiment_data()
    trader_df = loader.load_trader_data()
    
    preprocessor = DataPreprocessor()
    sentiment_clean = preprocessor.preprocess_sentiment_data(sentiment_df)
    trader_clean = preprocessor.preprocess_trader_data(trader_df)
    
    # Correlation analysis
    engine = CorrelationEngine()
    engine.load_data(sentiment_clean, trader_clean)
    engine.prepare_merged_dataset()
    engine.calculate_correlations()
    engine.build_predictive_models()
    engine.create_correlation_visualizations()
    
    # Get insights
    insights = engine.get_correlation_insights()
    print("\n=== CORRELATION INSIGHTS ===")
    for key, value in insights.items():
        print(f"{key}: {value}")