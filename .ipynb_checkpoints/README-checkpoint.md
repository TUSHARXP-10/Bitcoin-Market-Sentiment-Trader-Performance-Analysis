# Bitcoin Market Sentiment & Trader Performance Analysis

## Project Overview
This project analyzes the relationship between Bitcoin market sentiment (Fear & Greed Index) and trader performance data from Hyperliquid to uncover hidden patterns and deliver actionable trading insights.

## Datasets
1. **Bitcoin Market Sentiment Dataset**: Date, Classification (Fear/Greed)
2. **Historical Trader Data from Hyperliquid**: account, symbol, execution price, size, side, time, start position, event, closedPnL, leverage, etc.

## Objectives
- Explore relationship between trader performance and market sentiment
- Uncover hidden patterns in trading behavior
- Deliver insights for smarter trading strategies
- Provide data-driven recommendations

## Project Structure
```
├── data/
│   ├── bitcoin_sentiment.csv
│   ├── hyperliquid_trader_data.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_sentiment_analysis.ipynb
│   ├── 03_trader_performance.ipynb
│   ├── 04_correlation_analysis.ipynb
├── src/
│   ├── data_loader.py
│   ├── sentiment_analyzer.py
│   ├── trader_analyzer.py
│   ├── correlation_engine.py
├── visualizations/
├── requirements.txt
├── README.md
└── final_report.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. Download datasets from provided Google Drive links
2. Place them in the `data/` directory
3. Run Jupyter notebooks in order
4. Review final_report.md for insights and recommendations

## Key Findings
[To be filled after analysis]

## Trading Strategy Recommendations
[To be filled after analysis]