# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Quick Start

```bash
pip install -r requirements.txt
python market_analysis.py
```

## Architecture

Single-file Python application (`market_analysis.py`) built around the `MarketProbabilityAnalyzer` class that fetches market data and calculates probability statistics for SPY/QQQ price movements.

### Data Pipeline

1. **fetch_data()** - Downloads OHLCV data from Yahoo Finance via yfinance
2. **calculate_features()** - Computes technical indicators:
   - 20-day volume moving average and volume ratio
   - Previous day percentage change
   - Gap percentage (open vs previous close)
   - Consecutive up/down streak detection
3. **categorize_features()** - Bins continuous values into categorical ranges for analysis
4. **analyze_probabilities()** - Groups data by feature combinations and calculates up-day probabilities

### Key Technical Details

- First 21 rows are dropped due to NaN from 20-day moving average calculation
- yfinance returns MultiIndex columns for single tickers; code flattens them automatically
- Target variable `Today_Up` is binary: 1 if close > open, 0 otherwise
- Combined analysis requires minimum 5 samples per scenario

### Category Thresholds

- **Volume**: Low (<0.8x MA), Normal (0.8-1.2x), High (>1.2x)
- **Previous Change**: Down (<-1%), Flat (-1% to 1%), Up (>1%)
- **Gap**: Gap Down (<-0.5%), No Gap (-0.5% to 0.5%), Gap Up (>0.5%)

### Output Files

Running `main()` generates PNG visualizations in the working directory:
- `{TICKER}_probability_analysis.png` - Main probability charts
- `{TICKER}_{N}day_streak_analysis.png` - Streak analysis for N=3,4,5

## Custom Usage

```python
from market_analysis import MarketProbabilityAnalyzer

analyzer = MarketProbabilityAnalyzer('SPY', start_date='2020-01-01', end_date='2024-12-31')
results, df = analyzer.run_full_analysis()
```

To skip streak analysis or customize streak lengths:
```python
results, df = analyzer.run_full_analysis(include_streak_analysis=False)
results, df = analyzer.run_full_analysis(streak_lengths=[3, 5, 7])
```
