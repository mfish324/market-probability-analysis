# Market Probability Analysis

This program analyzes the probability of SPY and QQQ rising or falling based on technical indicators.

## Features Analyzed
1. Previous day's volume relative to 20-day moving average
2. Previous day's percentage change
3. Gap up/down on the current day

## Installation

Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the analysis for both SPY and QQQ:
```bash
python market_analysis.py
```

### Custom Analysis

You can also use the MarketProbabilityAnalyzer class for custom analysis:

```python
from market_analysis import MarketProbabilityAnalyzer

# Analyze SPY for a specific date range
analyzer = MarketProbabilityAnalyzer('SPY', start_date='2020-01-01', end_date='2024-12-31')
results, df = analyzer.run_full_analysis()

# Access the data
print(df.head())
```

## Output

The program generates:
- Console output with detailed probability statistics
- PNG visualization files for each ticker (SPY_probability_analysis.png, QQQ_probability_analysis.png)

## Interpretation

The analysis shows:
- Individual effects of volume, previous day change, and gaps
- Combined effects of all three factors
- Highest and lowest probability scenarios
- Visual charts showing probability distributions

