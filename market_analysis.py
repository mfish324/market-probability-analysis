"""
Market Probability Analysis
Analyzes the probability of SPY/QQQ rising or falling based on:
1. Previous day's volume relative to 20-day MA
2. Previous day's % change
3. Gap up/down on the current day
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


class MarketProbabilityAnalyzer:
    def __init__(self, ticker: str, start_date: str = None, end_date: str = None):
        """
        Initialize the analyzer for a given ticker.

        Args:
            ticker: Stock ticker symbol (e.g., 'SPY', 'QQQ')
            start_date: Start date for analysis (YYYY-MM-DD). Defaults to 2020-08-01.
            end_date: End date for analysis (YYYY-MM-DD). Defaults to today.
        """
        self.ticker = ticker
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.start_date = start_date or '2020-08-01'
        self.data = None
        self.features = None

    def fetch_data(self) -> pd.DataFrame:
        """Fetch historical data from Yahoo Finance."""
        print(f"Fetching data for {self.ticker} from {self.start_date} to {self.end_date}...")
        self.data = yf.download(self.ticker, start=self.start_date, end=self.end_date, progress=False)

        # Flatten column names if MultiIndex (happens with single ticker downloads in newer yfinance versions)
        if isinstance(self.data.columns, pd.MultiIndex):
            self.data.columns = self.data.columns.get_level_values(0)

        print(f"Retrieved {len(self.data)} trading days of data")
        return self.data

    def calculate_features(self) -> pd.DataFrame:
        """Calculate all required features for analysis."""
        df = self.data.copy()

        # Calculate 20-day moving average of volume
        df['Volume_MA20'] = df['Volume'].rolling(window=20).mean()

        # Previous day's volume relative to 20-day MA (as ratio)
        df['Prev_Volume_Ratio'] = df['Volume'].shift(1) / df['Volume_MA20'].shift(1)

        # Previous day's % change
        df['Prev_Day_Change_Pct'] = ((df['Close'].shift(1) - df['Close'].shift(2)) / df['Close'].shift(2)) * 100

        # Gap up/down (difference between today's open and yesterday's close)
        df['Gap_Pct'] = ((df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)) * 100

        # Today's outcome (target variable): 1 if close > open, 0 if close < open
        df['Today_Up'] = (df['Close'] > df['Open']).astype(int)

        # Today's change percentage
        df['Today_Change_Pct'] = ((df['Close'] - df['Open']) / df['Open']) * 100

        # Calculate daily close-to-close change for streak detection
        df['Daily_Close_Change'] = df['Close'].pct_change() * 100
        df['Day_Up'] = (df['Daily_Close_Change'] > 0).astype(int)
        df['Day_Down'] = (df['Daily_Close_Change'] < 0).astype(int)

        # Calculate consecutive streak (positive = up days, negative = down days)
        df['Streak'] = self._calculate_streak(df['Day_Up'], df['Day_Down'])

        # Identify if we're in a 3+, 4+, or 5+ day up or down streak
        df['In_3Day_Up_Streak'] = (df['Streak'] >= 3).astype(int)
        df['In_3Day_Down_Streak'] = (df['Streak'] <= -3).astype(int)
        df['In_4Day_Up_Streak'] = (df['Streak'] >= 4).astype(int)
        df['In_4Day_Down_Streak'] = (df['Streak'] <= -4).astype(int)
        df['In_5Day_Up_Streak'] = (df['Streak'] >= 5).astype(int)
        df['In_5Day_Down_Streak'] = (df['Streak'] <= -5).astype(int)

        # Drop rows with NaN values (first 21 days will have NaN due to moving average)
        df = df.dropna()

        self.features = df
        return df

    def _calculate_streak(self, up_days: pd.Series, down_days: pd.Series) -> pd.Series:
        """Calculate consecutive streak of up/down days."""
        streak = pd.Series(0, index=up_days.index)
        current_streak = 0

        for i in range(len(up_days)):
            if up_days.iloc[i] == 1:
                current_streak = current_streak + 1 if current_streak >= 0 else 1
            elif down_days.iloc[i] == 1:
                current_streak = current_streak - 1 if current_streak <= 0 else -1
            else:  # Flat day
                current_streak = 0
            streak.iloc[i] = current_streak

        return streak

    def categorize_features(self) -> pd.DataFrame:
        """Categorize continuous features into bins for analysis."""
        df = self.features.copy()

        # Categorize volume ratio
        df['Volume_Category'] = pd.cut(df['Prev_Volume_Ratio'],
                                       bins=[0, 0.8, 1.2, np.inf],
                                       labels=['Low (<0.8x)', 'Normal (0.8-1.2x)', 'High (>1.2x)'])

        # Categorize previous day change
        df['Prev_Change_Category'] = pd.cut(df['Prev_Day_Change_Pct'],
                                            bins=[-np.inf, -1, 1, np.inf],
                                            labels=['Down (< -1%)', 'Flat (-1% to 1%)', 'Up (> 1%)'])

        # Categorize gap
        df['Gap_Category'] = pd.cut(df['Gap_Pct'],
                                    bins=[-np.inf, -0.5, 0.5, np.inf],
                                    labels=['Gap Down (< -0.5%)', 'No Gap (-0.5% to 0.5%)', 'Gap Up (> 0.5%)'])

        return df

    def analyze_probabilities(self) -> Dict:
        """Analyze probabilities based on different feature combinations."""
        df = self.categorize_features()

        results = {}

        # 1. Individual feature analysis
        print(f"\n{'='*70}")
        print(f"PROBABILITY ANALYSIS FOR {self.ticker}")
        print(f"{'='*70}")

        # Volume analysis
        print("\n1. PREVIOUS DAY VOLUME (relative to 20-day MA)")
        print("-" * 70)
        volume_probs = df.groupby('Volume_Category')['Today_Up'].agg(['mean', 'count'])
        volume_probs['probability'] = volume_probs['mean'] * 100
        results['volume'] = volume_probs
        for idx, row in volume_probs.iterrows():
            print(f"   {idx:20s}: {row['probability']:5.2f}% up | Sample size: {int(row['count']):4d}")

        # Previous day change analysis
        print("\n2. PREVIOUS DAY % CHANGE")
        print("-" * 70)
        prev_change_probs = df.groupby('Prev_Change_Category')['Today_Up'].agg(['mean', 'count'])
        prev_change_probs['probability'] = prev_change_probs['mean'] * 100
        results['prev_change'] = prev_change_probs
        for idx, row in prev_change_probs.iterrows():
            print(f"   {idx:20s}: {row['probability']:5.2f}% up | Sample size: {int(row['count']):4d}")

        # Gap analysis
        print("\n3. GAP (Today's open vs Yesterday's close)")
        print("-" * 70)
        gap_probs = df.groupby('Gap_Category')['Today_Up'].agg(['mean', 'count'])
        gap_probs['probability'] = gap_probs['mean'] * 100
        results['gap'] = gap_probs
        for idx, row in gap_probs.iterrows():
            print(f"   {idx:25s}: {row['probability']:5.2f}% up | Sample size: {int(row['count']):4d}")

        # 2. Combined feature analysis
        print("\n4. COMBINED ANALYSIS (All Three Factors)")
        print("-" * 70)
        combined = df.groupby(['Volume_Category', 'Prev_Change_Category', 'Gap_Category'])['Today_Up'].agg(['mean', 'count'])
        combined['probability'] = combined['mean'] * 100
        combined = combined.sort_values('probability', ascending=False)
        results['combined'] = combined

        print("\nTop 10 Highest Probability Scenarios:")
        for idx, row in combined.head(10).iterrows():
            if row['count'] >= 5:  # Only show if we have enough samples
                vol, prev, gap = idx
                print(f"   Vol: {vol:15s} | Prev: {prev:15s} | Gap: {gap:25s}")
                print(f"   → Probability: {row['probability']:5.2f}% up | Sample size: {int(row['count']):3d}\n")

        print("\nTop 10 Lowest Probability Scenarios:")
        for idx, row in combined.tail(10).iterrows():
            if row['count'] >= 5:
                vol, prev, gap = idx
                print(f"   Vol: {vol:15s} | Prev: {prev:15s} | Gap: {gap:25s}")
                print(f"   → Probability: {row['probability']:5.2f}% up | Sample size: {int(row['count']):3d}\n")

        return results, df

    def analyze_streak_probabilities(self, streak_length: int = 3) -> Dict:
        """Analyze probabilities when in a N+ day up or down streak.

        Args:
            streak_length: Minimum number of consecutive days (3, 4, or 5)
        """
        df = self.categorize_features()

        print(f"\n{'='*70}")
        print(f"{streak_length}-DAY STREAK ANALYSIS FOR {self.ticker}")
        print(f"Analysis of probabilities after {streak_length}+ consecutive up/down days")
        print(f"{'='*70}")

        results = {}

        # Overall streak statistics
        up_col = f'In_{streak_length}Day_Up_Streak'
        down_col = f'In_{streak_length}Day_Down_Streak'
        up_streak_days = df[df[up_col] == 1]
        down_streak_days = df[df[down_col] == 1]

        print(f"\n{'='*70}")
        print("OVERALL STREAK STATISTICS")
        print(f"{'='*70}")
        print(f"Days in {streak_length}+ day up streak: {len(up_streak_days)} ({len(up_streak_days)/len(df)*100:.1f}% of all days)")
        print(f"Days in {streak_length}+ day down streak: {len(down_streak_days)} ({len(down_streak_days)/len(df)*100:.1f}% of all days)")

        # Analyze what happens AFTER being in a N+ day up streak
        if len(up_streak_days) > 0:
            print(f"\n{'='*70}")
            print(f"AFTER {streak_length}+ CONSECUTIVE UP DAYS")
            print(f"{'='*70}")
            up_streak_prob = up_streak_days['Today_Up'].mean() * 100
            print(f"\nOverall probability of up day: {up_streak_prob:.2f}%")
            print(f"Sample size: {len(up_streak_days)} days")

            # Break down by our other features
            print("\n--- By Volume Category ---")
            up_by_vol = up_streak_days.groupby('Volume_Category')['Today_Up'].agg(['mean', 'count'])
            up_by_vol['probability'] = up_by_vol['mean'] * 100
            for idx, row in up_by_vol.iterrows():
                print(f"   {idx:20s}: {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}")

            print("\n--- By Previous Day Change ---")
            up_by_prev = up_streak_days.groupby('Prev_Change_Category')['Today_Up'].agg(['mean', 'count'])
            up_by_prev['probability'] = up_by_prev['mean'] * 100
            for idx, row in up_by_prev.iterrows():
                print(f"   {idx:20s}: {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}")

            print("\n--- By Gap Category ---")
            up_by_gap = up_streak_days.groupby('Gap_Category')['Today_Up'].agg(['mean', 'count'])
            up_by_gap['probability'] = up_by_gap['mean'] * 100
            for idx, row in up_by_gap.iterrows():
                print(f"   {idx:25s}: {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}")

            # Best/worst scenarios during up streak
            print("\n--- Top 5 Best Scenarios (During Up Streak) ---")
            up_combined = up_streak_days.groupby(['Volume_Category', 'Prev_Change_Category', 'Gap_Category'])['Today_Up'].agg(['mean', 'count'])
            up_combined['probability'] = up_combined['mean'] * 100
            up_combined = up_combined[up_combined['count'] >= 3].sort_values('probability', ascending=False)
            for idx, row in up_combined.head(5).iterrows():
                vol, prev, gap = idx
                print(f"   Vol: {vol:15s} | Prev: {prev:15s} | Gap: {gap:25s}")
                print(f"   → {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}\n")

            results['up_streak'] = {
                'overall': up_streak_prob,
                'by_volume': up_by_vol,
                'by_prev_change': up_by_prev,
                'by_gap': up_by_gap,
                'combined': up_combined
            }

        # Analyze what happens AFTER being in a N+ day down streak
        if len(down_streak_days) > 0:
            print(f"\n{'='*70}")
            print(f"AFTER {streak_length}+ CONSECUTIVE DOWN DAYS")
            print(f"{'='*70}")
            down_streak_prob = down_streak_days['Today_Up'].mean() * 100
            print(f"\nOverall probability of up day: {down_streak_prob:.2f}%")
            print(f"Sample size: {len(down_streak_days)} days")

            # Break down by our other features
            print("\n--- By Volume Category ---")
            down_by_vol = down_streak_days.groupby('Volume_Category')['Today_Up'].agg(['mean', 'count'])
            down_by_vol['probability'] = down_by_vol['mean'] * 100
            for idx, row in down_by_vol.iterrows():
                print(f"   {idx:20s}: {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}")

            print("\n--- By Previous Day Change ---")
            down_by_prev = down_streak_days.groupby('Prev_Change_Category')['Today_Up'].agg(['mean', 'count'])
            down_by_prev['probability'] = down_by_prev['mean'] * 100
            for idx, row in down_by_prev.iterrows():
                print(f"   {idx:20s}: {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}")

            print("\n--- By Gap Category ---")
            down_by_gap = down_streak_days.groupby('Gap_Category')['Today_Up'].agg(['mean', 'count'])
            down_by_gap['probability'] = down_by_gap['mean'] * 100
            for idx, row in down_by_gap.iterrows():
                print(f"   {idx:25s}: {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}")

            # Best/worst scenarios during down streak
            print("\n--- Top 5 Best Scenarios (During Down Streak) ---")
            down_combined = down_streak_days.groupby(['Volume_Category', 'Prev_Change_Category', 'Gap_Category'])['Today_Up'].agg(['mean', 'count'])
            down_combined['probability'] = down_combined['mean'] * 100
            down_combined = down_combined[down_combined['count'] >= 3].sort_values('probability', ascending=False)
            for idx, row in down_combined.head(5).iterrows():
                vol, prev, gap = idx
                print(f"   Vol: {vol:15s} | Prev: {prev:15s} | Gap: {gap:25s}")
                print(f"   → {row['probability']:5.2f}% up | Sample: {int(row['count']):3d}\n")

            results['down_streak'] = {
                'overall': down_streak_prob,
                'by_volume': down_by_vol,
                'by_prev_change': down_by_prev,
                'by_gap': down_by_gap,
                'combined': down_combined
            }

        return results, df

    def create_visualizations(self, results: Dict, df: pd.DataFrame):
        """Create visualizations of the probability analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'{self.ticker} - Probability Analysis', fontsize=16, fontweight='bold')

        # 1. Volume ratio effect
        ax1 = axes[0, 0]
        volume_data = results['volume']['probability']
        colors = ['#d62728' if p < 50 else '#2ca02c' for p in volume_data]
        bars1 = ax1.bar(range(len(volume_data)), volume_data, color=colors, alpha=0.7)
        ax1.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax1.set_xlabel('Volume Category')
        ax1.set_ylabel('Probability of Up Day (%)')
        ax1.set_title('Effect of Previous Day Volume')
        ax1.set_xticks(range(len(volume_data)))
        ax1.set_xticklabels(volume_data.index, rotation=15, ha='right')
        ax1.set_ylim(0, 100)
        for i, (bar, val) in enumerate(zip(bars1, volume_data)):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

        # 2. Previous day change effect
        ax2 = axes[0, 1]
        prev_change_data = results['prev_change']['probability']
        colors = ['#d62728' if p < 50 else '#2ca02c' for p in prev_change_data]
        bars2 = ax2.bar(range(len(prev_change_data)), prev_change_data, color=colors, alpha=0.7)
        ax2.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.set_xlabel('Previous Day Change Category')
        ax2.set_ylabel('Probability of Up Day (%)')
        ax2.set_title('Effect of Previous Day % Change')
        ax2.set_xticks(range(len(prev_change_data)))
        ax2.set_xticklabels(prev_change_data.index, rotation=15, ha='right')
        ax2.set_ylim(0, 100)
        for i, (bar, val) in enumerate(zip(bars2, prev_change_data)):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

        # 3. Gap effect
        ax3 = axes[1, 0]
        gap_data = results['gap']['probability']
        colors = ['#d62728' if p < 50 else '#2ca02c' for p in gap_data]
        bars3 = ax3.bar(range(len(gap_data)), gap_data, color=colors, alpha=0.7)
        ax3.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax3.set_xlabel('Gap Category')
        ax3.set_ylabel('Probability of Up Day (%)')
        ax3.set_title('Effect of Opening Gap')
        ax3.set_xticks(range(len(gap_data)))
        ax3.set_xticklabels(gap_data.index, rotation=15, ha='right')
        ax3.set_ylim(0, 100)
        for i, (bar, val) in enumerate(zip(bars3, gap_data)):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

        # 4. Heatmap of combined effects (simplified view)
        ax4 = axes[1, 1]
        pivot_data = df.groupby(['Prev_Change_Category', 'Gap_Category'])['Today_Up'].mean() * 100
        pivot_table = pivot_data.unstack()
        sns.heatmap(pivot_table, annot=True, fmt='.1f', cmap='RdYlGn', center=50,
                   ax=ax4, cbar_kws={'label': 'Probability of Up Day (%)'},
                   vmin=30, vmax=70)
        ax4.set_title('Combined Effect: Previous Day Change & Gap')
        ax4.set_xlabel('Gap Category')
        ax4.set_ylabel('Previous Day Change')

        plt.tight_layout()
        filename = f'{self.ticker}_probability_analysis.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\n{'='*70}")
        print(f"Visualization saved as: {filename}")
        print(f"{'='*70}")
        plt.close()

        return filename

    def create_streak_visualizations(self, streak_results: Dict, df: pd.DataFrame, streak_length: int = 3):
        """Create visualizations specifically for streak analysis.

        Args:
            streak_results: Results from analyze_streak_probabilities
            df: DataFrame with categorized features
            streak_length: Minimum number of consecutive days (3, 4, or 5)
        """
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle(f'{self.ticker} - Streak Analysis ({streak_length}+ Consecutive Days)', fontsize=16, fontweight='bold')

        # Check if we have both up and down streak data
        has_up_streak = 'up_streak' in streak_results
        has_down_streak = 'down_streak' in streak_results

        if has_up_streak:
            up_data = streak_results['up_streak']

            # 1. Up Streak - Volume Effect
            ax1 = axes[0, 0]
            vol_data = up_data['by_volume']['probability']
            vol_counts = up_data['by_volume']['count']
            colors = ['#d62728' if p < 50 else '#2ca02c' for p in vol_data]
            bars1 = ax1.bar(range(len(vol_data)), vol_data, color=colors, alpha=0.7)
            ax1.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax1.axhline(y=up_data['overall'], color='blue', linestyle=':', linewidth=2, label=f"Overall: {up_data['overall']:.1f}%")
            ax1.set_xlabel('Volume Category')
            ax1.set_ylabel('Probability of Up Day (%)')
            ax1.set_title(f'After {streak_length}+ Up Days: Volume Effect')
            ax1.set_xticks(range(len(vol_data)))
            ax1.set_xticklabels(vol_data.index, rotation=15, ha='right')
            ax1.set_ylim(0, 100)
            ax1.legend()
            for bar, val, count in zip(bars1, vol_data, vol_counts):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.1f}%\n(n={int(count)})', ha='center', va='bottom', fontweight='bold', fontsize=9)

            # 2. Up Streak - Previous Change Effect
            ax2 = axes[0, 1]
            prev_data = up_data['by_prev_change']['probability']
            prev_counts = up_data['by_prev_change']['count']
            colors = ['#d62728' if p < 50 else '#2ca02c' for p in prev_data]
            bars2 = ax2.bar(range(len(prev_data)), prev_data, color=colors, alpha=0.7)
            ax2.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax2.axhline(y=up_data['overall'], color='blue', linestyle=':', linewidth=2, label=f"Overall: {up_data['overall']:.1f}%")
            ax2.set_xlabel('Previous Day Change')
            ax2.set_ylabel('Probability of Up Day (%)')
            ax2.set_title(f'After {streak_length}+ Up Days: Prev Change Effect')
            ax2.set_xticks(range(len(prev_data)))
            ax2.set_xticklabels(prev_data.index, rotation=15, ha='right')
            ax2.set_ylim(0, 100)
            ax2.legend()
            for bar, val, count in zip(bars2, prev_data, prev_counts):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.1f}%\n(n={int(count)})', ha='center', va='bottom', fontweight='bold', fontsize=9)

            # 3. Up Streak - Gap Effect
            ax3 = axes[0, 2]
            gap_data = up_data['by_gap']['probability']
            gap_counts = up_data['by_gap']['count']
            colors = ['#d62728' if p < 50 else '#2ca02c' for p in gap_data]
            bars3 = ax3.bar(range(len(gap_data)), gap_data, color=colors, alpha=0.7)
            ax3.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax3.axhline(y=up_data['overall'], color='blue', linestyle=':', linewidth=2, label=f"Overall: {up_data['overall']:.1f}%")
            ax3.set_xlabel('Gap Category')
            ax3.set_ylabel('Probability of Up Day (%)')
            ax3.set_title(f'After {streak_length}+ Up Days: Gap Effect')
            ax3.set_xticks(range(len(gap_data)))
            ax3.set_xticklabels(gap_data.index, rotation=15, ha='right')
            ax3.set_ylim(0, 100)
            ax3.legend()
            for bar, val, count in zip(bars3, gap_data, gap_counts):
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.1f}%\n(n={int(count)})', ha='center', va='bottom', fontweight='bold', fontsize=9)

        if has_down_streak:
            down_data = streak_results['down_streak']

            # 4. Down Streak - Volume Effect
            ax4 = axes[1, 0]
            vol_data = down_data['by_volume']['probability']
            vol_counts = down_data['by_volume']['count']
            colors = ['#d62728' if p < 50 else '#2ca02c' for p in vol_data]
            bars4 = ax4.bar(range(len(vol_data)), vol_data, color=colors, alpha=0.7)
            ax4.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax4.axhline(y=down_data['overall'], color='blue', linestyle=':', linewidth=2, label=f"Overall: {down_data['overall']:.1f}%")
            ax4.set_xlabel('Volume Category')
            ax4.set_ylabel('Probability of Up Day (%)')
            ax4.set_title(f'After {streak_length}+ Down Days: Volume Effect')
            ax4.set_xticks(range(len(vol_data)))
            ax4.set_xticklabels(vol_data.index, rotation=15, ha='right')
            ax4.set_ylim(0, 100)
            ax4.legend()
            for bar, val, count in zip(bars4, vol_data, vol_counts):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.1f}%\n(n={int(count)})', ha='center', va='bottom', fontweight='bold', fontsize=9)

            # 5. Down Streak - Previous Change Effect
            ax5 = axes[1, 1]
            prev_data = down_data['by_prev_change']['probability']
            prev_counts = down_data['by_prev_change']['count']
            colors = ['#d62728' if p < 50 else '#2ca02c' for p in prev_data]
            bars5 = ax5.bar(range(len(prev_data)), prev_data, color=colors, alpha=0.7)
            ax5.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax5.axhline(y=down_data['overall'], color='blue', linestyle=':', linewidth=2, label=f"Overall: {down_data['overall']:.1f}%")
            ax5.set_xlabel('Previous Day Change')
            ax5.set_ylabel('Probability of Up Day (%)')
            ax5.set_title(f'After {streak_length}+ Down Days: Prev Change Effect')
            ax5.set_xticks(range(len(prev_data)))
            ax5.set_xticklabels(prev_data.index, rotation=15, ha='right')
            ax5.set_ylim(0, 100)
            ax5.legend()
            for bar, val, count in zip(bars5, prev_data, prev_counts):
                ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.1f}%\n(n={int(count)})', ha='center', va='bottom', fontweight='bold', fontsize=9)

            # 6. Down Streak - Gap Effect
            ax6 = axes[1, 2]
            gap_data = down_data['by_gap']['probability']
            gap_counts = down_data['by_gap']['count']
            colors = ['#d62728' if p < 50 else '#2ca02c' for p in gap_data]
            bars6 = ax6.bar(range(len(gap_data)), gap_data, color=colors, alpha=0.7)
            ax6.axhline(y=50, color='black', linestyle='--', linewidth=1, alpha=0.5)
            ax6.axhline(y=down_data['overall'], color='blue', linestyle=':', linewidth=2, label=f"Overall: {down_data['overall']:.1f}%")
            ax6.set_xlabel('Gap Category')
            ax6.set_ylabel('Probability of Up Day (%)')
            ax6.set_title(f'After {streak_length}+ Down Days: Gap Effect')
            ax6.set_xticks(range(len(gap_data)))
            ax6.set_xticklabels(gap_data.index, rotation=15, ha='right')
            ax6.set_ylim(0, 100)
            ax6.legend()
            for bar, val, count in zip(bars6, gap_data, gap_counts):
                ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f'{val:.1f}%\n(n={int(count)})', ha='center', va='bottom', fontweight='bold', fontsize=9)

        plt.tight_layout()
        filename = f'{self.ticker}_{streak_length}day_streak_analysis.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"\nStreak visualization saved as: {filename}")
        plt.close()

        return filename

    def generate_summary_stats(self, df: pd.DataFrame):
        """Generate summary statistics for the dataset."""
        print(f"\n{'='*70}")
        print("SUMMARY STATISTICS")
        print(f"{'='*70}")
        print(f"Total trading days analyzed: {len(df)}")
        print(f"Date range: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}")
        print(f"\nOverall probability of up day: {df['Today_Up'].mean() * 100:.2f}%")
        print(f"Average daily change: {df['Today_Change_Pct'].mean():.3f}%")
        print(f"Average gap: {df['Gap_Pct'].mean():.3f}%")
        print(f"Average volume ratio: {df['Prev_Volume_Ratio'].mean():.3f}x")
        print(f"{'='*70}\n")

    def run_full_analysis(self, include_streak_analysis: bool = True, streak_lengths: list = [3, 4, 5]):
        """Run the complete analysis pipeline.

        Args:
            include_streak_analysis: Whether to include streak analysis (default: True)
            streak_lengths: List of streak lengths to analyze (default: [3, 4, 5])
        """
        # Fetch data
        self.fetch_data()

        # Calculate features
        self.calculate_features()

        # Analyze probabilities
        results, df = self.analyze_probabilities()

        # Generate summary statistics
        self.generate_summary_stats(df)

        # Create visualizations
        self.create_visualizations(results, df)

        # Streak analysis for multiple streak lengths
        if include_streak_analysis:
            results['streaks'] = {}
            for length in streak_lengths:
                print(f"\n{'='*70}")
                print(f"Running {length}-day streak analysis...")
                print(f"{'='*70}")
                streak_results, streak_df = self.analyze_streak_probabilities(streak_length=length)
                self.create_streak_visualizations(streak_results, streak_df, streak_length=length)
                results['streaks'][f'{length}day'] = streak_results

        return results, df


def main():
    """Main function to run analysis for both SPY and QQQ."""
    print("="*70)
    print("MARKET PROBABILITY ANALYSIS")
    print("Analyzing SPY and QQQ movement probabilities")
    print("="*70)

    tickers = ['SPY', 'QQQ']
    all_results = {}

    for ticker in tickers:
        print(f"\n\nProcessing {ticker}...")
        analyzer = MarketProbabilityAnalyzer(ticker)
        results, df = analyzer.run_full_analysis()
        all_results[ticker] = {'results': results, 'data': df}

    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print("\nGenerated files:")
    for ticker in tickers:
        print(f"  - {ticker}_probability_analysis.png (general probability analysis)")
        print(f"  - {ticker}_3day_streak_analysis.png (3+ day streak analysis)")
        print(f"  - {ticker}_4day_streak_analysis.png (4+ day streak analysis)")
        print(f"  - {ticker}_5day_streak_analysis.png (5+ day streak analysis)")
    print("\nYou can now use the MarketProbabilityAnalyzer class to:")
    print("  - Analyze custom date ranges")
    print("  - Adjust categorization thresholds")
    print("  - Export data for further analysis")
    print("  - Customize streak lengths to analyze")
    print("="*70)


if __name__ == "__main__":
    main()
