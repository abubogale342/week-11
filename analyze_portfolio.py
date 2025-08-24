#!/usr/bin/env python3
"""
Portfolio Analysis Script for GMF Investments

This script demonstrates the data pipeline for analyzing financial assets.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

# Add src directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.fetcher import DataFetcher
from src.data.processor import DataProcessor

# Configure plotting
plt.style.use('seaborn-v0_8')
sns.set_palette('colorblind')


def main():
    """Main function to run the analysis."""
    print("GMF Investments - Portfolio Analysis")
    print("=" * 40)
    
    # Initialize data fetcher and processor
    fetcher = DataFetcher()
    processor = DataProcessor()
    
    # Define tickers and date range
    tickers = ['TSLA', 'BND', 'SPY']
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5*365)  # 5 years of data
    
    print(f"\nFetching data for {', '.join(tickers)} from {start_date.date()} to {end_date.date()}")
    
    try:
        # Fetch data
        data = fetcher.fetch_stock_data(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            interval='1d',
            progress=True
        )
        
        # Process data
        print("\nProcessing data...")
        processor.load_data(data)
        processor.load_data(data)
        
        # Debug: Check data after loading
        print("\nDebug - After loading data:")
        print(f"Tickers in processor: {processor.tickers}")
        print(f"Data shape: {processor.data.shape if processor.data is not None else 'No data'}")
        if processor.data is not None:
            print(f"Index levels: {processor.data.index.nlevels}")
            print(f"Index names: {processor.data.index.names}")
            print(f"Available tickers in index: {processor.data.index.get_level_values('Ticker').unique()}")
        
        # Clean data
        df = processor.clean_data().engineer_features().data
        
        # Debug: Check data after cleaning and feature engineering
        print("\nDebug - After cleaning and feature engineering:")
        print(f"Data shape: {df.shape}")
        print(f"Index levels: {df.index.nlevels}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Available tickers in cleaned data: {df.index.get_level_values('Ticker').unique()}")
        
        # Debug: Print data structure
        print("\nDebug - Data structure:")
        print(f"Index names: {df.index.names}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Index levels: {df.index.nlevels}")
        
        # Basic analysis
        print("\nPerforming basic analysis...")
        
        # 1. Stationarity test
        print("\nStationarity Test (ADF):")
        stationarity = processor.test_stationarity()
        print(stationarity[['Ticker', 'p_value', 'Is_Stationary']].to_string(index=False))
        
        # 2. Basic statistics
        print("\nSummary Statistics:")
        stats = df.groupby('Ticker')['Daily_Return'].describe()
        print(stats[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']])
        
        # 3. Correlation analysis
        print("\nCorrelation Matrix:")
        returns = df['Daily_Return'].unstack('Ticker')
        corr_matrix = returns.corr()
        print(corr_matrix)
        
        # 4. Risk metrics
        print("\nRisk Metrics:")
        
        # Calculate Value at Risk (95% confidence)
        print("\nValue at Risk (95% confidence):")
        var_results = processor.calculate_var()
        print(var_results.to_string(index=False))
        
        # Calculate Sharpe Ratio
        print("\nAnnualized Sharpe Ratio (risk-free rate = 0%):")
        sharpe_results = processor.calculate_sharpe_ratio()
        print(sharpe_results[['Ticker', 'Sharpe_Ratio', 'Annualized_Return', 'Annualized_Volatility']].to_string(index=False))
        
        # Detect outliers in daily returns
        print("\nOutlier Detection (Z-score > 3):")
        outliers = processor.detect_outliers()
        if not outliers.empty:
            print("\nSignificant Return Outliers:")
            print(outliers.sort_values('Z_Score', ascending=False).to_string(index=False))
        else:
            print("No significant outliers detected.")
        
        # Plotting
        print("\nGenerating visualizations...")
        plot_analysis(df, returns, corr_matrix)
        
        print("\nAnalysis complete! Check the 'output' directory for visualizations.")
        
    except Exception as e:
        print(f"\nError during analysis: {str(e)}")
        sys.exit(1)


def plot_analysis(df: pd.DataFrame, returns: pd.DataFrame, corr_matrix: pd.DataFrame):
    """
    Generate and save analysis visualizations.
    
    Args:
        df: DataFrame with MultiIndex (Ticker, Date) and price/return data
        returns: Pivoted DataFrame of daily returns with Tickers as columns
        corr_matrix: Correlation matrix of daily returns
    """
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    # Reset index to make Ticker and Date accessible as columns for plotting
    plot_df = df.reset_index()
    
    # 1. Price movement
    plt.figure(figsize=(12, 6))
    for ticker in plot_df['Ticker'].unique():
        ticker_data = plot_df[plot_df['Ticker'] == ticker]
        plt.plot(ticker_data['Date'], ticker_data['Close'], label=ticker)
    
    plt.title('Price Movement')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('output/price_movement.png')
    plt.close()
    
    # 2. Daily returns
    plt.figure(figsize=(12, 6))
    for ticker in returns.columns:
        plt.plot(returns.index, returns[ticker], label=ticker, alpha=0.7)
    
    plt.title('Daily Returns')
    plt.xlabel('Date')
    plt.ylabel('Daily Return')
    plt.legend()
    plt.tight_layout()
    plt.savefig('output/daily_returns.png')
    plt.close()
    
    # 3. Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlation Heatmap of Daily Returns')
    plt.tight_layout()
    plt.savefig('output/correlation_heatmap.png')
    plt.close()
    
    # 4. Volatility (rolling 30-day std)
    plt.figure(figsize=(12, 6))
    for ticker in returns.columns:
        rolling_vol = returns[ticker].rolling(window=30).std() * np.sqrt(252)  # Annualized
        plt.plot(rolling_vol.index, rolling_vol, label=ticker)
    
    plt.title('30-Day Rolling Volatility (Annualized)')
    plt.xlabel('Date')
    plt.ylabel('Volatility')
    plt.legend()
    plt.tight_layout()
    plt.savefig('output/rolling_volatility.png')
    plt.close()
    
    # 5. Distribution of daily returns
    plt.figure(figsize=(12, 6))
    for ticker in plot_df['Ticker'].unique():
        ticker_data = plot_df[plot_df['Ticker'] == ticker]
        sns.kdeplot(ticker_data['Daily_Return'], label=ticker, alpha=0.7)
    
    plt.title('Distribution of Daily Returns')
    plt.xlabel('Daily Return')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig('output/returns_distribution.png')
    plt.close()


if __name__ == "__main__":
    main()
