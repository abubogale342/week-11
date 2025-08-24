"""
Data fetching module for financial data.

This module provides functionality to fetch financial data from various sources,
primarily using the yfinance library for Yahoo Finance data.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DataFetcher:
    """Class to handle fetching of financial data."""
    
    def __init__(self):
        """Initialize the DataFetcher with default settings."""
        self.cache = {}
        
    def fetch_stock_data(
        self,
        tickers: Union[str, List[str]],
        start_date: Union[str, datetime],
        end_date: Optional[Union[str, datetime]] = None,
        interval: str = '1d',
        progress: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch historical stock data for the given tickers.
        
        Args:
            tickers: Single ticker (str) or list of tickers to fetch data for
            start_date: Start date for the data (YYYY-MM-DD or datetime object)
            end_date: End date for the data (defaults to today if None)
            interval: Data interval ('1d', '1wk', '1mo', etc.)
            progress: Whether to show download progress bar
            
        Returns:
            Dictionary with tickers as keys and DataFrames as values
        """
        if isinstance(tickers, str):
            tickers = [tickers]
            
        if end_date is None:
            end_date = datetime.now()
            
        # Convert string dates to datetime objects
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date)
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date)
            
        logger.info(f"Fetching data for {', '.join(tickers)} from {start_date} to {end_date}")
        
        data = {}
        for ticker in tickers:
            try:
                # Check cache first
                cache_key = f"{ticker}_{start_date.date()}_{end_date.date()}_{interval}"
                if cache_key in self.cache:
                    logger.info(f"Using cached data for {ticker}")
                    data[ticker] = self.cache[cache_key]
                    continue
                    
                # Fetch data from yfinance
                ticker_data = yf.Ticker(ticker)
                df = ticker_data.history(
                    start=start_date,
                    end=end_date + timedelta(days=1),  # Include end date
                    interval=interval,
                    auto_adjust=False
                )
                
                if df.empty:
                    logger.warning(f"No data found for {ticker}")
                    continue
                    
                # Clean and prepare the data
                df = self._clean_data(df, ticker)
                
                # Cache the data
                self.cache[cache_key] = df
                data[ticker] = df
                
                logger.info(f"Successfully fetched data for {ticker} ({len(df)} rows)")
                
            except Exception as e:
                logger.error(f"Error fetching data for {ticker}: {str(e)}")
                
        return data
    
    def _clean_data(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """
        Clean and preprocess the raw data.
        
        Args:
            df: Raw DataFrame from yfinance
            ticker: Stock ticker symbol
            
        Returns:
            Cleaned DataFrame
        """
        # Make a copy to avoid SettingWithCopyWarning
        df = df.copy()
        
        # Convert index to datetime if it's not already
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        
        # Add ticker symbol as a column
        df['Ticker'] = ticker
        
        # Ensure all required columns are present
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in df.columns:
                df[col] = None
                
        # Calculate daily returns if we have Close prices
        if 'Close' in df.columns:
            df['Daily_Return'] = df['Close'].pct_change()
            
        # Calculate daily log returns
        if 'Close' in df.columns:
            df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
            
        # Calculate volatility (20-day rolling std of daily returns)
        if 'Daily_Return' in df.columns:
            df['Volatility_20D'] = df['Daily_Return'].rolling(window=20).std() * np.sqrt(252)
            
        return df

def get_benchmark_data() -> Dict[str, str]:
    """
    Get benchmark tickers for different asset classes.
    
    Returns:
        Dictionary mapping benchmark names to their tickers
    """
    return {
        'equity_us': 'SPY',        # S&P 500 ETF
        'bonds_us': 'BND',         # Vanguard Total Bond Market ETF
        'gold': 'GLD',             # SPDR Gold Shares
        'real_estate': 'VNQ',      # Vanguard Real Estate ETF
        'emerging_markets': 'EEM', # iShares MSCI Emerging Markets ETF
        'tech': 'QQQ',             # Invesco QQQ Trust (Nasdaq-100)
        'dow': 'DIA',              # SPDR Dow Jones Industrial Average ETF
        'russell_2000': 'IWM',     # iShares Russell 2000 ETF
        'treasury_10y': 'IEF',     # iShares 7-10 Year Treasury Bond ETF
        'corporate_bonds': 'LQD',  # iShares iBoxx $ Investment Grade Corporate Bond ETF
    }
