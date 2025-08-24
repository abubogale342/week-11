"""
Data processing and feature engineering for financial time series data.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
import logging
from statsmodels.tsa.stattools import adfuller

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataProcessor:
    """Process and analyze financial time series data."""
    
    def __init__(self):
        """Initialize the DataProcessor with empty data and tickers."""
        self.data = None
        self.tickers = []
        self.all_tickers = set()  # To track all unique tickers
        self.logger = logging.getLogger(__name__)

    def load_data(self, data_dict: Dict[str, pd.DataFrame]) -> 'DataProcessor':
        """
        Load and combine data from multiple tickers.
        
        Args:
            data_dict: Dictionary with tickers as keys and DataFrames as values
            
        Returns:
            self: Returns the instance for method chaining
        """
        if not data_dict:
            raise ValueError("No data provided in data_dict")
            
        dfs = []
        self.tickers = list(data_dict.keys())
        self.all_tickers = set(self.tickers)  # Track all tickers
        
        for ticker, df in data_dict.items():
            if df is not None and not df.empty:
                # Make a copy to avoid SettingWithCopyWarning
                df = df.copy()
                # Add ticker as a column
                df['Ticker'] = ticker
                # Reset index to ensure we have a clean index
                if df.index.name == 'Date' or 'Date' in df.index.names:
                    df = df.reset_index()
                dfs.append(df)
        
        if not dfs:
            raise ValueError("No valid data found in any of the provided DataFrames")
            
        # Combine all data
        combined = pd.concat(dfs, axis=0, ignore_index=True)
        
        # Ensure we have a Date column
        if 'Date' not in combined.columns and 'date' in combined.columns:
            combined['Date'] = combined['date']
            
        # Convert Date to datetime if it's not already
        if 'Date' in combined.columns and not pd.api.types.is_datetime64_any_dtype(combined['Date']):
            combined['Date'] = pd.to_datetime(combined['Date'])
        
        # Set multi-index with Ticker and Date
        if 'Date' in combined.columns:
            combined = combined.set_index(['Ticker', 'Date'])
        else:
            # If no Date column, just use Ticker as index
            combined = combined.set_index('Ticker')
            
        # Sort the index
        combined = combined.sort_index()
        
        # Clean up any duplicate indices
        combined = combined[~combined.index.duplicated(keep='first')]
        
        # Verify no duplicate index levels
        if len(combined.index.names) != len(set(combined.index.names)):
            # If we have duplicate index names, reset and set again
            combined = combined.reset_index()
            combined = combined.drop_duplicates(subset=['Ticker', 'Date'])
            combined = combined.set_index(['Ticker', 'Date']).sort_index()
        
        # Store the processed data
        self.data = combined
        
        # Update tickers list with only those that had valid data
        self.tickers = list(self.data.index.get_level_values('Ticker').unique())
        self.all_tickers = set(self.tickers)
        
        # Debug: Print index names and levels
        self.logger.debug(f"Index names: {self.data.index.names}")
        self.logger.debug(f"Index levels: {self.data.index.nlevels}")
        self.logger.debug(f"Columns: {self.data.columns.tolist()}")
        
        self.logger.info(f"Successfully loaded data for {len(self.tickers)} tickers: {', '.join(self.tickers)}")
        return self
    
    def clean_data(self) -> 'DataProcessor':
        """
        Handle missing values and outliers.
        
        This method performs the following steps:
        1. Makes a copy of the data to avoid modifying the original
        2. Fills missing values using forward and backward fill within each ticker group
        3. Drops any remaining rows with missing values in critical columns only
        4. Ensures proper index structure
        """
        if self.data is None:
            raise ValueError("No data loaded.")
            
        try:
            initial_rows = len(self.data)
            initial_tickers = set(self.data.index.get_level_values('Ticker').unique())
            
            # Make a copy to avoid modifying the original data
            temp_df = self.data.copy()
            
            # Reset index to access Ticker and Date as columns
            temp_df = temp_df.reset_index()
            
            # Define critical columns that must not have missing values
            critical_columns = ['Ticker', 'Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            available_columns = [col for col in critical_columns if col in temp_df.columns]
            
            # Fill missing values within each ticker group
            if not temp_df.empty:
                # First, forward fill within each ticker group
                temp_df = temp_df.groupby('Ticker', group_keys=False).apply(
                    lambda x: x.ffill().bfill()
                )
                
                # Only drop rows with missing values in critical columns
                temp_df = temp_df.dropna(subset=available_columns, how='all')
            
            # Set the index back to Ticker and Date
            self.data = temp_df.set_index(['Ticker', 'Date']).sort_index()
            
            # Log information about the cleaning
            final_rows = len(self.data)
            final_tickers = set(self.data.index.get_level_values('Ticker').unique())
            
            if final_rows < initial_rows:
                rows_dropped = initial_rows - final_rows
                logger.warning(f"Dropped {rows_dropped} rows with missing values")
                
            tickers_dropped = initial_tickers - final_tickers
            if tickers_dropped:
                logger.warning(f"Dropped the following tickers due to insufficient data: {', '.join(tickers_dropped)}")
            
            logger.info(f"Data cleaning complete. Final shape: {self.data.shape}")
            
            return self
            
        except Exception as e:
            logger.error(f"Error in clean_data: {str(e)}")
            raise
    
    def add_features(self) -> 'DataProcessor':
        """
        Add common technical indicators.
        
        Note: This method is kept for backward compatibility.
        Prefer using engineer_features() for more comprehensive feature engineering.
        """
        return self.engineer_features()
        
    def engineer_features(self) -> 'DataProcessor':
        """
        Add technical indicators and other engineered features.
        
        Returns:
            self: Returns the instance for method chaining
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
            
        try:
            # Calculate simple moving averages
            self.data['SMA_20'] = self.data.groupby('Ticker')['Close'].transform(
                lambda x: x.rolling(window=20, min_periods=1).mean()
            )
            self.data['SMA_50'] = self.data.groupby('Ticker')['Close'].transform(
                lambda x: x.rolling(window=50, min_periods=1).mean()
            )
            self.data['SMA_200'] = self.data.groupby('Ticker')['Close'].transform(
                lambda x: x.rolling(window=200, min_periods=1).mean()
            )
            
            # Calculate daily returns if not already present
            if 'Daily_Return' not in self.data.columns:
                self.data['Daily_Return'] = self.data.groupby('Ticker')['Close'].pct_change()
                
            # Calculate log returns if not already present
            if 'Log_Return' not in self.data.columns and 'Close' in self.data.columns:
                self.data['Log_Return'] = self.data.groupby('Ticker')['Close'].apply(
                    lambda x: np.log(x / x.shift(1))
                )
                
            # Calculate volatility (20-day rolling std of daily returns)
            if 'Daily_Return' in self.data.columns:
                self.data['Volatility_20D'] = self.data.groupby('Ticker')['Daily_Return'].transform(
                    lambda x: x.rolling(window=20, min_periods=1).std() * np.sqrt(252)
                )
                
            # Calculate daily price range
            if all(col in self.data.columns for col in ['High', 'Low']):
                self.data['Daily_Range'] = self.data['High'] - self.data['Low']
                self.data['Daily_Range_Pct'] = self.data['Daily_Range'] / self.data['Close'].shift(1)
                
            # Calculate price momentum (percentage change over different periods)
            for period in [5, 10, 20, 50]:
                self.data[f'Momentum_{period}D'] = self.data.groupby('Ticker')['Close'].transform(
                    lambda x: x.pct_change(periods=period)
                )
                
            self.logger.info("Successfully added technical indicators and features")
            
        except Exception as e:
            self.logger.error(f"Error engineering features: {str(e)}")
            raise
            
        return self
    
    def test_stationarity(self, column: str = 'Close') -> pd.DataFrame:
        """
        Test time series stationarity using ADF test.
        
        Args:
            column: Name of the column to test for stationarity
            
        Returns:
            DataFrame with ADF test results for each ticker
        """
        if self.data is None:
            raise ValueError("No data loaded.")
            
        results = []
        
        # Get the unique tickers from the index
        tickers = self.data.index.get_level_values('Ticker').unique()
        
        for ticker in tickers:
            try:
                # Use xs to get data for this ticker, which handles MultiIndex properly
                ticker_data = self.data.xs(ticker, level='Ticker')[column].dropna()
                
                if len(ticker_data) > 0:
                    # Perform ADF test
                    result = adfuller(ticker_data, autolag='AIC')
                    
                    results.append({
                        'Ticker': ticker,
                        'Test_Statistic': result[0],
                        'p_value': result[1],
                        'Is_Stationary': result[1] < 0.05,
                        'Critical_Values': result[4]
                    })
            except Exception as e:
                logger.warning(f"Error processing ticker {ticker}: {str(e)}")
                continue
        
        # Create DataFrame from results
        if results:
            return pd.DataFrame(results)
        else:
            logger.warning("No valid data for stationarity testing")
            return pd.DataFrame(columns=['Ticker', 'Test_Statistic', 'p_value', 'Is_Stationary', 'Critical_Values'])
            
    def detect_outliers(self, column: str = 'Daily_Return', threshold: float = 3.0) -> pd.DataFrame:
        """
        Detect outliers using Z-score method.
        
        Args:
            column: Column to analyze for outliers
            threshold: Z-score threshold for outlier detection
            
        Returns:
            DataFrame containing outlier information
        """
        if self.data is None:
            raise ValueError("No data loaded.")
            
        outliers = []
        
        # Get unique tickers from the index to ensure we don't miss any
        tickers = self.data.index.get_level_values('Ticker').unique()
        
        for ticker in tickers:
            try:
                # Get data for this ticker
                ticker_data = self.data.xs(ticker, level='Ticker', drop_level=False)[column].dropna()
                
                if len(ticker_data) > 1:  # Need at least 2 points for std
                    # Calculate Z-scores
                    z_scores = np.abs((ticker_data - ticker_data.mean()) / ticker_data.std())
                    
                    # Find outliers
                    outlier_mask = z_scores > threshold
                    if outlier_mask.any():
                        outlier_dates = ticker_data[outlier_mask].index.get_level_values('Date')
                        outlier_values = ticker_data[outlier_mask].values
                        z_scores_values = z_scores[outlier_mask].values
                        
                        for date, value, z in zip(outlier_dates, outlier_values, z_scores_values):
                            outliers.append({
                                'Ticker': ticker,
                                'Date': date,
                                'Value': value,
                                'Z_Score': z
                            })
                            
            except Exception as e:
                logger.warning(f"Error detecting outliers for {ticker}: {str(e)}")
                continue
                
        return pd.DataFrame(outliers)
        
    def calculate_var(self, column: str = 'Daily_Return', confidence_level: float = 0.95) -> pd.DataFrame:
        """
        Calculate Value at Risk (VaR) using historical simulation.
        
        Args:
            column: Column to calculate VaR for
            confidence_level: Confidence level for VaR calculation (0-1)
            
        Returns:
            DataFrame with VaR for each ticker
        """
        if self.data is None:
            raise ValueError("No data loaded.")
            
        var_results = []
        tickers = self.data.index.get_level_values('Ticker').unique()
        
        for ticker in tickers:
            try:
                # Get returns for this ticker
                returns = self.data.xs(ticker, level='Ticker', drop_level=False)[column].dropna()
                
                if len(returns) > 0:
                    # Calculate VaR
                    var = -np.percentile(returns, (1 - confidence_level) * 100)
                    
                    var_results.append({
                        'Ticker': ticker,
                        f'VaR_{int(confidence_level*100)}%': var,
                        'Mean_Return': returns.mean(),
                        'Std_Dev': returns.std()
                    })
                    
            except Exception as e:
                logger.warning(f"Error calculating VaR for {ticker}: {str(e)}")
                continue
                
        return pd.DataFrame(var_results) if var_results else pd.DataFrame()
        
    def calculate_sharpe_ratio(self, column: str = 'Daily_Return', risk_free_rate: float = 0.0, annual_factor: float = 252) -> pd.DataFrame:
        """
        Calculate annualized Sharpe ratio.
        
        Args:
            column: Column containing returns
            risk_free_rate: Annual risk-free rate (default: 0.0)
            annual_factor: Number of periods in a year (default: 252 trading days)
            
        Returns:
            DataFrame with Sharpe ratios for each ticker
        """
        if self.data is None:
            raise ValueError("No data loaded.")
            
        sharpe_results = []
        tickers = self.data.index.get_level_values('Ticker').unique()
        
        for ticker in tickers:
            try:
                # Get returns for this ticker
                returns = self.data.xs(ticker, level='Ticker', drop_level=False)[column].dropna()
                
                if len(returns) > 1:  # Need at least 2 points for std
                    # Calculate excess returns
                    excess_returns = returns - (risk_free_rate / annual_factor)
                    
                    # Calculate annualized Sharpe ratio
                    sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(annual_factor)
                    
                    sharpe_results.append({
                        'Ticker': ticker,
                        'Sharpe_Ratio': sharpe,
                        'Annualized_Return': (1 + returns.mean()) ** annual_factor - 1,
                        'Annualized_Volatility': returns.std() * np.sqrt(annual_factor)
                    })
                    
            except Exception as e:
                logger.warning(f"Error calculating Sharpe ratio for {ticker}: {str(e)}")
                continue
                
        return pd.DataFrame(sharpe_results) if sharpe_results else pd.DataFrame()
