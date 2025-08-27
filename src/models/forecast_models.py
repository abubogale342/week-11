"""
Time Series Forecasting Models for Stock Price Prediction

This module implements and compares different time series forecasting models
for stock price prediction, including ARIMA/SARIMA and LSTM models.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from typing import Tuple, Dict, Any, Optional, Union
import logging

# Machine Learning and Time Series
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA as ARIMAModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, arma_order_select_ic
from pmdarima import auto_arima
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TimeSeriesForecaster:
    """Base class for time series forecasting models."""
    
    def __init__(self, ticker: str = 'TSLA'):
        """Initialize the forecaster with a stock ticker.
        
        Args:
            ticker: Stock ticker symbol (default: 'TSLA')
        """
        self.ticker = ticker
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.train_data = None
        self.test_data = None
        self.predictions = None
        self.metrics = {}
        
    def prepare_data(self, data: pd.DataFrame, 
                    test_size: float = 0.2, 
                    target_col: str = 'Close') -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare time series data for modeling.
        
        Args:
            data: DataFrame containing the time series data
            test_size: Proportion of data to use for testing (0-1)
            target_col: Name of the target column
            
        Returns:
            Tuple of (training_data, testing_data)
        """
        # Ensure the data is sorted by date
        data = data.sort_index()
        
        # Split data into train and test sets (chronological split)
        train_size = int(len(data) * (1 - test_size))
        self.train_data = data.iloc[:train_size]
        self.test_data = data.iloc[train_size:]
        
        logger.info(f"Data split into {len(self.train_data)} training and "
                   f"{len(self.test_data)} testing samples")
        
        return self.train_data, self.test_data
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics for model predictions.
        
        Args:
            y_true: Array of true values
            y_pred: Array of predicted values
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAPE': mean_absolute_percentage_error(y_true, y_pred) * 100  # as percentage
        }
        self.metrics = metrics
        return metrics
    
    def plot_results(self, y_true: np.ndarray, y_pred: np.ndarray, 
                    title: str = 'Model Predictions vs Actual Values') -> None:
        """Plot actual vs predicted values.
        
        Args:
            y_true: Array of true values
            y_pred: Array of predicted values
            title: Plot title
        """
        plt.figure(figsize=(12, 6))
        plt.plot(y_true, label='Actual')
        plt.plot(y_pred, label='Predicted', linestyle='--')
        plt.title(f"{self.ticker} - {title}")
        plt.xlabel('Time')
        plt.ylabel('Price')
        plt.legend()
        
        # Save the plot
        os.makedirs('output/forecasts', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"output/forecasts/{self.ticker}_{self.__class__.__name__}_{timestamp}.png"
        plt.savefig(filename)
        plt.close()
        logger.info(f"Plot saved to {filename}")


class ARIMAForecaster(TimeSeriesForecaster):
    """ARIMA model for time series forecasting."""
    
    def __init__(self, ticker: str = 'TSLA', 
                 order: Tuple[int, int, int] = (1, 1, 1)):
        """Initialize the ARIMA model.
        
        Args:
            ticker: Stock ticker symbol
            order: (p, d, q) parameters for ARIMA
        """
        super().__init__(ticker)
        self.order = order
        self.model = None
    
    def fit(self, train_data: pd.Series, **kwargs) -> 'ARIMAForecaster':
        """Fit the ARIMA model to the training data.
        
        Args:
            train_data: Training time series data
            **kwargs: Additional arguments to pass to ARIMA
            
        Returns:
            self: Returns the instance for method chaining
        """
        logger.info(f"Fitting ARIMA{self.order} model for {self.ticker}...")
        self.model = ARIMAModel(train_data, order=self.order, **kwargs)
        self.model = self.model.fit()
        logger.info("Model fitting completed.")
        return self
    
    def predict(self, steps: int) -> np.ndarray:
        """Make predictions using the fitted model.
        
        Args:
            steps: Number of steps ahead to forecast
            
        Returns:
            Array of predicted values
        """
        if self.model is None:
            raise ValueError("Model has not been fitted. Call fit() first.")
            
        self.predictions = self.model.forecast(steps=steps)
        return self.predictions
    
    def auto_tune(self, train_data: pd.Series, 
                 max_p: int = 3, 
                 max_d: int = 1,
                 max_q: int = 3,
                 **kwargs) -> 'ARIMAForecaster':
        """Automatically tune ARIMA hyperparameters.
        
        Args:
            train_data: Training time series data
            max_p: Maximum AR order
            max_d: Maximum differencing order
            max_q: Maximum MA order
            **kwargs: Additional arguments to pass to ARIMA
            
        Returns:
            self: Returns the instance for method chaining
        """
        logger.info("Auto-tuning ARIMA parameters...")
        
        # Simple grid search for ARIMA parameters
        best_aic = float('inf')
        best_order = (1, 1, 1)  # Default order
        
        # Test different ARIMA orders
        for p in range(0, max_p + 1):
            for d in range(0, max_d + 1):
                for q in range(0, max_q + 1):
                    try:
                        model = ARIMAModel(train_data, order=(p, d, q))
                        results = model.fit()
                        
                        if results.aic < best_aic:
                            best_aic = results.aic
                            best_order = (p, d, q)
                            
                    except Exception as e:
                        logger.debug(f"ARIMA{p},{d},{q} failed: {str(e)}")
                        continue
        
        self.order = best_order
        logger.info(f"Best ARIMA{best_order} model selected with AIC: {best_aic:.2f}")
        
        # Refit the model with the best parameters
        return self.fit(train_data, **kwargs)


class SARIMAForecaster(TimeSeriesForecaster):
    """SARIMA model for time series forecasting with seasonality."""
    
    def __init__(self, ticker: str = 'TSLA', 
                 order: Tuple[int, int, int] = (1, 1, 1),
                 seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 12)):
        """Initialize the SARIMA model.
        
        Args:
            ticker: Stock ticker symbol
            order: (p, d, q) parameters for ARIMA
            seasonal_order: (P, D, Q, S) parameters for seasonal component
        """
        super().__init__(ticker)
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
    
    def fit(self, train_data: pd.Series, **kwargs) -> 'SARIMAForecaster':
        """Fit the SARIMA model to the training data.
        
        Args:
            train_data: Training time series data
            **kwargs: Additional arguments to pass to SARIMAX
            
        Returns:
            self: Returns the instance for method chaining
        """
        self.train_data = train_data.values.astype(float)
        
        # Fit SARIMA model
        self.model = SARIMAX(
            self.train_data,
            order=self.order,
            seasonal_order=self.seasonal_order,
            **kwargs
        ).fit(disp=0)
        
        return self
    
    def predict(self, steps: int = 1, **kwargs) -> np.ndarray:
        """Make predictions using the fitted model.
        
        Args:
            steps: Number of steps ahead to forecast
            **kwargs: Additional arguments to pass to get_forecast()
            
        Returns:
            Array of predicted values
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
            
        # Get forecast and confidence intervals
        forecast = self.model.get_forecast(steps=steps, **kwargs)
        self.predictions = forecast.predicted_mean
        
        return self.predictions
    
    def auto_tune(self, train_data: pd.Series, 
                  max_p: int = 3, max_d: int = 1, max_q: int = 3,
                  max_P: int = 1, max_D: int = 1, max_Q: int = 1, m: int = 12,
                  **kwargs) -> 'SARIMAForecaster':
        """Automatically tune SARIMA hyperparameters.
        
        Args:
            train_data: Training time series data
            max_p: Maximum AR order
            max_d: Maximum differencing order
            max_q: Maximum MA order
            max_P: Maximum seasonal AR order
            max_D: Maximum seasonal differencing
            max_Q: Maximum seasonal MA order
            m: Number of periods in each season
            **kwargs: Additional arguments to pass to auto_arima
            
        Returns:
            self: Returns the instance for method chaining
        """
        logger.info("Tuning SARIMA hyperparameters...")
        
        # Use auto_arima to find best parameters
        model = auto_arima(
            train_data,
            start_p=1, start_q=1,
            max_p=max_p, max_q=max_q, max_d=max_d,
            start_P=0, start_Q=0,
            max_P=max_P, max_Q=max_Q, max_D=max_D,
            m=m,
            seasonal=True,
            d=None,  # Let auto_arima determine d
            D=None,  # Let auto_arima determine D
            trace=True,
            error_action='ignore',
            suppress_warnings=True,
            stepwise=True,
            **kwargs
        )
        
        # Update model parameters
        self.order = model.order
        self.seasonal_order = model.seasonal_order
        
        logger.info(f"Best SARIMA{self.order}x{self.seasonal_order} parameters found.")
        
        # Refit model with best parameters
        return self.fit(train_data)
    
    def evaluate(self, test_data: pd.Series, **kwargs) -> Dict[str, float]:
        """Evaluate the model on test data.
        
        Args:
            test_data: Test time series data
            **kwargs: Additional arguments to pass to predict()
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
            
        # Make predictions
        y_true = test_data.values.astype(float)
        y_pred = self.predict(steps=len(test_data), **kwargs)
        
        # Calculate metrics
        self.metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': mean_absolute_percentage_error(y_true, y_pred) * 100
        }
        
        return self.metrics
    
    def plot_results(self, test_data: pd.Series, predictions: np.ndarray = None, 
                    title: str = 'SARIMA Forecast') -> None:
        """Plot the forecast results.
        
        Args:
            test_data: Test time series data
            predictions: Optional pre-computed predictions
            title: Plot title
        """
        if predictions is None:
            if self.predictions is None:
                predictions = self.predict(len(test_data))
            else:
                predictions = self.predictions
        
        plt.figure(figsize=(12, 6))
        plt.plot(test_data.index, test_data.values, label='Actual')
        plt.plot(test_data.index, predictions, label='Predicted', alpha=0.7)
        plt.title(f'{self.ticker} {title}')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        
        # Create output directory if it doesn't exist
        os.makedirs('output/forecasts', exist_ok=True)
        
        # Save the plot with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'output/forecasts/{self.ticker}_SARIMAForecaster_{timestamp}.png'
        plt.savefig(filename)
        plt.close()
        logger.info(f"Plot saved to {filename}")


class LSTMForecaster(TimeSeriesForecaster):
    """LSTM model for time series forecasting with hyperparameter tuning."""
    
    def __init__(self, ticker: str = 'TSLA', 
                 seq_length: int = 30,
                 units: list = [50, 50],
                 dropout: float = 0.2,
                 learning_rate: float = 0.001,
                 batch_size: int = 32,
                 epochs: int = 50):
        """Initialize the LSTM model with enhanced configuration.
        
        Args:
            ticker: Stock ticker symbol
            seq_length: Number of time steps to look back for each prediction
            units: List of integers representing number of units in each LSTM layer
            dropout: Dropout rate between LSTM layers
            learning_rate: Learning rate for the optimizer
            batch_size: Batch size for training
            epochs: Number of training epochs
        """
        super().__init__(ticker)
        self.seq_length = seq_length
        self.units = units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.model = None
        self.history = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
    
    def _build_model(self, input_shape: tuple = None) -> tf.keras.Model:
        """Build the LSTM model architecture with configurable layers.
        
        Args:
            input_shape: Shape of input data (seq_length, n_features)
            
        Returns:
            Compiled Keras model
        """
        if input_shape is None:
            input_shape = (self.seq_length, 1)
            
        model = Sequential()
        
        # Add LSTM layers
        for i, units in enumerate(self.units):
            return_sequences = i < len(self.units) - 1  # Only return sequences for all but last LSTM layer
            if i == 0:
                # First layer needs input shape
                model.add(LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    input_shape=input_shape,
                    activation='tanh',
                    recurrent_activation='sigmoid',
                    recurrent_dropout=0,
                    unroll=False,
                    use_bias=True
                ))
            else:
                model.add(LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    activation='tanh',
                    recurrent_activation='sigmoid',
                    recurrent_dropout=0,
                    unroll=False,
                    use_bias=True
                ))
            
            # Add dropout after each LSTM layer
            if self.dropout > 0:
                model.add(Dropout(self.dropout))
        
        # Add output layer
        model.add(Dense(1))
        
        # Compile model
        optimizer = Adam(
            learning_rate=self.learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07,
            amsgrad=False
        )
        
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create input sequences and corresponding targets for LSTM."""
        X, y = [], []
        for i in range(len(data) - self.seq_length):
            X.append(data[i:(i + self.seq_length)])
            y.append(data[i + self.seq_length])
        return np.array(X), np.array(y)
        
    def evaluate(self, test_data: pd.Series, predictions: np.ndarray = None, **kwargs) -> Dict[str, float]:
        """Evaluate the model on test data.
        
        Args:
            test_data: Test time series data
            predictions: Optional pre-computed predictions
            **kwargs: Additional arguments to pass to predict()
            
        Returns:
            Dictionary of evaluation metrics
        """
        if predictions is None:
            # If no predictions provided, generate them
            predictions = self.predict(test_data, **kwargs)
        
        # Convert to numpy arrays for calculation
        y_true = test_data.values.astype(float)
        y_pred = np.asarray(predictions).astype(float)
        
        # Ensure lengths match
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        
        # Handle NaN values by creating a mask of valid (non-NaN) values
        valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        
        if not np.any(valid_mask):
            logger.warning("No valid (non-NaN) values available for evaluation")
            return {
                'mae': np.nan,
                'rmse': np.nan,
                'mape': np.nan
            }
            
        y_true_valid = y_true[valid_mask]
        y_pred_valid = y_pred[valid_mask]
        
        # Calculate metrics using only valid values
        try:
            mae = mean_absolute_error(y_true_valid, y_pred_valid)
            rmse = np.sqrt(mean_squared_error(y_true_valid, y_pred_valid))
            
            # Handle potential division by zero in MAPE
            if np.any(y_true_valid == 0):
                logger.warning("MAPE is undefined for zero values in the test set")
                mape = np.nan
            else:
                mape = mean_absolute_percentage_error(y_true_valid, y_pred_valid) * 100  # as percentage
            
            self.metrics = {
                'mae': mae,
                'rmse': rmse,
                'mape': mape
            }
            
            logger.info(f"Evaluation metrics (using {len(y_true_valid)}/{len(y_true)} valid points):")
            for metric, value in self.metrics.items():
                logger.info(f"  {metric.upper()}: {value:.4f}")
                
        except Exception as e:
            logger.error(f"Error calculating metrics: {str(e)}")
            self.metrics = {
                'mae': np.nan,
                'rmse': np.nan,
                'mape': np.nan
            }
        
        return self.metrics
    
    def fit(self, train_data: pd.Series, 
           validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
           callbacks: Optional[list] = None,
           **kwargs) -> 'LSTMForecaster':
        """Train the LSTM model with enhanced training options.
        
        Args:
            train_data: Training time series data
            validation_data: Optional tuple of (X_val, y_val) for validation
            callbacks: List of Keras callbacks (e.g., EarlyStopping, ModelCheckpoint)
            **kwargs: Additional arguments to pass to model.fit()
            
        Returns:
            self: Returns the instance for method chaining
        """
        logger.info(f"Training LSTM model with {len(train_data)} samples...")
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(train_data.values.reshape(-1, 1))
        
        # Create sequences
        X, y = self._create_sequences(scaled_data)
        
        # Initialize model with correct input shape if not already built
        if self.model is None:
            self.model = self._build_model(input_shape=(X.shape[1], X.shape[2]))
        
        # Set up callbacks
        if callbacks is None:
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                )
            ]
        
        # Prepare validation data
        validation_args = {}
        if validation_data is not None:
            validation_args['validation_data'] = validation_data
        
        # Train the model
        self.history = self.model.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            shuffle=False,  # Important for time series!
            verbose=1,
            **validation_args,
            **kwargs
        )
        
        logger.info("Model training completed.")
        return self
    
    def predict(self, data: pd.Series, forecast_steps: int = None, 
                return_confidence: bool = False, n_bootstraps: int = 100) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Make predictions using the trained LSTM model with uncertainty estimation.
        
        Args:
            data: Input data for prediction
            forecast_steps: Number of steps to forecast (if None, will predict one step ahead for each input sequence)
            return_confidence: Whether to return confidence intervals
            n_bootstraps: Number of bootstrap samples for confidence intervals
            
        Returns:
            Array of predictions or tuple of (mean_predictions, std_predictions) if return_confidence is True
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
            
        # Convert to numpy array if it's a pandas Series
        if hasattr(data, 'values'):
            data_values = data.values.astype(float)
        else:
            data_values = np.array(data, dtype=float)
            
        # Ensure we have enough data for at least one sequence
        if len(data_values) < self.seq_length and forecast_steps is None:
            logger.warning(f"Input data length ({len(data_values)}) is less than sequence length ({self.seq_length}). "
                         f"Cannot make one-step-ahead predictions.")
            if return_confidence:
                return np.array([]), np.array([])
            return np.array([])
            
        # Scale the input data
        scaled_data = self.scaler.transform(data_values.reshape(-1, 1))
        
        def make_predictions(input_data, n_steps=None):
            if n_steps is not None:
                # Multi-step forecasting
                predictions = []
                current_batch = input_data[-self.seq_length:].reshape((1, self.seq_length, 1))
                
                for _ in range(n_steps):
                    # Get prediction
                    current_pred = self.model.predict(current_batch, verbose=0)[0]
                    predictions.append(current_pred[0])
                    
                    # Update batch
                    current_batch = np.append(
                        current_batch[:, 1:, :],
                        [[current_pred]],
                        axis=1
                    )
                
                return np.array(predictions).reshape(-1, 1)
            else:
                # One-step ahead prediction
                X, _ = self._create_sequences(input_data)
                if len(X) == 0:
                    return np.array([])
                    
                predictions = self.model.predict(X, verbose=0)
                
                # Create output array with NaNs for the initial sequence length
                output = np.full((len(input_data), 1), np.nan)
                # Fill in the predictions after the initial sequence
                output[self.seq_length:] = predictions
                
                return output
        
        # Make predictions
        try:
            if return_confidence:
                # Generate bootstrap samples for confidence intervals
                all_predictions = []
                
                # Enable dropout at test time for MC Dropout
                if self.dropout > 0:
                    for _ in range(n_bootstraps):
                        pred = make_predictions(scaled_data, forecast_steps)
                        if len(pred) > 0:  # Only append if we got predictions
                            all_predictions.append(pred)
                else:
                    # If no dropout, just make multiple predictions (less meaningful)
                    for _ in range(n_bootstraps):
                        pred = make_predictions(scaled_data, forecast_steps)
                        if len(pred) > 0:  # Only append if we got predictions
                            all_predictions.append(pred)
                
                if not all_predictions:
                    logger.warning("No valid predictions generated")
                    return np.array([]), np.array([])
                
                # Disable dropout for regular predictions
                self.model.trainable = False
                
                # Calculate statistics
                all_predictions = np.array(all_predictions).squeeze()
                mean_pred = np.nanmean(all_predictions, axis=0)
                std_pred = np.nanstd(all_predictions, axis=0)
                
                # Handle case where all predictions are NaN
                if np.isnan(mean_pred).all():
                    logger.warning("All predictions are NaN")
                    mean_pred = np.zeros_like(mean_pred)
                if np.isnan(std_pred).all():
                    std_pred = np.zeros_like(std_pred)
                
                # Inverse transform the predictions
                if len(mean_pred) > 0:
                    mean_pred = self.scaler.inverse_transform(mean_pred.reshape(-1, 1)).flatten()
                    std_pred = self.scaler.inverse_transform(std_pred.reshape(-1, 1)).flatten()
                
                return mean_pred, std_pred
            else:
                # Regular prediction without confidence intervals
                predictions = make_predictions(scaled_data, forecast_steps)
                
                if len(predictions) == 0:
                    logger.warning("No predictions generated")
                    return np.array([])
                
                # Inverse transform the predictions
                predictions = self.scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
                
                # For one-step ahead predictions, ensure we return values aligned with input
                if forecast_steps is None:
                    # Create output array with NaNs for the initial sequence
                    output = np.full(len(data_values), np.nan)
                    # Fill in the predictions after the initial sequence
                    output[self.seq_length:] = predictions
                    return output
                else:
                    # For multi-step forecasting, return exactly forecast_steps predictions
                    return predictions[:forecast_steps]
                    
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            if return_confidence:
                return np.array([]), np.array([])
            return np.array([])

def generate_synthetic_stock_data(start_date: str, end_date: str, initial_price: float = 200.0, 
                               volatility: float = 0.02, trend: float = 0.0001) -> pd.DataFrame:
    """Generate synthetic stock price data with realistic patterns.
    
    Args:
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        initial_price: Initial stock price
        volatility: Daily volatility (standard deviation of returns)
        trend: Daily drift (average daily return)
        
    Returns:
        DataFrame with synthetic OHLCV data
    """
    # Generate date range
    dates = pd.date_range(start=start_date, end=end_date, freq='B')  # Business days
    n_days = len(dates)
    
    # Generate random walk for log returns
    np.random.seed(42)  # For reproducibility
    log_returns = np.random.normal(loc=trend, scale=volatility, size=n_days)
    
    # Add some autocorrelation to make it more realistic
    for i in range(1, n_days):
        log_returns[i] += 0.1 * log_returns[i-1]
    
    # Add some seasonality (weekly pattern)
    for i in range(n_days):
        day_of_week = dates[i].dayofweek
        if day_of_week == 4:  # Friday
            log_returns[i] += 0.001  # Slight positive bias on Fridays
        elif day_of_week == 0:  # Monday
            log_returns[i] -= 0.0005  # Slight negative bias on Mondays
    
    # Calculate price series
    log_prices = np.log(initial_price) + np.cumsum(log_returns)
    prices = np.exp(log_prices)
    
    # Generate OHLC data
    data = pd.DataFrame(index=dates)
    data['Open'] = prices * np.random.uniform(0.99, 1.01, n_days)
    data['High'] = data['Open'] * (1 + np.abs(np.random.normal(0, 0.01, n_days)))
    data['Low'] = data['Open'] * (1 - np.abs(np.random.normal(0, 0.008, n_days)))
    data['Close'] = prices
    data['Volume'] = np.random.lognormal(14, 0.6, n_days).astype(int)
    
    # Ensure High is the highest and Low is the lowest
    data['High'] = data[['Open', 'High', 'Low', 'Close']].max(axis=1)
    data['Low'] = data[['Open', 'High', 'Low', 'Close']].min(axis=1)
    
    return data

def load_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load stock data from local CSV file.
    
    Args:
        ticker: Stock ticker symbol (for logging only)
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        
    Returns:
        DataFrame with stock data
    """
    try:
        # Get the directory of the current script
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # Navigate to the project root and then to the data directory
        data_path = os.path.join(script_dir, '..', 'data', 'tsla_sample.csv')
        
        logger.info(f"Loading stock data from {data_path}")
        
        # Read the CSV file
        data = pd.read_csv(data_path, parse_dates=['Date'], index_col='Date')
        
        # Convert index to datetime if it's not already
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
            
        # Filter data for the requested date range
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        # Ensure the data is within the requested date range
        mask = (data.index >= start_date) & (data.index <= end_date)
        data = data.loc[mask]
        
        if data.empty:
            raise ValueError(f"No data found for {ticker} in the specified date range.")
            
        logger.info(f"Successfully loaded {len(data)} rows of data for {ticker}")
        return data
        
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Could not find the data file at {data_path}. "
            "Please ensure the file exists and the path is correct."
        )
    except Exception as e:
        logger.error(f"Error loading stock data: {str(e)}")
        raise


def main():
    """Main function to demonstrate the forecasting models."""
    # Example usage
    ticker = 'TSLA'
    start_date = '2015-01-01'
    end_date = '2025-08-24'
    
    try:
        # Load data
        data = load_stock_data(ticker, start_date, end_date)
        
        # Use only the 'Close' price for forecasting
        ts_data = data['Close']
        
        # Split data (80% train, 20% test)
        train_size = int(len(ts_data) * 0.8)
        train_data = ts_data[:train_size]
        test_data = ts_data[train_size:]
        
        # ARIMA Model
        print("\n=== ARIMA Model ===")
        arima_model = ARIMAForecaster(ticker)
        
        # Auto-tune ARIMA parameters
        arima_model.auto_tune(train_data, seasonal=True, m=5)
        
        # Make predictions
        arima_preds = arima_model.predict(len(test_data))
        
        # Evaluate
        arima_metrics = arima_model.evaluate(test_data.values, arima_preds)
        print("ARIMA Metrics:", arima_metrics)
        
        # Plot results
        arima_model.plot_results(test_data.values, arima_preds, 
                                'ARIMA Predictions vs Actual')
        
        # LSTM Model
        print("\n=== LSTM Model ===")
        lstm_model = LSTMForecaster(ticker, seq_length=30, units=50)
        
        # Train the model
        lstm_model.fit(train_data, epochs=30, batch_size=32)
        
        # Make predictions
        lstm_preds = lstm_model.predict(test_data)
        
        # Evaluate
        lstm_metrics = lstm_model.evaluate(test_data.values, lstm_preds)
        print("LSTM Metrics:", lstm_metrics)
        
        # Plot results
        lstm_model.plot_results(test_data.values, lstm_preds, 
                               'LSTM Predictions vs Actual')
        
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}", exc_info=True)


if __name__ == "__main__":
    main()
