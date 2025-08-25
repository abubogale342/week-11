#!/usr/bin/env python3
"""
Time Series Forecasting for Stock Price Prediction

This script demonstrates time series forecasting using ARIMA and LSTM models
for stock price prediction of a given ticker.
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Add src directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.forecast_models import (
    ARIMAForecaster,
    LSTMForecaster,
    load_stock_data
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def plot_comparison(models_metrics: dict, metric_name: str) -> None:
    """Plot comparison of model metrics.
    
    Args:
        models_metrics: Dictionary with model names as keys and metrics as values
        metric_name: Name of the metric to plot
    """
    model_names = list(models_metrics.keys())
    metric_values = [metrics[metric_name] for metrics in models_metrics.values()]
    
    # For MAPE, we'll show it as percentage
    if metric_name == 'MAPE':
        metric_values = [val / 100 for val in metric_values]  # Convert to decimal for plotting
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, metric_values, color=['blue', 'orange'])
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom')
    
    plt.title(f'Model Comparison - {metric_name}')
    plt.ylabel(metric_name)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot
    os.makedirs('output/forecasts', exist_ok=True)
    filename = f"output/forecasts/model_comparison_{metric_name.lower()}.png"
    plt.savefig(filename)
    plt.close()
    logger.info(f"Comparison plot saved to {filename}")

def main():
    """Main function to run the forecasting models."""
    # Configuration
    TICKER = 'TSLA'
    START_DATE = '2015-01-01'
    END_DATE = '2025-08-24'
    TEST_SIZE = 0.2  # 20% of data for testing
    
    # Create output directory
    os.makedirs('output/forecasts', exist_ok=True)
    
    try:
        logger.info(f"Starting time series forecasting for {TICKER}")
        logger.info(f"Date range: {START_DATE} to {END_DATE}")
        
        # Load and prepare data
        logger.info("Loading stock data...")
        data = load_stock_data(TICKER, START_DATE, END_DATE)
        
        # Use only the 'Close' price for forecasting
        ts_data = data['Close']
        
        # Split data (chronological split)
        train_size = int(len(ts_data) * (1 - TEST_SIZE))
        train_data = ts_data[:train_size]
        test_data = ts_data[train_size:]
        
        logger.info(f"Data split: {len(train_data)} training, {len(test_data)} testing samples")
        
        # Dictionary to store model metrics
        all_metrics = {}
        
        # ARIMA Model
        logger.info("\n=== Training ARIMA Model ===")
        arima_model = ARIMAForecaster(TICKER)
        
        # Auto-tune ARIMA parameters with a simple grid search
        logger.info("Auto-tuning ARIMA parameters...")
        arima_model.auto_tune(train_data, max_p=3, max_d=1, max_q=3)
        
        # Make predictions
        logger.info("Making ARIMA predictions...")
        arima_preds = arima_model.predict(len(test_data))
        
        # Evaluate
        arima_metrics = arima_model.evaluate(test_data.values, arima_preds)
        all_metrics['ARIMA'] = arima_metrics
        
        # Plot results
        arima_model.plot_results(test_data.values, arima_preds, 
                                'ARIMA Predictions vs Actual')
        
        # LSTM Model
        logger.info("\n=== Training LSTM Model ===")
        seq_length = 30
        lstm_model = LSTMForecaster(TICKER, seq_length=seq_length, units=50)
        
        # Train the model
        logger.info("Training LSTM model...")
        lstm_model.fit(train_data, epochs=50, batch_size=32)
        
        # Make predictions
        logger.info("Making LSTM predictions...")
        # For the test set, we'll predict one step ahead for each sequence
        lstm_preds = lstm_model.predict(test_data)
        
        # Ensure lstm_preds is a numpy array
        lstm_preds = np.asarray(lstm_preds)
        
        # Handle the sequence length offset
        # The first (seq_length-1) predictions will be NaN due to sequence creation
        # So we'll align the predictions with the corresponding test data
        lstm_preds = lstm_preds[~np.isnan(lstm_preds)]
        
        # Align with test data by removing the first (seq_length-1) elements
        test_data_aligned = test_data[seq_length-1:seq_length-1+len(lstm_preds)]
        
        # Ensure we have matching lengths
        min_len = min(len(test_data_aligned), len(lstm_preds))
        test_data_aligned = test_data_aligned[:min_len]
        lstm_preds = lstm_preds[:min_len]
        
        # Evaluate
        lstm_metrics = lstm_model.evaluate(test_data_aligned.values, lstm_preds)
        all_metrics['LSTM'] = lstm_metrics
        
        # Plot results
        lstm_model.plot_results(test_data_aligned.values, lstm_preds, 
                               'LSTM Predictions vs Actual (One-step ahead)')
                               
        # Also demonstrate multi-step forecasting
        logger.info("Generating multi-step forecast...")
        forecast_steps = 30
        forecast = lstm_model.predict(test_data, forecast_steps=forecast_steps)
        
        # Create date range for the forecast period
        last_date = test_data.index[-1]
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), 
            periods=forecast_steps
        )
        
        # Plot the forecast
        plt.figure(figsize=(12, 6))
        plt.plot(test_data.index[-100:], test_data.values[-100:], label='Historical')
        plt.plot(forecast_dates, forecast, 'r-', label='Forecast')
        plt.title(f"{TICKER} - {forecast_steps}-Day Price Forecast")
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        
        # Save the forecast plot
        os.makedirs('output/forecasts', exist_ok=True)
        forecast_plot_path = f"output/forecasts/{TICKER}_LSTM_Forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(forecast_plot_path)
        plt.close()
        logger.info(f"Forecast plot saved to {forecast_plot_path}")
        
        # Generate comparison plots
        logger.info("\n=== Model Comparison ===")
        for metric in ['MAE', 'RMSE', 'MAPE']:
            plot_comparison(all_metrics, metric)
        
        # Print final metrics
        logger.info("\n=== Final Model Metrics ===")
        for model_name, metrics in all_metrics.items():
            logger.info(f"\n{model_name}:")
            for metric_name, value in metrics.items():
                logger.info(f"  {metric_name}: {value:.6f}")
        
        logger.info("\nForecasting completed successfully!")
        
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
