#!/usr/bin/env python3
"""
Time Series Forecasting Models Module.

This module provides comprehensive time series forecasting capabilities
using ARIMA and LSTM models with proper evaluation and visualization.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
from pmdarima import auto_arima
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os
import warnings
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Union, Any
from datetime import datetime
import joblib
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class TimeSeriesForecaster:
    """Comprehensive time series forecasting class with ARIMA and LSTM models."""
    
    def __init__(self, output_dir: str = "data/output", models_dir: str = "models"):
        """
        Initialize the TimeSeriesForecaster.
        
        Args:
            output_dir: Directory for forecast outputs
            models_dir: Directory for saved models
        """
        self.output_dir = Path(output_dir)
        self.models_dir = Path(models_dir)
        self._ensure_directories()
        
        # Model storage
        self.arima_model = None
        self.lstm_model = None
        self.scaler = MinMaxScaler()
        
    def _ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Directories ensured: {self.output_dir}, {self.models_dir}")
    
    def prepare_data(self, 
                    data_path: str, 
                    train_end: str = '2023-12-31', 
                    test_start: str = '2024-01-01',
                    max_test_end: str = '2025-07-31') -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
        """
        Load and split time series data into training and testing sets.
        
        Args:
            data_path: Path to CSV data file
            train_end: End date for training data (YYYY-MM-DD)
            test_start: Start date for testing data (YYYY-MM-DD)
            max_test_end: Maximum end date for test data
            
        Returns:
            Tuple of (train_data, test_data) or (None, None) if failed
        """
        try:
            logger.info(f"Loading data from {data_path}")
            
            # Load data
            df = pd.read_csv(data_path)
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            
            # Handle different column names
            price_cols = ['Adj Close', 'Close', 'adj close', 'close']
            price_col = None
            for col in price_cols:
                if col in df.columns:
                    price_col = col
                    break
            
            if price_col is None:
                raise ValueError(f"No price column found. Available columns: {df.columns.tolist()}")
            
            adj_close = df[price_col]
            
            # Handle missing values
            adj_close = adj_close.fillna(method='ffill').fillna(method='bfill')
            
            # Split data
            train_data = adj_close[:train_end]
            test_data = adj_close[test_start:max_test_end]
            
            # Validation
            if train_data.empty or test_data.empty:
                raise ValueError("Training or testing data is empty. Check date range.")
            
            if train_data.isna().any() or test_data.isna().any():
                raise ValueError("NaN values found in train or test data after cleaning.")
            
            logger.info(f"Data prepared successfully. Train: {train_data.shape}, Test: {test_data.shape}")
            logger.info(f"Date range - Train: {train_data.index.min()} to {train_data.index.max()}")
            logger.info(f"Date range - Test: {test_data.index.min()} to {test_data.index.max()}")
            
            return train_data, test_data
            
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            return None, None
    
    def fit_arima_model(self, 
                       train_data: pd.Series, 
                       test_data: pd.Series,
                       seasonal: bool = True,
                       m: int = 12) -> Tuple[Optional[pd.Series], Optional[Any]]:
        """
        Fit ARIMA model using auto_arima and generate forecasts.
        
        Args:
            train_data: Training data series
            test_data: Test data series (for index alignment)
            seasonal: Whether to include seasonal components
            m: Seasonal period
            
        Returns:
            Tuple of (forecast_series, fitted_model) or (None, None) if failed
        """
        try:
            logger.info("Fitting ARIMA model...")
            
            # Fit ARIMA model
            self.arima_model = auto_arima(
                train_data,
                start_p=0, start_q=0,
                max_p=5, max_d=2, max_q=5,
                seasonal=seasonal,
                m=m,
                stepwise=True,
                trace=True,
                error_action='warn',
                suppress_warnings=True,
                random_state=42
            )
            
            logger.info(f"ARIMA model fitted: {self.arima_model.summary()}")
            
            # Generate forecast
            forecast_values = self.arima_model.predict(n_periods=len(test_data))
            
            # Create forecast series with test index
            forecast_series = pd.Series(forecast_values, index=test_data.index)
            
            # Save model
            self._save_arima_model()
            
            # Save forecast
            self._save_forecast(forecast_series, 'arima')
            
            logger.info("ARIMA model fitting completed successfully")
            return forecast_series, self.arima_model
            
        except Exception as e:
            logger.error(f"Error fitting ARIMA model: {e}")
            return None, None
    
    def fit_lstm_model(self, 
                      train_data: pd.Series, 
                      test_data: pd.Series,
                      lookback: int = 60,
                      lstm_units: int = 50,
                      dropout_rate: float = 0.2,
                      epochs: int = 100,
                      batch_size: int = 32) -> Tuple[Optional[pd.Series], Optional[Any]]:
        """
        Fit LSTM model and generate forecasts.
        
        Args:
            train_data: Training data series
            test_data: Test data series
            lookback: Number of previous time steps to consider
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate for regularization
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Tuple of (forecast_series, fitted_model) or (None, None) if failed
        """
        try:
            logger.info("Fitting LSTM model...")
            
            # Prepare data for LSTM
            X_train, y_train = self._prepare_lstm_data(train_data, lookback)
            X_test, y_test = self._prepare_lstm_data(test_data, lookback)
            
            # Build LSTM model
            self.lstm_model = self._build_lstm_model(
                input_shape=(X_train.shape[1], 1),
                lstm_units=lstm_units,
                dropout_rate=dropout_rate
            )
            
            # Callbacks for better training
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
            ]
            
            # Train model
            history = self.lstm_model.fit(
                X_train, y_train,
                validation_data=(X_test, y_test),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=1
            )
            
            # Generate forecast
            forecast_values = self._generate_lstm_forecast(test_data, lookback)
            forecast_series = pd.Series(forecast_values, index=test_data.index)
            
            # Save model
            self._save_lstm_model()
            
            # Save forecast
            self._save_forecast(forecast_series, 'lstm')
            
            # Save training history
            self._save_training_history(history)
            
            logger.info("LSTM model fitting completed successfully")
            return forecast_series, self.lstm_model
            
        except Exception as e:
            logger.error(f"Error fitting LSTM model: {e}")
            return None, None
    
    def _prepare_lstm_data(self, data: pd.Series, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for LSTM model with sliding window approach."""
        # Scale data
        scaled_data = self.scaler.fit_transform(data.values.reshape(-1, 1))
        
        X, y = [], []
        for i in range(lookback, len(scaled_data)):
            X.append(scaled_data[i-lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        return np.array(X), np.array(y)
    
    def _build_lstm_model(self, input_shape: Tuple[int, int], lstm_units: int, dropout_rate: float) -> Sequential:
        """Build LSTM model architecture."""
        model = Sequential([
            LSTM(lstm_units, return_sequences=True, input_shape=input_shape),
            BatchNormalization(),
            Dropout(dropout_rate),
            
            LSTM(lstm_units // 2, return_sequences=False),
            BatchNormalization(),
            Dropout(dropout_rate),
            
            Dense(lstm_units // 4, activation='relu'),
            Dropout(dropout_rate),
            
            Dense(1, activation='linear')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def _generate_lstm_forecast(self, test_data: pd.Series, lookback: int) -> np.ndarray:
        """Generate forecasts using trained LSTM model."""
        # Use last lookback values from training data for initial prediction
        last_sequence = test_data.iloc[:lookback].values.reshape(-1, 1)
        scaled_sequence = self.scaler.transform(last_sequence)
        
        forecasts = []
        current_sequence = scaled_sequence[-lookback:].reshape(1, lookback, 1)
        
        for _ in range(len(test_data)):
            # Predict next value
            next_pred = self.lstm_model.predict(current_sequence, verbose=0)
            forecasts.append(next_pred[0, 0])
            
            # Update sequence for next prediction
            current_sequence = np.roll(current_sequence, -1, axis=1)
            current_sequence[0, -1, 0] = next_pred[0, 0]
        
        # Inverse transform
        return self.scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).flatten()
    
    def evaluate_models(self, 
                       test_data: pd.Series, 
                       arima_forecast: Optional[pd.Series] = None,
                       lstm_forecast: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Evaluate forecasting models using multiple metrics.
        
        Args:
            test_data: Actual test data
            arima_forecast: ARIMA forecast series
            lstm_forecast: LSTM forecast series
            
        Returns:
            DataFrame with evaluation metrics
        """
        try:
            logger.info("Evaluating forecasting models...")
            
            evaluation_results = {}
            
            # Evaluate ARIMA model
            if arima_forecast is not None:
                arima_metrics = self._calculate_metrics(test_data, arima_forecast)
                evaluation_results['ARIMA'] = arima_metrics
            
            # Evaluate LSTM model
            if lstm_forecast is not None:
                lstm_metrics = self._calculate_metrics(test_data, lstm_forecast)
                evaluation_results['LSTM'] = lstm_metrics
            
            # Convert to DataFrame
            evaluation_df = pd.DataFrame(evaluation_results).T
            
            # Save evaluation results
            evaluation_df.to_csv(self.output_dir / "model_evaluation.csv")
            logger.info(f"Model evaluation completed and saved: {evaluation_df.shape}")
            
            return evaluation_df
            
        except Exception as e:
            logger.error(f"Error evaluating models: {e}")
            return pd.DataFrame()
    
    def _calculate_metrics(self, actual: pd.Series, forecast: pd.Series) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        # Align data
        aligned_data = pd.concat([actual, forecast], axis=1).dropna()
        if len(aligned_data) == 0:
            return {'error': 'No aligned data for evaluation'}
        
        actual_aligned = aligned_data.iloc[:, 0]
        forecast_aligned = aligned_data.iloc[:, 1]
        
        metrics = {
            'MAE': mean_absolute_error(actual_aligned, forecast_aligned),
            'RMSE': np.sqrt(mean_squared_error(actual_aligned, forecast_aligned)),
            'MAPE': mean_absolute_percentage_error(actual_aligned, forecast_aligned) * 100,
            'MAE_%': (mean_absolute_error(actual_aligned, forecast_aligned) / actual_aligned.mean()) * 100,
            'Correlation': actual_aligned.corr(forecast_aligned),
            'Direction_Accuracy': self._calculate_direction_accuracy(actual_aligned, forecast_aligned)
        }
        
        return metrics
    
    def _calculate_direction_accuracy(self, actual: pd.Series, forecast: pd.Series) -> float:
        """Calculate direction accuracy (percentage of correct trend predictions)."""
        actual_direction = np.diff(actual) > 0
        forecast_direction = np.diff(forecast) > 0
        
        correct_directions = np.sum(actual_direction == forecast_direction)
        total_directions = len(actual_direction)
        
        return (correct_directions / total_directions) * 100 if total_directions > 0 else 0
    
    def create_forecast_visualizations(self, 
                                     test_data: pd.Series,
                                     arima_forecast: Optional[pd.Series] = None,
                                     lstm_forecast: Optional[pd.Series] = None) -> None:
        """
        Create comprehensive visualizations for forecasting results.
        
        Args:
            test_data: Actual test data
            arima_forecast: ARIMA forecast series
            lstm_forecast: LSTM forecast series
        """
        try:
            logger.info("Creating forecast visualizations...")
            
            # Set up the plotting grid
            fig, axes = plt.subplots(2, 2, figsize=(20, 12))
            fig.suptitle('Time Series Forecasting Results', fontsize=16, fontweight='bold')
            
            # 1. Actual vs Forecasts
            self._plot_actual_vs_forecasts(test_data, arima_forecast, lstm_forecast, axes[0, 0])
            
            # 2. Forecast Errors
            self._plot_forecast_errors(test_data, arima_forecast, lstm_forecast, axes[0, 1])
            
            # 3. Residuals Analysis
            if arima_forecast is not None:
                self._plot_residuals(test_data, arima_forecast, 'ARIMA', axes[1, 0])
            elif lstm_forecast is not None:
                self._plot_residuals(test_data, lstm_forecast, 'LSTM', axes[1, 0])
            
            # 4. Model Comparison
            self._plot_model_comparison(test_data, arima_forecast, lstm_forecast, axes[1, 1])
            
            plt.tight_layout()
            
            # Save the comprehensive plot
            plot_path = self.output_dir / "forecasting_results_dashboard.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Forecast visualizations saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error creating forecast visualizations: {e}")
    
    def _plot_actual_vs_forecasts(self, test_data: pd.Series, 
                                 arima_forecast: Optional[pd.Series],
                                 lstm_forecast: Optional[pd.Series], 
                                 ax: plt.Axes) -> None:
        """Plot actual data vs forecasts."""
        ax.plot(test_data.index, test_data.values, label='Actual', linewidth=2, color='black')
        
        if arima_forecast is not None:
            ax.plot(arima_forecast.index, arima_forecast.values, label='ARIMA Forecast', 
                   linewidth=1.5, linestyle='--', alpha=0.8)
        
        if lstm_forecast is not None:
            ax.plot(lstm_forecast.index, lstm_forecast.values, label='LSTM Forecast', 
                   linewidth=1.5, linestyle=':', alpha=0.8)
        
        ax.set_title('Actual vs Forecasted Values')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_forecast_errors(self, test_data: pd.Series,
                             arima_forecast: Optional[pd.Series],
                             lstm_forecast: Optional[pd.Series], 
                             ax: plt.Axes) -> None:
        """Plot forecast errors over time."""
        if arima_forecast is not None:
            arima_errors = test_data - arima_forecast
            ax.plot(arima_errors.index, arima_errors.values, label='ARIMA Errors', 
                   linewidth=1, alpha=0.7)
        
        if lstm_forecast is not None:
            lstm_errors = test_data - lstm_forecast
            ax.plot(lstm_errors.index, lstm_errors.values, label='LSTM Errors', 
                   linewidth=1, alpha=0.7)
        
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax.set_title('Forecast Errors Over Time')
        ax.set_xlabel('Date')
        ax.set_ylabel('Error ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_residuals(self, test_data: pd.Series, forecast: pd.Series, 
                       model_name: str, ax: plt.Axes) -> None:
        """Plot residuals analysis."""
        residuals = test_data - forecast
        
        # Residuals vs fitted
        ax.scatter(forecast.values, residuals.values, alpha=0.6, s=20)
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.8)
        ax.set_title(f'{model_name} Residuals Analysis')
        ax.set_xlabel('Forecasted Values')
        ax.set_ylabel('Residuals')
        ax.grid(True, alpha=0.3)
    
    def _plot_model_comparison(self, test_data: pd.Series,
                             arima_forecast: Optional[pd.Series],
                             lstm_forecast: Optional[pd.Series], 
                             ax: plt.Axes) -> None:
        """Plot model comparison metrics."""
        models = []
        mae_values = []
        
        if arima_forecast is not None:
            models.append('ARIMA')
            mae_values.append(mean_absolute_error(test_data, arima_forecast))
        
        if lstm_forecast is not None:
            models.append('LSTM')
            mae_values.append(mean_absolute_error(test_data, lstm_forecast))
        
        if models:
            bars = ax.bar(models, mae_values, alpha=0.7, color=['skyblue', 'lightcoral'])
            ax.set_title('Model Comparison (MAE)')
            ax.set_ylabel('Mean Absolute Error ($)')
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, mae_values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.2f}', ha='center', va='bottom')
    
    def _save_arima_model(self) -> None:
        """Save ARIMA model to disk."""
        if self.arima_model is not None:
            model_path = self.models_dir / "arima_model.pkl"
            joblib.dump(self.arima_model, model_path)
            logger.info(f"ARIMA model saved to {model_path}")
    
    def _save_lstm_model(self) -> None:
        """Save LSTM model to disk."""
        if self.lstm_model is not None:
            model_path = self.models_dir / "lstm_model.h5"
            self.lstm_model.save(model_path)
            logger.info(f"LSTM model saved to {model_path}")
    
    def _save_forecast(self, forecast: pd.Series, model_name: str) -> None:
        """Save forecast results to CSV."""
        forecast_path = self.output_dir / f"{model_name}_forecast.csv"
        forecast.to_csv(forecast_path)
        logger.info(f"{model_name.upper()} forecast saved to {forecast_path}")
    
    def _save_training_history(self, history: Any) -> None:
        """Save LSTM training history."""
        if hasattr(history, 'history'):
            history_path = self.output_dir / "lstm_training_history.json"
            with open(history_path, 'w') as f:
                json.dump(history.history, f, indent=2)
            logger.info(f"LSTM training history saved to {history_path}")
    
    def generate_forecast_report(self, 
                               test_data: pd.Series,
                               arima_forecast: Optional[pd.Series] = None,
                               lstm_forecast: Optional[pd.Series] = None,
                               evaluation_results: Optional[pd.DataFrame] = None) -> str:
        """
        Generate comprehensive forecast analysis report.
        
        Args:
            test_data: Actual test data
            arima_forecast: ARIMA forecast series
            lstm_forecast: LSTM forecast series
            evaluation_results: Model evaluation results
            
        Returns:
            Forecast report as string
        """
        try:
            logger.info("Generating forecast report...")
            
            report = []
            report.append("=" * 80)
            report.append("TIME SERIES FORECASTING ANALYSIS REPORT")
            report.append("=" * 80)
            report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append("")
            
            # Data overview
            report.append("DATA OVERVIEW:")
            report.append("-" * 40)
            report.append(f"Test period: {test_data.index.min().strftime('%Y-%m-%d')} to {test_data.index.max().strftime('%Y-%m-%d')}")
            report.append(f"Number of test observations: {len(test_data)}")
            report.append(f"Price range: ${test_data.min():.2f} to ${test_data.max():.2f}")
            report.append("")
            
            # Model performance summary
            if evaluation_results is not None and not evaluation_results.empty:
                report.append("MODEL PERFORMANCE SUMMARY:")
                report.append("-" * 40)
                for model in evaluation_results.index:
                    report.append(f"\n{model}:")
                    for metric, value in evaluation_results.loc[model].items():
                        if isinstance(value, float):
                            report.append(f"  - {metric}: {value:.4f}")
                        else:
                            report.append(f"  - {metric}: {value}")
                report.append("")
            
            # Model-specific insights
            if arima_forecast is not None:
                report.append("ARIMA MODEL INSIGHTS:")
                report.append("-" * 40)
                report.append(f"Model order: {self.arima_model.order if self.arima_model else 'N/A'}")
                report.append(f"Seasonal order: {self.arima_model.seasonal_order if self.arima_model else 'N/A'}")
                report.append("")
            
            if lstm_forecast is not None:
                report.append("LSTM MODEL INSIGHTS:")
                report.append("-" * 40)
                report.append("Architecture: LSTM-based neural network")
                report.append("Features: Sequential pattern learning")
                report.append("")
            
            # Recommendations
            report.append("RECOMMENDATIONS:")
            report.append("-" * 40)
            if arima_forecast is not None and lstm_forecast is not None:
                arima_mae = mean_absolute_error(test_data, arima_forecast)
                lstm_mae = mean_absolute_error(test_data, lstm_forecast)
                
                if arima_mae < lstm_mae:
                    report.append("1. ARIMA model shows better performance for this time series")
                    report.append("2. Consider using ARIMA for short-term forecasts")
                    report.append("3. LSTM may benefit from more training data or hyperparameter tuning")
                else:
                    report.append("1. LSTM model shows better performance for this time series")
                    report.append("2. Consider using LSTM for complex pattern recognition")
                    report.append("3. ARIMA may benefit from different parameter selection")
            else:
                report.append("1. Evaluate both models when available for comprehensive comparison")
                report.append("2. Consider ensemble methods for improved accuracy")
                report.append("3. Regular model retraining may improve performance")
            
            report.append("")
            report.append("=" * 80)
            
            summary_text = "\n".join(report)
            
            # Save report
            report_path = self.output_dir / "forecast_analysis_report.txt"
            with open(report_path, 'w') as f:
                f.write(summary_text)
            
            logger.info(f"Forecast report saved to {report_path}")
            return summary_text
            
        except Exception as e:
            logger.error(f"Error generating forecast report: {e}")
            return f"Error generating report: {e}"


def main():
    """Main function for standalone execution."""
    # Example usage
    forecaster = TimeSeriesForecaster()
    
    # Define parameters
    data_path = "data/TSLA_data.csv"
    train_end = '2023-12-31'
    test_start = '2024-01-01'
    test_end = '2025-07-31'
    
    try:
        # Prepare data
        train_data, test_data = forecaster.prepare_data(data_path, train_end, test_start, test_end)
        
        if train_data is not None and test_data is not None:
            # Fit ARIMA model
            arima_forecast, arima_model = forecaster.fit_arima_model(train_data, test_data)
            
            # Fit LSTM model
            lstm_forecast, lstm_model = forecaster.fit_lstm_model(train_data, test_data)
            
            # Evaluate models
            evaluation_results = forecaster.evaluate_models(test_data, arima_forecast, lstm_forecast)
            
            # Create visualizations
            forecaster.create_forecast_visualizations(test_data, arima_forecast, lstm_forecast)
            
            # Generate report
            report = forecaster.generate_forecast_report(
                test_data, arima_forecast, lstm_forecast, evaluation_results
            )
            
            print("Forecasting analysis completed successfully!")
            print(report)
            
        else:
            print("Failed to prepare data")
            
    except Exception as e:
        logger.error(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()