#!/usr/bin/env python3
"""
Financial Data Preprocessing and Analysis Module.

This module provides comprehensive functionality for fetching, cleaning,
and analyzing financial time series data using yfinance and pandas.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats
import os
import warnings
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Union
from datetime import datetime, timedelta
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class FinancialDataProcessor:
    """Comprehensive financial data processing and analysis class."""
    
    def __init__(self, output_dir: str = "data/output", data_dir: str = "data/scrap_data"):
        """
        Initialize the FinancialDataProcessor.
        
        Args:
            output_dir: Directory for processed data outputs
            data_dir: Directory for raw scraped data
        """
        self.output_dir = Path(output_dir)
        self.data_dir = Path(data_dir)
        self._ensure_directories()
        
    def _ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Directories ensured: {self.output_dir}, {self.data_dir}")
    
    def fetch_financial_data(self, 
                           tickers: List[str], 
                           start_date: str, 
                           end_date: str,
                           interval: str = "1d") -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Fetch financial data for given tickers using yfinance.
        
        Args:
            tickers: List of ticker symbols
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            interval: Data interval (1d, 1wk, 1mo)
            
        Returns:
            Tuple of (adjusted_close_df, volume_df) or (None, None) if failed
        """
        try:
            logger.info(f"Fetching data for {tickers} from {start_date} to {end_date}")
            
            # Download data for all tickers
            data = yf.download(
                tickers,
                start=start_date,
                end=end_date,
                interval=interval,
                progress=False,
                group_by='ticker',
                auto_adjust=True,
                prepost=False
            )
            
            if data.empty:
                raise ValueError("No data fetched for the given tickers and date range")
            
            # Process data based on structure
            adj_close, volume = self._process_downloaded_data(data, tickers)
            
            # Save individual ticker data
            self._save_individual_ticker_data(data, tickers)
            
            # Save combined data
            if adj_close is not None:
                adj_close.to_csv(self.data_dir / "adj_close_data.csv")
                logger.info(f"Adjusted close data saved: {adj_close.shape}")
            
            if volume is not None:
                volume.to_csv(self.data_dir / "volume_data.csv")
                logger.info(f"Volume data saved: {volume.shape}")
            
            return adj_close, volume
            
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            return None, None
    
    def _process_downloaded_data(self, data: pd.DataFrame, tickers: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process downloaded yfinance data into clean DataFrames."""
        adj_close = pd.DataFrame()
        volume = pd.DataFrame()
        
        # Handle MultiIndex columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            for ticker in tickers:
                if ticker in data.columns.levels[0]:
                    # Extract adjusted close (preferred) or close
                    close_cols = ['Adj Close', 'Close']
                    close_col = None
                    for col in close_cols:
                        if (ticker, col) in data.columns:
                            close_col = col
                            break
                    
                    if close_col:
                        adj_close[ticker] = data[(ticker, close_col)]
                    
                    # Extract volume
                    if (ticker, 'Volume') in data.columns:
                        volume[ticker] = data[(ticker, 'Volume')]
        else:
            # Single ticker case
            ticker = tickers[0]
            close_cols = ['Adj Close', 'Close']
            close_col = None
            for col in close_cols:
                if col in data.columns:
                    close_col = col
                    break
            
            if close_col:
                adj_close[ticker] = data[close_col]
            
            if 'Volume' in data.columns:
                volume[ticker] = data['Volume']
        
        return adj_close, volume
    
    def _save_individual_ticker_data(self, data: pd.DataFrame, tickers: List[str]) -> None:
        """Save individual ticker data to separate CSV files."""
        for ticker in tickers:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    ticker_data = data[ticker]
                else:
                    ticker_data = data
                
                ticker_data.to_csv(self.data_dir / f"{ticker}_data.csv")
                logger.info(f"Individual data saved for {ticker}")
            except Exception as e:
                logger.warning(f"Failed to save individual data for {ticker}: {e}")
    
    def clean_financial_data(self, 
                           adj_close: pd.DataFrame, 
                           volume: Optional[pd.DataFrame] = None,
                           method: str = "interpolate") -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Clean financial data by handling missing values and outliers.
        
        Args:
            adj_close: Adjusted close prices DataFrame
            volume: Volume data DataFrame (optional)
            method: Method for handling missing values ('interpolate', 'ffill', 'bfill')
            
        Returns:
            Tuple of cleaned (adj_close, volume) DataFrames
        """
        try:
            logger.info("Cleaning financial data...")
            
            # Clean adjusted close data
            cleaned_adj_close = self._clean_price_data(adj_close, method)
            
            # Clean volume data if provided
            cleaned_volume = None
            if volume is not None:
                cleaned_volume = self._clean_volume_data(volume, method)
            
            # Save cleaned data
            cleaned_adj_close.to_csv(self.output_dir / "adj_close_cleaned.csv")
            if cleaned_volume is not None:
                cleaned_volume.to_csv(self.output_dir / "volume_cleaned.csv")
            
            logger.info("Data cleaning completed successfully")
            return cleaned_adj_close, cleaned_volume
            
        except Exception as e:
            logger.error(f"Error cleaning data: {e}")
            return adj_close, volume
    
    def _clean_price_data(self, data: pd.DataFrame, method: str) -> pd.DataFrame:
        """Clean price data by handling missing values and outliers."""
        cleaned_data = data.copy()
        
        # Handle missing values
        if method == "interpolate":
            cleaned_data = cleaned_data.interpolate(method='time')
        elif method == "ffill":
            cleaned_data = cleaned_data.fillna(method='ffill')
        elif method == "bfill":
            cleaned_data = cleaned_data.fillna(method='bfill')
        
        # Forward fill any remaining NaNs
        cleaned_data = cleaned_data.fillna(method='ffill').fillna(method='bfill')
        
        # Remove outliers using IQR method
        cleaned_data = self._remove_outliers_iqr(cleaned_data)
        
        return cleaned_data
    
    def _clean_volume_data(self, data: pd.DataFrame, method: str) -> pd.DataFrame:
        """Clean volume data by handling missing values and outliers."""
        cleaned_data = data.copy()
        
        # Handle missing values
        if method == "interpolate":
            cleaned_data = cleaned_data.interpolate(method='time')
        elif method == "ffill":
            cleaned_data = cleaned_data.fillna(method='ffill')
        elif method == "bfill":
            cleaned_data = cleaned_data.fillna(method='bfill')
        
        # Forward fill any remaining NaNs
        cleaned_data = cleaned_data.fillna(method='ffill').fillna(method='bfill')
        
        # Remove extreme outliers (volume can have very large spikes)
        cleaned_data = self._remove_outliers_iqr(cleaned_data, factor=3.0)
        
        return cleaned_data
    
    def _remove_outliers_iqr(self, data: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
        """Remove outliers using the Interquartile Range method."""
        cleaned_data = data.copy()
        
        for column in cleaned_data.columns:
            Q1 = cleaned_data[column].quantile(0.25)
            Q3 = cleaned_data[column].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - factor * IQR
            upper_bound = Q3 + factor * IQR
            
            # Replace outliers with NaN
            outliers_mask = (cleaned_data[column] < lower_bound) | (cleaned_data[column] > upper_bound)
            cleaned_data.loc[outliers_mask, column] = np.nan
        
        # Interpolate the NaN values created by outlier removal
        cleaned_data = cleaned_data.interpolate(method='time')
        
        return cleaned_data
    
    def calculate_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate various return metrics from price data.
        
        Args:
            prices: Price DataFrame with datetime index
            
        Returns:
            DataFrame with return metrics
        """
        try:
            logger.info("Calculating return metrics...")
            
            returns = pd.DataFrame(index=prices.index)
            
            # Daily returns
            returns['daily_returns'] = prices.pct_change()
            
            # Log returns
            returns['log_returns'] = np.log(prices / prices.shift(1))
            
            # Cumulative returns
            returns['cumulative_returns'] = (1 + returns['daily_returns']).cumprod()
            
            # Rolling returns (30-day)
            returns['rolling_30d_returns'] = prices.pct_change(periods=30)
            
            # Rolling returns (252-day annual)
            returns['rolling_annual_returns'] = prices.pct_change(periods=252)
            
            # Remove first row (NaN from pct_change)
            returns = returns.dropna()
            
            # Save returns
            returns.to_csv(self.output_dir / "returns_analysis.csv")
            logger.info(f"Returns calculated and saved: {returns.shape}")
            
            return returns
            
        except Exception as e:
            logger.error(f"Error calculating returns: {e}")
            return pd.DataFrame()
    
    def calculate_risk_metrics(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate comprehensive risk metrics for the portfolio.
        
        Args:
            returns: Returns DataFrame
            
        Returns:
            DataFrame with risk metrics
        """
        try:
            logger.info("Calculating risk metrics...")
            
            risk_metrics = {}
            
            for column in returns.columns:
                if 'returns' in column.lower():
                    series = returns[column].dropna()
                    
                    metrics = {
                        'mean': series.mean(),
                        'std': series.std(),
                        'skewness': series.skew(),
                        'kurtosis': series.kurtosis(),
                        'var_95': series.quantile(0.05),  # 95% VaR
                        'var_99': series.quantile(0.01),  # 99% VaR
                        'max_drawdown': self._calculate_max_drawdown(series),
                        'sharpe_ratio': self._calculate_sharpe_ratio(series),
                        'calmar_ratio': self._calculate_calmar_ratio(series)
                    }
                    
                    risk_metrics[column] = metrics
            
            # Convert to DataFrame
            risk_df = pd.DataFrame(risk_metrics).T
            
            # Save risk metrics
            risk_df.to_csv(self.output_dir / "risk_metrics.csv")
            logger.info(f"Risk metrics calculated and saved: {risk_df.shape}")
            
            return risk_df
            
        except Exception as e:
            logger.error(f"Error calculating risk metrics: {e}")
            return pd.DataFrame()
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown from returns series."""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio (annualized)."""
        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        return np.sqrt(252) * excess_returns.mean() / returns.std()
    
    def _calculate_calmar_ratio(self, returns: pd.Series) -> float:
        """Calculate Calmar ratio (annualized return / max drawdown)."""
        annual_return = (1 + returns.mean()) ** 252 - 1
        max_dd = abs(self._calculate_max_drawdown(returns))
        return annual_return / max_dd if max_dd != 0 else 0
    
    def perform_stationarity_tests(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Perform Augmented Dickey-Fuller test for stationarity.
        
        Args:
            data: DataFrame with time series data
            
        Returns:
            DataFrame with stationarity test results
        """
        try:
            logger.info("Performing stationarity tests...")
            
            results = {}
            
            for column in data.columns:
                series = data[column].dropna()
                
                if len(series) < 10:  # Need sufficient data for ADF test
                    continue
                
                try:
                    adf_result = adfuller(series)
                    
                    results[column] = {
                        'adf_statistic': adf_result[0],
                        'p_value': adf_result[1],
                        'critical_values': adf_result[4],
                        'is_stationary': adf_result[1] < 0.05
                    }
                except Exception as e:
                    logger.warning(f"ADF test failed for {column}: {e}")
                    results[column] = {'error': str(e)}
            
            # Convert to DataFrame
            results_df = pd.DataFrame(results).T
            
            # Save results
            results_df.to_csv(self.output_dir / "stationarity_tests.csv")
            logger.info(f"Stationarity tests completed and saved: {results_df.shape}")
            
            return results_df
            
        except Exception as e:
            logger.error(f"Error performing stationarity tests: {e}")
            return pd.DataFrame()
    
    def create_visualizations(self, 
                            prices: pd.DataFrame, 
                            returns: pd.DataFrame, 
                            risk_metrics: pd.DataFrame) -> None:
        """
        Create comprehensive visualizations for financial analysis.
        
        Args:
            prices: Price DataFrame
            returns: Returns DataFrame
            risk_metrics: Risk metrics DataFrame
        """
        try:
            logger.info("Creating visualizations...")
            
            # Set up the plotting grid
            fig, axes = plt.subplots(3, 2, figsize=(20, 15))
            fig.suptitle('Financial Data Analysis Dashboard', fontsize=16, fontweight='bold')
            
            # 1. Price trends
            self._plot_price_trends(prices, axes[0, 0])
            
            # 2. Daily returns distribution
            self._plot_returns_distribution(returns, axes[0, 1])
            
            # 3. Rolling volatility
            self._plot_rolling_volatility(returns, axes[1, 0])
            
            # 4. Cumulative returns
            self._plot_cumulative_returns(returns, axes[1, 1])
            
            # 5. Risk metrics comparison
            self._plot_risk_metrics(risk_metrics, axes[2, 0])
            
            # 6. Correlation heatmap
            self._plot_correlation_heatmap(returns, axes[2, 1])
            
            plt.tight_layout()
            
            # Save the comprehensive plot
            plot_path = self.output_dir / "financial_analysis_dashboard.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Visualizations saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error creating visualizations: {e}")
    
    def _plot_price_trends(self, prices: pd.DataFrame, ax: plt.Axes) -> None:
        """Plot price trends for all assets."""
        for column in prices.columns:
            ax.plot(prices.index, prices[column], label=column, linewidth=1.5)
        
        ax.set_title('Price Trends Over Time')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_returns_distribution(self, returns: pd.DataFrame, ax: plt.Axes) -> None:
        """Plot distribution of daily returns."""
        for column in returns.columns:
            if 'daily' in column.lower():
                ax.hist(returns[column].dropna(), bins=50, alpha=0.7, label=column, density=True)
        
        ax.set_title('Daily Returns Distribution')
        ax.set_xlabel('Daily Returns')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_rolling_volatility(self, returns: pd.DataFrame, ax: plt.Axes) -> None:
        """Plot rolling volatility (30-day)."""
        for column in returns.columns:
            if 'daily' in column.lower():
                rolling_vol = returns[column].rolling(window=30).std() * np.sqrt(252)
                ax.plot(returns.index, rolling_vol, label=f'{column} (30d)', linewidth=1.5)
        
        ax.set_title('Rolling Volatility (30-day)')
        ax.set_xlabel('Date')
        ax.set_ylabel('Annualized Volatility')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_cumulative_returns(self, returns: pd.DataFrame, ax: plt.Axes) -> None:
        """Plot cumulative returns."""
        for column in returns.columns:
            if 'cumulative' in column.lower():
                ax.plot(returns.index, returns[column], label=column, linewidth=1.5)
        
        ax.set_title('Cumulative Returns')
        ax.set_xlabel('Date')
        ax.set_ylabel('Cumulative Return')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_risk_metrics(self, risk_metrics: pd.DataFrame, ax: plt.Axes) -> None:
        """Plot key risk metrics comparison."""
        if risk_metrics.empty:
            ax.text(0.5, 0.5, 'No risk metrics available', ha='center', va='center')
            return
        
        # Select key metrics for visualization
        key_metrics = ['sharpe_ratio', 'std', 'max_drawdown']
        available_metrics = [m for m in key_metrics if m in risk_metrics.columns]
        
        if available_metrics:
            risk_metrics[available_metrics].plot(kind='bar', ax=ax)
            ax.set_title('Risk Metrics Comparison')
            ax.set_xlabel('Asset/Series')
            ax.set_ylabel('Metric Value')
            ax.legend()
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
    
    def _plot_correlation_heatmap(self, returns: pd.DataFrame, ax: plt.Axes) -> None:
        """Plot correlation heatmap for returns."""
        # Select only return columns
        return_cols = [col for col in returns.columns if 'returns' in col.lower()]
        
        if len(return_cols) > 1:
            corr_matrix = returns[return_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
            ax.set_title('Returns Correlation Matrix')
        else:
            ax.text(0.5, 0.5, 'Insufficient data for correlation', ha='center', va='center')
    
    def generate_summary_report(self, 
                              prices: pd.DataFrame, 
                              returns: pd.DataFrame, 
                              risk_metrics: pd.DataFrame) -> str:
        """
        Generate a comprehensive summary report of the analysis.
        
        Args:
            prices: Price DataFrame
            returns: Returns DataFrame
            risk_metrics: Risk metrics DataFrame
            
        Returns:
            Summary report as string
        """
        try:
            logger.info("Generating summary report...")
            
            report = []
            report.append("=" * 80)
            report.append("FINANCIAL DATA ANALYSIS SUMMARY REPORT")
            report.append("=" * 80)
            report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            report.append("")
            
            # Data overview
            report.append("DATA OVERVIEW:")
            report.append("-" * 40)
            report.append(f"Analysis period: {prices.index.min().strftime('%Y-%m-%d')} to {prices.index.max().strftime('%Y-%m-%d')}")
            report.append(f"Number of assets: {len(prices.columns)}")
            report.append(f"Total observations: {len(prices)}")
            report.append(f"Assets analyzed: {', '.join(prices.columns)}")
            report.append("")
            
            # Key statistics
            report.append("KEY STATISTICS:")
            report.append("-" * 40)
            for asset in prices.columns:
                asset_prices = prices[asset].dropna()
                report.append(f"{asset}:")
                report.append(f"  - Starting price: ${asset_prices.iloc[0]:.2f}")
                report.append(f"  - Ending price: ${asset_prices.iloc[-1]:.2f}")
                report.append(f"  - Total return: {((asset_prices.iloc[-1] / asset_prices.iloc[0]) - 1) * 100:.2f}%")
                report.append("")
            
            # Risk metrics summary
            if not risk_metrics.empty:
                report.append("RISK METRICS SUMMARY:")
                report.append("-" * 40)
                for asset in risk_metrics.index:
                    if 'sharpe_ratio' in risk_metrics.columns:
                        sharpe = risk_metrics.loc[asset, 'sharpe_ratio']
                        report.append(f"{asset} Sharpe Ratio: {sharpe:.3f}")
                report.append("")
            
            # Recommendations
            report.append("RECOMMENDATIONS:")
            report.append("-" * 40)
            report.append("1. Review risk metrics for portfolio optimization")
            report.append("2. Consider correlation analysis for diversification")
            report.append("3. Monitor volatility trends for risk management")
            report.append("4. Use stationarity tests for time series modeling")
            report.append("")
            
            report.append("=" * 80)
            
            summary_text = "\n".join(report)
            
            # Save report
            report_path = self.output_dir / "analysis_summary_report.txt"
            with open(report_path, 'w') as f:
                f.write(summary_text)
            
            logger.info(f"Summary report saved to {report_path}")
            return summary_text
            
        except Exception as e:
            logger.error(f"Error generating summary report: {e}")
            return f"Error generating report: {e}"


def main():
    """Main function for standalone execution."""
    # Example usage
    processor = FinancialDataProcessor()
    
    # Define parameters
    tickers = ['TSLA', 'BND', 'SPY']
    start_date = '2015-07-01'
    end_date = '2025-07-31'
    
    try:
        # Fetch data
        adj_close, volume = processor.fetch_financial_data(tickers, start_date, end_date)
        
        if adj_close is not None:
            # Clean data
            cleaned_prices, cleaned_volume = processor.clean_financial_data(adj_close, volume)
            
            # Calculate returns
            returns = processor.calculate_returns(cleaned_prices)
            
            # Calculate risk metrics
            risk_metrics = processor.calculate_risk_metrics(returns)
            
            # Perform stationarity tests
            stationarity_results = processor.perform_stationarity_tests(cleaned_prices)
            
            # Create visualizations
            processor.create_visualizations(cleaned_prices, returns, risk_metrics)
            
            # Generate summary report
            summary = processor.generate_summary_report(cleaned_prices, returns, risk_metrics)
            
            print("Data processing completed successfully!")
            print(summary)
            
        else:
            print("Failed to fetch data")
            
    except Exception as e:
        logger.error(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()
