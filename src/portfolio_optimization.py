#!/usr/bin/env python3
"""
Portfolio Optimization Module using Modern Portfolio Theory.

This module implements comprehensive portfolio optimization using
Modern Portfolio Theory with Monte Carlo simulation and efficient frontier analysis.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Union, Any
from datetime import datetime
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class PortfolioOptimizer:
    """Comprehensive portfolio optimization using Modern Portfolio Theory."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the PortfolioOptimizer.
        
        Args:
            config_path: Path to configuration file (YAML format)
        """
        self.config = self._load_config(config_path)
        self._validate_config()
        self._setup_directories()
        
        # Portfolio data
        self.prices = None
        self.returns = None
        self.covariance_matrix = None
        self.expected_returns = None
        
        # Optimization results
        self.optimal_weights = {}
        self.efficient_frontier = None
        self.portfolio_metrics = {}
        
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from file or use defaults."""
        default_config = {
            'data_paths': {
                'tsla': 'data/TSLA_data.csv',
                'bnd': 'data/BND_data.csv',
                'spy': 'data/SPY_data.csv',
                'tsla_forecast': 'data/output/arima_forecast.csv'
            },
            'columns': {
                'date_col': 'Date',
                'price_col': 'Close'
            },
            'output': {
                'output_dir': 'data/output',
                'frontier_png': 'efficient_frontier.png',
                'frontier_csv': 'efficient_frontier_samples.csv',
                'summary_json': 'portfolio_summary.json',
                'summary_txt': 'portfolio_summary.txt'
            },
            'optimization': {
                'n_portfolios': 50000,
                'risk_free_rate': 0.02,  # Annual rate
                'trading_days': 252,
                'confidence_level': 0.05  # For VaR calculation
            }
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    file_config = yaml.safe_load(f)
                default_config.update(file_config)
                logger.info(f"Configuration loaded from {config_path}")
            except Exception as e:
                logger.warning(f"Failed to load config from {config_path}: {e}")
                logger.info("Using default configuration")
        
        return default_config
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        required_paths = ['tsla', 'bnd', 'spy']
        for asset in required_paths:
            if not os.path.exists(self.config['data_paths'][asset]):
                logger.warning(f"Data file not found: {self.config['data_paths'][asset]}")
        
        # Validate optimization parameters
        if self.config['optimization']['n_portfolios'] <= 0:
            raise ValueError("Number of portfolios must be positive")
        
        if not (0 < self.config['optimization']['risk_free_rate'] < 1):
            raise ValueError("Risk-free rate must be between 0 and 1")
    
    def _setup_directories(self) -> None:
        """Create necessary output directories."""
        output_dir = Path(self.config['output']['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory ensured: {output_dir}")
    
    def load_historical_data(self) -> bool:
        """
        Load and prepare historical price data for portfolio optimization.
        
        Returns:
            bool: True if data loaded successfully, False otherwise
        """
        try:
            logger.info("Loading historical price data...")
            
            # Load individual asset data
            assets_data = {}
            for asset, path in self.config['data_paths'].items():
                if asset == 'tsla_forecast':
                    continue
                
                if not os.path.exists(path):
                    logger.error(f"Data file not found: {path}")
                    return False
                
                assets_data[asset.upper()] = self._load_price_data(path)
            
            # Combine all assets
            self.prices = pd.concat(assets_data, axis=1)
            self.prices.columns = [col.upper() for col in self.prices.columns]
            
            # Handle missing values
            self.prices = self.prices.fillna(method='ffill').fillna(method='bfill')
            
            # Calculate returns
            self.returns = self.prices.pct_change().dropna()
            
            # Calculate expected returns and covariance
            self.expected_returns = self.returns.mean() * self.config['optimization']['trading_days']
            self.covariance_matrix = self.returns.cov() * self.config['optimization']['trading_days']
            
            logger.info(f"Data loaded successfully. Shape: {self.prices.shape}")
            logger.info(f"Date range: {self.prices.index.min()} to {self.prices.index.max()}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading historical data: {e}")
            return False
    
    def _load_price_data(self, path: str) -> pd.Series:
        """Load price data from CSV file."""
        df = pd.read_csv(path)
        
        # Handle different column names
        date_col = self.config['columns']['date_col']
        price_col = self.config['columns']['price_col']
        
        if date_col not in df.columns:
            raise ValueError(f"Date column '{date_col}' not found in {path}")
        
        # Find price column
        price_cols = [price_col, 'Adj Close', 'Close', 'adj close', 'close']
        found_price_col = None
        for col in price_cols:
            if col in df.columns:
                found_price_col = col
                break
        
        if found_price_col is None:
            raise ValueError(f"No price column found in {path}")
        
        # Prepare data
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).set_index(date_col)
        
        return df[found_price_col].astype(float)
    
    def incorporate_forecast(self, forecast_path: Optional[str] = None) -> bool:
        """
        Incorporate TSLA forecast into the optimization process.
        
        Args:
            forecast_path: Path to TSLA forecast file
            
        Returns:
            bool: True if forecast incorporated successfully, False otherwise
        """
        try:
            if forecast_path is None:
                forecast_path = self.config['data_paths']['tsla_forecast']
            
            if not os.path.exists(forecast_path):
                logger.warning(f"Forecast file not found: {forecast_path}")
                return False
            
            logger.info("Incorporating TSLA forecast into optimization...")
            
            # Load forecast data
            forecast_df = pd.read_csv(forecast_path)
            
            # Handle different forecast formats
            if 'Date' in forecast_df.columns:
                forecast_df['Date'] = pd.to_datetime(forecast_df['Date'])
                forecast_df.set_index('Date', inplace=True)
            
            # Extract forecast values
            forecast_cols = ['Forecast', 'forecast', 'Predicted', 'predicted']
            forecast_col = None
            for col in forecast_cols:
                if col in forecast_df.columns:
                    forecast_col = col
                    break
            
            if forecast_col is None:
                logger.warning("No forecast column found in forecast file")
                return False
            
            # Calculate expected return from forecast
            forecast_values = forecast_df[forecast_col].astype(float)
            forecast_returns = forecast_values.pct_change().dropna()
            
            # Update expected returns for TSLA
            if 'TSLA' in self.expected_returns.index:
                tsla_forecast_return = forecast_returns.mean() * self.config['optimization']['trading_days']
                self.expected_returns['TSLA'] = tsla_forecast_return
                logger.info(f"Updated TSLA expected return: {tsla_forecast_return:.4f}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error incorporating forecast: {e}")
            return False
    
    def optimize_portfolio(self, method: str = 'monte_carlo') -> bool:
        """
        Optimize portfolio weights using specified method.
        
        Args:
            method: Optimization method ('monte_carlo', 'efficient_frontier', 'sharpe_max')
            
        Returns:
            bool: True if optimization successful, False otherwise
        """
        try:
            logger.info(f"Starting portfolio optimization using {method} method...")
            
            if method == 'monte_carlo':
                return self._monte_carlo_optimization()
            elif method == 'efficient_frontier':
                return self._efficient_frontier_optimization()
            elif method == 'sharpe_max':
                return self._sharpe_maximization()
            else:
                logger.error(f"Unknown optimization method: {method}")
                return False
                
        except Exception as e:
            logger.error(f"Error in portfolio optimization: {e}")
            return False
    
    def _monte_carlo_optimization(self) -> bool:
        """Perform Monte Carlo portfolio optimization."""
        try:
            logger.info("Running Monte Carlo optimization...")
            
            n_portfolios = self.config['optimization']['n_portfolios']
            n_assets = len(self.expected_returns)
            
            # Initialize arrays for results
            portfolio_returns = np.zeros(n_portfolios)
            portfolio_volatilities = np.zeros(n_portfolios)
            portfolio_weights = np.zeros((n_portfolios, n_assets))
            portfolio_sharpe_ratios = np.zeros(n_portfolios)
            
            # Risk-free rate
            rf_rate = self.config['optimization']['risk_free_rate']
            
            # Generate random portfolios
            for i in range(n_portfolios):
                # Generate random weights
                weights = np.random.random(n_assets)
                weights = weights / np.sum(weights)
                
                # Calculate portfolio metrics
                portfolio_return = np.sum(weights * self.expected_returns)
                portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(self.covariance_matrix, weights)))
                
                # Calculate Sharpe ratio
                sharpe_ratio = (portfolio_return - rf_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
                
                # Store results
                portfolio_returns[i] = portfolio_return
                portfolio_volatilities[i] = portfolio_volatility
                portfolio_weights[i] = weights
                portfolio_sharpe_ratios[i] = sharpe_ratio
            
            # Find optimal portfolios
            max_sharpe_idx = np.argmax(portfolio_sharpe_ratios)
            min_vol_idx = np.argmin(portfolio_volatilities)
            
            # Store optimal weights
            self.optimal_weights = {
                'max_sharpe': {
                    'weights': portfolio_weights[max_sharpe_idx],
                    'return': portfolio_returns[max_sharpe_idx],
                    'volatility': portfolio_volatilities[max_sharpe_idx],
                    'sharpe_ratio': portfolio_sharpe_ratios[max_sharpe_idx]
                },
                'min_volatility': {
                    'weights': portfolio_weights[min_vol_idx],
                    'return': portfolio_returns[min_vol_idx],
                    'volatility': portfolio_volatilities[min_vol_idx],
                    'sharpe_ratio': portfolio_sharpe_ratios[min_vol_idx]
                }
            }
            
            # Store efficient frontier data
            self.efficient_frontier = pd.DataFrame({
                'Return': portfolio_returns,
                'Volatility': portfolio_volatilities,
                'Sharpe_Ratio': portfolio_sharpe_ratios
            })
            
            # Add weights to efficient frontier
            for i, asset in enumerate(self.expected_returns.index):
                self.efficient_frontier[f'{asset}_Weight'] = portfolio_weights[:, i]
            
            logger.info("Monte Carlo optimization completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error in Monte Carlo optimization: {e}")
            return False
    
    def _efficient_frontier_optimization(self) -> bool:
        """Perform efficient frontier optimization using scipy."""
        try:
            logger.info("Running efficient frontier optimization...")
            
            n_assets = len(self.expected_returns)
            rf_rate = self.config['optimization']['risk_free_rate']
            
            # Define objective function (negative Sharpe ratio for minimization)
            def objective(weights):
                portfolio_return = np.sum(weights * self.expected_returns)
                portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(self.covariance_matrix, weights)))
                return -(portfolio_return - rf_rate) / portfolio_volatility if portfolio_volatility > 0 else 0
            
            # Constraints
            constraints = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}  # Weights sum to 1
            ]
            
            # Bounds (0 <= weight <= 1)
            bounds = tuple((0, 1) for _ in range(n_assets))
            
            # Initial guess (equal weights)
            initial_weights = np.array([1/n_assets] * n_assets)
            
            # Optimize
            result = minimize(
                objective,
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints
            )
            
            if result.success:
                optimal_weights = result.x
                portfolio_return = np.sum(optimal_weights * self.expected_returns)
                portfolio_volatility = np.sqrt(np.dot(optimal_weights.T, np.dot(self.covariance_matrix, optimal_weights)))
                sharpe_ratio = (portfolio_return - rf_rate) / portfolio_volatility
                
                self.optimal_weights['efficient_frontier'] = {
                    'weights': optimal_weights,
                    'return': portfolio_return,
                    'volatility': portfolio_volatility,
                    'sharpe_ratio': sharpe_ratio
                }
                
                logger.info("Efficient frontier optimization completed successfully")
                return True
            else:
                logger.error(f"Optimization failed: {result.message}")
                return False
                
        except Exception as e:
            logger.error(f"Error in efficient frontier optimization: {e}")
            return False
    
    def _sharpe_maximization(self) -> bool:
        """Maximize Sharpe ratio directly."""
        try:
            logger.info("Running Sharpe ratio maximization...")
            
            # This is similar to efficient frontier but focuses on Sharpe ratio
            return self._efficient_frontier_optimization()
            
        except Exception as e:
            logger.error(f"Error in Sharpe ratio maximization: {e}")
            return False
    
    def calculate_portfolio_metrics(self) -> Dict[str, Any]:
        """
        Calculate comprehensive portfolio metrics for all optimal portfolios.
        
        Returns:
            Dictionary containing portfolio metrics
        """
        try:
            logger.info("Calculating portfolio metrics...")
            
            metrics = {}
            
            for portfolio_name, portfolio_data in self.optimal_weights.items():
                weights = portfolio_data['weights']
                
                # Basic metrics
                portfolio_return = portfolio_data['return']
                portfolio_volatility = portfolio_data['volatility']
                sharpe_ratio = portfolio_data['sharpe_ratio']
                
                # Additional metrics
                var_95 = self._calculate_var(weights, confidence_level=0.05)
                var_99 = self._calculate_var(weights, confidence_level=0.01)
                max_drawdown = self._calculate_max_drawdown(weights)
                diversification_ratio = self._calculate_diversification_ratio(weights)
                
                metrics[portfolio_name] = {
                    'weights': dict(zip(self.expected_returns.index, weights)),
                    'expected_return': portfolio_return,
                    'volatility': portfolio_volatility,
                    'sharpe_ratio': sharpe_ratio,
                    'var_95': var_95,
                    'var_99': var_99,
                    'max_drawdown': max_drawdown,
                    'diversification_ratio': diversification_ratio
                }
            
            self.portfolio_metrics = metrics
            logger.info("Portfolio metrics calculated successfully")
            return metrics
            
        except Exception as e:
            logger.error(f"Error calculating portfolio metrics: {e}")
            return {}
    
    def _calculate_var(self, weights: np.ndarray, confidence_level: float = 0.05) -> float:
        """Calculate Value at Risk for portfolio."""
        try:
            portfolio_return = np.sum(weights * self.expected_returns)
            portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(self.covariance_matrix, weights)))
            
            # Assuming normal distribution
            var = norm.ppf(confidence_level, portfolio_return, portfolio_volatility)
            return var
        except Exception:
            return np.nan
    
    def _calculate_max_drawdown(self, weights: np.ndarray) -> float:
        """Calculate maximum drawdown for portfolio."""
        try:
            # Calculate portfolio returns over time
            portfolio_returns = (self.returns * weights).sum(axis=1)
            cumulative_returns = (1 + portfolio_returns).cumprod()
            
            # Calculate drawdown
            running_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - running_max) / running_max
            
            return drawdown.min()
        except Exception:
            return np.nan
    
    def _calculate_diversification_ratio(self, weights: np.ndarray) -> float:
        """Calculate diversification ratio for portfolio."""
        try:
            # Weighted average of individual volatilities
            individual_volatilities = np.sqrt(np.diag(self.covariance_matrix))
            weighted_individual_vol = np.sum(weights * individual_volatilities)
            
            # Portfolio volatility
            portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(self.covariance_matrix, weights)))
            
            # Diversification ratio
            diversification_ratio = weighted_individual_vol / portfolio_volatility
            
            return diversification_ratio
        except Exception:
            return np.nan
    
    def create_visualizations(self) -> None:
        """Create comprehensive portfolio optimization visualizations."""
        try:
            logger.info("Creating portfolio optimization visualizations...")
            
            if self.efficient_frontier is None:
                logger.warning("No efficient frontier data available for visualization")
                return
            
            # Set up the plotting grid
            fig, axes = plt.subplots(2, 2, figsize=(20, 12))
            fig.suptitle('Portfolio Optimization Results', fontsize=16, fontweight='bold')
            
            # 1. Efficient Frontier
            self._plot_efficient_frontier(axes[0, 0])
            
            # 2. Portfolio Weights Comparison
            self._plot_portfolio_weights(axes[0, 1])
            
            # 3. Risk-Return Scatter
            self._plot_risk_return_scatter(axes[1, 0])
            
            # 4. Sharpe Ratio Distribution
            self._plot_sharpe_distribution(axes[1, 1])
            
            plt.tight_layout()
            
            # Save the comprehensive plot
            plot_path = Path(self.config['output']['output_dir']) / self.config['output']['frontier_png']
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Portfolio visualizations saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error creating visualizations: {e}")
    
    def _plot_efficient_frontier(self, ax: plt.Axes) -> None:
        """Plot efficient frontier with optimal portfolios."""
        if self.efficient_frontier is None:
            return
        
        # Scatter plot of all portfolios
        ax.scatter(
            self.efficient_frontier['Volatility'],
            self.efficient_frontier['Return'],
            c=self.efficient_frontier['Sharpe_Ratio'],
            cmap='viridis',
            alpha=0.6,
            s=20
        )
        
        # Highlight optimal portfolios
        for portfolio_name, portfolio_data in self.optimal_weights.items():
            ax.scatter(
                portfolio_data['volatility'],
                portfolio_data['return'],
                s=200,
                marker='*',
                edgecolors='red',
                linewidth=2,
                label=f'{portfolio_name.replace("_", " ").title()}'
            )
        
        ax.set_xlabel('Portfolio Volatility')
        ax.set_ylabel('Portfolio Return')
        ax.set_title('Efficient Frontier')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        scatter = ax.collections[0]
        plt.colorbar(scatter, ax=ax, label='Sharpe Ratio')
    
    def _plot_portfolio_weights(self, ax: plt.Axes) -> None:
        """Plot portfolio weights comparison."""
        if not self.optimal_weights:
            return
        
        # Prepare data for plotting
        portfolio_names = list(self.optimal_weights.keys())
        assets = list(self.optimal_weights[portfolio_names[0]]['weights'].keys())
        
        # Create weight matrix
        weight_matrix = []
        for portfolio_name in portfolio_names:
            weights = [self.optimal_weights[portfolio_name]['weights'][asset] for asset in assets]
            weight_matrix.append(weights)
        
        # Plot
        x = np.arange(len(assets))
        width = 0.8 / len(portfolio_names)
        
        for i, portfolio_name in enumerate(portfolio_names):
            ax.bar(x + i * width, weight_matrix[i], width, 
                  label=portfolio_name.replace('_', ' ').title(), alpha=0.8)
        
        ax.set_xlabel('Assets')
        ax.set_ylabel('Weight')
        ax.set_title('Portfolio Weights Comparison')
        ax.set_xticks(x + width * (len(portfolio_names) - 1) / 2)
        ax.set_xticklabels(assets, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_risk_return_scatter(self, ax: plt.Axes) -> None:
        """Plot risk-return scatter plot."""
        if self.efficient_frontier is None:
            return
        
        # Scatter plot
        ax.scatter(
            self.efficient_frontier['Volatility'],
            self.efficient_frontier['Return'],
            alpha=0.6,
            s=20
        )
        
        # Highlight optimal portfolios
        for portfolio_name, portfolio_data in self.optimal_weights.items():
            ax.scatter(
                portfolio_data['volatility'],
                portfolio_data['return'],
                s=200,
                marker='*',
                edgecolors='red',
                linewidth=2,
                label=f'{portfolio_name.replace("_", " ").title()}'
            )
        
        ax.set_xlabel('Portfolio Volatility')
        ax.set_ylabel('Portfolio Return')
        ax.set_title('Risk-Return Profile')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_sharpe_distribution(self, ax: plt.Axes) -> None:
        """Plot Sharpe ratio distribution."""
        if self.efficient_frontier is None:
            return
        
        # Histogram of Sharpe ratios
        ax.hist(self.efficient_frontier['Sharpe_Ratio'], bins=50, alpha=0.7, edgecolor='black')
        
        # Highlight optimal portfolios
        for portfolio_name, portfolio_data in self.optimal_weights.items():
            ax.axvline(
                portfolio_data['sharpe_ratio'],
                color='red',
                linestyle='--',
                linewidth=2,
                label=f'{portfolio_name.replace("_", " ").title()}'
            )
        
        ax.set_xlabel('Sharpe Ratio')
        ax.set_ylabel('Frequency')
        ax.set_title('Sharpe Ratio Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def save_results(self) -> bool:
        """
        Save all optimization results to files.
        
        Returns:
            bool: True if results saved successfully, False otherwise
        """
        try:
            logger.info("Saving portfolio optimization results...")
            
            # Save efficient frontier data
            if self.efficient_frontier is not None:
                frontier_path = Path(self.config['output']['output_dir']) / self.config['output']['frontier_csv']
                self.efficient_frontier.to_csv(frontier_path, index=False)
                logger.info(f"Efficient frontier data saved to {frontier_path}")
            
            # Save portfolio summary
            if self.portfolio_metrics:
                # JSON format
                json_path = Path(self.config['output']['output_dir']) / self.config['output']['summary_json']
                with open(json_path, 'w') as f:
                    json.dump(self.portfolio_metrics, f, indent=2, default=str)
                logger.info(f"Portfolio summary (JSON) saved to {json_path}")
                
                # Text format
                txt_path = Path(self.config['output']['output_dir']) / self.config['output']['summary_txt']
                self._save_text_summary(txt_path)
                logger.info(f"Portfolio summary (TXT) saved to {txt_path}")
            
            logger.info("All results saved successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")
            return False
    
    def _save_text_summary(self, filepath: Path) -> None:
        """Save portfolio summary in human-readable text format."""
        with open(filepath, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("PORTFOLIO OPTIMIZATION SUMMARY REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for portfolio_name, metrics in self.portfolio_metrics.items():
                f.write(f"{portfolio_name.upper().replace('_', ' ')} PORTFOLIO:\n")
                f.write("-" * 50 + "\n")
                
                # Weights
                f.write("Asset Weights:\n")
                for asset, weight in metrics['weights'].items():
                    f.write(f"  {asset}: {weight:.4f} ({weight*100:.2f}%)\n")
                
                # Metrics
                f.write(f"\nExpected Return: {metrics['expected_return']:.4f} ({metrics['expected_return']*100:.2f}%)\n")
                f.write(f"Volatility: {metrics['volatility']:.4f} ({metrics['volatility']*100:.2f}%)\n")
                f.write(f"Sharpe Ratio: {metrics['sharpe_ratio']:.4f}\n")
                f.write(f"95% VaR: {metrics['var_95']:.4f}\n")
                f.write(f"99% VaR: {metrics['var_99']:.4f}\n")
                f.write(f"Max Drawdown: {metrics['max_drawdown']:.4f}\n")
                f.write(f"Diversification Ratio: {metrics['diversification_ratio']:.4f}\n")
                f.write("\n" + "=" * 80 + "\n\n")
    
    def run_optimization_pipeline(self) -> bool:
        """
        Run the complete portfolio optimization pipeline.
        
        Returns:
            bool: True if pipeline completed successfully, False otherwise
        """
        try:
            logger.info("Starting portfolio optimization pipeline...")
            
            # Load data
            if not self.load_historical_data():
                return False
            
            # Incorporate forecast
            self.incorporate_forecast()
            
            # Optimize portfolio
            if not self.optimize_portfolio('monte_carlo'):
                return False
            
            # Calculate metrics
            self.calculate_portfolio_metrics()
            
            # Create visualizations
            self.create_visualizations()
            
            # Save results
            if not self.save_results():
                return False
            
            logger.info("Portfolio optimization pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Portfolio optimization pipeline failed: {e}")
            return False


def main():
    """Main function for standalone execution."""
    # Example usage
    optimizer = PortfolioOptimizer()
    
    try:
        # Run optimization pipeline
        success = optimizer.run_optimization_pipeline()
        
        if success:
            print("Portfolio optimization completed successfully!")
            
            # Display summary
            for portfolio_name, metrics in optimizer.portfolio_metrics.items():
                print(f"\n{portfolio_name.upper()}:")
                print(f"  Expected Return: {metrics['expected_return']:.4f}")
                print(f"  Volatility: {metrics['volatility']:.4f}")
                print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
        else:
            print("Portfolio optimization failed!")
            
    except Exception as e:
        logger.error(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()
