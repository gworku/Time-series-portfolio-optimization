    #!/usr/bin/env python3
"""
Main execution script for Time Series Forecasting and Portfolio Optimization.

This module orchestrates the complete workflow including data loading,
portfolio simulation, performance analysis, and result visualization.
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import yaml

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent))

from strategy_back_testing import (
    load_data, 
    simulate_portfolio, 
    calculate_metrics, 
    plot_cumulative_returns, 
    summarize_performance
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('portfolio_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PortfolioAnalyzer:
    """Main class for orchestrating portfolio analysis workflow."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the PortfolioAnalyzer with configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.config = self._load_config(config_path)
        self._validate_config()
        self._setup_directories()
        
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from file or use defaults."""
        default_config = {
            'data_paths': {
                'tsla': 'data/TSLA_data.csv',
                'bnd': 'data/BND_data.csv',
                'spy': 'data/SPY_data.csv',
                'portfolio_summary': 'data/output/portfolio_summary.txt'
            },
            'analysis_period': {
                'start_date': '2024-08-01',
                'end_date': '2025-07-31'
            },
            'output': {
                'data_dir': 'data/output',
                'plot_dir': 'plots/backtesting'
            },
            'risk_free_rate': 0.03,  # Annual rate
            'trading_days_per_year': 252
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
        
        # Validate dates
        try:
            from datetime import datetime
            datetime.strptime(self.config['analysis_period']['start_date'], '%Y-%m-%d')
            datetime.strptime(self.config['analysis_period']['end_date'], '%Y-%m-%d')
        except ValueError as e:
            raise ValueError(f"Invalid date format in config: {e}")
    
    def _setup_directories(self) -> None:
        """Create necessary output directories."""
        for dir_path in [self.config['output']['data_dir'], self.config['output']['plot_dir']]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            logger.info(f"Directory ensured: {dir_path}")
    
    def run_analysis(self) -> bool:
        """
        Execute the complete portfolio analysis workflow.
        
        Returns:
            bool: True if analysis completed successfully, False otherwise
        """
        try:
            logger.info("Starting portfolio analysis workflow...")
            
            # Load data and weights
            returns, strategy_weights, benchmark_weights = self._load_data()
            if returns is None:
                logger.error("Failed to load data")
                return False
            
            # Simulate portfolios
            strategy_results = self._simulate_portfolios(returns, strategy_weights, benchmark_weights)
            if strategy_results is None:
                logger.error("Failed to simulate portfolios")
                return False
            
            # Calculate performance metrics
            metrics = self._calculate_performance_metrics(strategy_results)
            
            # Generate visualizations
            self._generate_visualizations(strategy_results)
            
            # Save results
            self._save_results(metrics, strategy_results)
            
            logger.info("Portfolio analysis completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Portfolio analysis failed: {e}")
            return False
    
    def _load_data(self) -> Tuple[Optional[pd.DataFrame], Optional[Dict], Optional[Dict]]:
        """Load financial data and portfolio weights."""
        try:
            logger.info("Loading financial data and portfolio weights...")
            
            returns, strategy_weights, benchmark_weights = load_data(
                self.config['data_paths']['tsla'],
                self.config['data_paths']['bnd'],
                self.config['data_paths']['spy'],
                self.config['data_paths']['portfolio_summary'],
                self.config['analysis_period']['start_date'],
                self.config['analysis_period']['end_date']
            )
            
            if returns is not None:
                logger.info(f"Data loaded successfully. Shape: {returns.shape}")
            else:
                logger.error("Failed to load data")
            
            return returns, strategy_weights, benchmark_weights
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return None, None, None
    
    def _simulate_portfolios(self, returns: pd.DataFrame, strategy_weights: Dict, 
                           benchmark_weights: Dict) -> Optional[Dict[str, Any]]:
        """Simulate portfolio performance."""
        try:
            logger.info("Simulating portfolio performance...")
            
            # Calculate daily risk-free rate
            daily_rf_rate = self.config['risk_free_rate'] / self.config['trading_days_per_year']
            
            # Simulate strategy portfolio
            strategy_returns, strategy_cumulative = simulate_portfolio(returns, strategy_weights)
            
            # Simulate benchmark portfolio
            benchmark_returns, benchmark_cumulative = simulate_portfolio(returns, benchmark_weights)
            
            return {
                'strategy': {
                    'returns': strategy_returns,
                    'cumulative': strategy_cumulative
                },
                'benchmark': {
                    'returns': benchmark_returns,
                    'cumulative': benchmark_cumulative
                },
                'daily_rf_rate': daily_rf_rate
            }
            
        except Exception as e:
            logger.error(f"Error simulating portfolios: {e}")
            return None
    
    def _calculate_performance_metrics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate performance metrics for both portfolios."""
        try:
            logger.info("Calculating performance metrics...")
            
            daily_rf_rate = results['daily_rf_rate']
            
            strategy_metrics = calculate_metrics(results['strategy']['returns'], daily_rf_rate)
            benchmark_metrics = calculate_metrics(results['benchmark']['returns'], daily_rf_rate)
            
            return {
                'strategy': strategy_metrics,
                'benchmark': benchmark_metrics
            }
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            return {}
    
    def _generate_visualizations(self, results: Dict[str, Any]) -> None:
        """Generate and save visualizations."""
        try:
            logger.info("Generating visualizations...")
            
            plot_cumulative_returns(
                results['strategy']['cumulative'],
                results['benchmark']['cumulative'],
                self.config['output']['plot_dir']
            )
            
            logger.info("Visualizations generated successfully")
            
        except Exception as e:
            logger.error(f"Error generating visualizations: {e}")
    
    def _save_results(self, metrics: Dict[str, Any], results: Dict[str, Any]) -> None:
        """Save analysis results and summary."""
        try:
            logger.info("Saving analysis results...")
            
            summarize_performance(
                metrics['strategy'],
                metrics['benchmark'],
                self.config['output']['data_dir']
            )
            
            logger.info("Results saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")


def main():
    """Main entry point for the portfolio analysis application."""
    parser = argparse.ArgumentParser(
        description="Portfolio Analysis and Backtesting Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                           # Run with default configuration
  python main.py -c config.yaml            # Run with custom configuration
  python main.py --verbose                 # Enable verbose logging
        """
    )
    
    parser.add_argument(
        '-c', '--config',
        type=str,
        help='Path to configuration file (YAML format)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        # Initialize and run analysis
        analyzer = PortfolioAnalyzer(args.config)
        success = analyzer.run_analysis()
        
        if success:
            logger.info("Portfolio analysis completed successfully!")
            sys.exit(0)
        else:
            logger.error("Portfolio analysis failed!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("Analysis interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()