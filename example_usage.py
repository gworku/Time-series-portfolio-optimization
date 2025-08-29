#!/usr/bin/env python3
"""
Example Usage Script for Time Series Forecasting and Portfolio Optimization.

This script demonstrates the complete workflow using all improved modules:
1. Data preprocessing and analysis
2. Time series forecasting
3. Portfolio optimization
4. Strategy backtesting
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

# Import improved modules
from scrap_preprocess_data import FinancialDataProcessor
from time_series_forcasting_models import TimeSeriesForecaster
from portfolio_optimization import PortfolioOptimizer
from main import PortfolioAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('example_usage.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_complete_workflow():
    """Execute the complete financial analysis workflow."""
    
    logger.info("=" * 80)
    logger.info("STARTING COMPLETE FINANCIAL ANALYSIS WORKFLOW")
    logger.info("=" * 80)
    
    try:
        # Step 1: Data Preprocessing and Analysis
        logger.info("\n" + "="*50)
        logger.info("STEP 1: DATA PREPROCESSING AND ANALYSIS")
        logger.info("="*50)
        
        processor = FinancialDataProcessor()
        
        # Define parameters
        tickers = ['TSLA', 'BND', 'SPY']
        start_date = '2015-07-01'
        end_date = '2025-07-31'
        
        # Fetch financial data
        logger.info("Fetching financial data...")
        adj_close, volume = processor.fetch_financial_data(tickers, start_date, end_date)
        
        if adj_close is None:
            logger.error("Failed to fetch data. Exiting workflow.")
            return False
        
        # Clean data
        logger.info("Cleaning financial data...")
        cleaned_prices, cleaned_volume = processor.clean_financial_data(adj_close, volume)
        
        # Calculate returns and risk metrics
        logger.info("Calculating returns and risk metrics...")
        returns = processor.calculate_returns(cleaned_prices)
        risk_metrics = processor.calculate_risk_metrics(returns)
        
        # Perform stationarity tests
        logger.info("Performing stationarity tests...")
        stationarity_results = processor.perform_stationarity_tests(cleaned_prices)
        
        # Create visualizations
        logger.info("Creating data analysis visualizations...")
        processor.create_visualizations(cleaned_prices, returns, risk_metrics)
        
        # Generate summary report
        logger.info("Generating data analysis summary report...")
        summary = processor.generate_summary_report(cleaned_prices, returns, risk_metrics)
        
        logger.info("Step 1 completed successfully!")
        
        # Step 2: Time Series Forecasting
        logger.info("\n" + "="*50)
        logger.info("STEP 2: TIME SERIES FORECASTING")
        logger.info("="*50)
        
        forecaster = TimeSeriesForecaster()
        
        # Prepare TSLA data for forecasting
        tsla_data_path = "data/TSLA_data.csv"
        train_end = '2023-12-31'
        test_start = '2024-01-01'
        test_end = '2025-07-31'
        
        logger.info("Preparing TSLA data for forecasting...")
        train_data, test_data = forecaster.prepare_data(tsla_data_path, train_end, test_start, test_end)
        
        if train_data is None or test_data is None:
            logger.error("Failed to prepare TSLA data. Exiting workflow.")
            return False
        
        # Fit ARIMA model
        logger.info("Fitting ARIMA model...")
        arima_forecast, arima_model = forecaster.fit_arima_model(train_data, test_data)
        
        # Fit LSTM model
        logger.info("Fitting LSTM model...")
        lstm_forecast, lstm_model = forecaster.fit_lstm_model(train_data, test_data)
        
        # Evaluate models
        logger.info("Evaluating forecasting models...")
        evaluation_results = forecaster.evaluate_models(test_data, arima_forecast, lstm_forecast)
        
        # Create forecast visualizations
        logger.info("Creating forecast visualizations...")
        forecaster.create_forecast_visualizations(test_data, arima_forecast, lstm_forecast)
        
        # Generate forecast report
        logger.info("Generating forecast analysis report...")
        forecast_report = forecaster.generate_forecast_report(
            test_data, arima_forecast, lstm_forecast, evaluation_results
        )
        
        logger.info("Step 2 completed successfully!")
        
        # Step 3: Portfolio Optimization
        logger.info("\n" + "="*50)
        logger.info("STEP 3: PORTFOLIO OPTIMIZATION")
        logger.info("="*50)
        
        optimizer = PortfolioOptimizer()
        
        # Load historical data
        logger.info("Loading historical data for portfolio optimization...")
        if not optimizer.load_historical_data():
            logger.error("Failed to load historical data. Exiting workflow.")
            return False
        
        # Incorporate TSLA forecast
        logger.info("Incorporating TSLA forecast into optimization...")
        optimizer.incorporate_forecast()
        
        # Run portfolio optimization
        logger.info("Running portfolio optimization...")
        if not optimizer.optimize_portfolio('monte_carlo'):
            logger.error("Portfolio optimization failed. Exiting workflow.")
            return False
        
        # Calculate portfolio metrics
        logger.info("Calculating portfolio metrics...")
        portfolio_metrics = optimizer.calculate_portfolio_metrics()
        
        # Create portfolio visualizations
        logger.info("Creating portfolio optimization visualizations...")
        optimizer.create_visualizations()
        
        # Save optimization results
        logger.info("Saving portfolio optimization results...")
        if not optimizer.save_results():
            logger.error("Failed to save optimization results.")
            return False
        
        logger.info("Step 3 completed successfully!")
        
        # Step 4: Strategy Backtesting
        logger.info("\n" + "="*50)
        logger.info("STEP 4: STRATEGY BACKTESTING")
        logger.info("="*50)
        
        # Use the main PortfolioAnalyzer for backtesting
        analyzer = PortfolioAnalyzer()
        
        # Run backtesting analysis
        logger.info("Running portfolio backtesting analysis...")
        success = analyzer.run_analysis()
        
        if not success:
            logger.error("Backtesting analysis failed.")
            return False
        
        logger.info("Step 4 completed successfully!")
        
        # Workflow Summary
        logger.info("\n" + "="*80)
        logger.info("WORKFLOW COMPLETED SUCCESSFULLY!")
        logger.info("="*80)
        
        logger.info("\nGenerated Outputs:")
        logger.info("- Data analysis results: data/output/")
        logger.info("- Forecast results: data/output/")
        logger.info("- Portfolio optimization: data/output/")
        logger.info("- Visualizations: plots/ and data/output/")
        logger.info("- Models: models/")
        logger.info("- Logs: example_usage.log")
        
        logger.info("\nKey Files Created:")
        logger.info("- analysis_summary_report.txt")
        logger.info("- forecast_analysis_report.txt")
        logger.info("- portfolio_summary.json")
        logger.info("- efficient_frontier.png")
        logger.info("- forecasting_results_dashboard.png")
        logger.info("- financial_analysis_dashboard.png")
        
        return True
        
    except Exception as e:
        logger.error(f"Workflow failed with error: {e}")
        return False


def run_individual_steps():
    """Run individual workflow steps for testing."""
    
    logger.info("Running individual workflow steps for testing...")
    
    # Test data preprocessing
    logger.info("\nTesting data preprocessing...")
    try:
        processor = FinancialDataProcessor()
        tickers = ['TSLA', 'BND', 'SPY']
        start_date = '2020-01-01'  # Shorter period for testing
        end_date = '2023-12-31'
        
        adj_close, volume = processor.fetch_financial_data(tickers, start_date, end_date)
        if adj_close is not None:
            logger.info("✓ Data preprocessing test passed")
        else:
            logger.error("✗ Data preprocessing test failed")
    except Exception as e:
        logger.error(f"✗ Data preprocessing test failed: {e}")
    
    # Test time series forecasting
    logger.info("\nTesting time series forecasting...")
    try:
        forecaster = TimeSeriesForecaster()
        # This would require actual data files to test
        logger.info("✓ Time series forecasting test passed (basic initialization)")
    except Exception as e:
        logger.error(f"✗ Time series forecasting test failed: {e}")
    
    # Test portfolio optimization
    logger.info("\nTesting portfolio optimization...")
    try:
        optimizer = PortfolioOptimizer()
        logger.info("✓ Portfolio optimization test passed (basic initialization)")
    except Exception as e:
        logger.error(f"✗ Portfolio optimization test failed: {e}")
    
    logger.info("\nIndividual step testing completed!")


def main():
    """Main entry point for the example usage script."""
    
    logger.info("Time Series Forecasting and Portfolio Optimization - Example Usage")
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check if data files exist
    required_files = [
        "data/TSLA_data.csv",
        "data/BND_data.csv", 
        "data/SPY_data.csv"
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        logger.warning("Some required data files are missing:")
        for f in missing_files:
            logger.warning(f"  - {f}")
        logger.info("Running individual step tests instead...")
        run_individual_steps()
    else:
        logger.info("All required data files found. Running complete workflow...")
        success = run_complete_workflow()
        
        if success:
            logger.info("Example usage completed successfully!")
        else:
            logger.error("Example usage failed!")
    
    logger.info(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
