# Setup and Installation Guide

This guide provides comprehensive instructions for setting up and running the improved Time Series Forecasting and Portfolio Optimization project.

## 🚀 Quick Start

### Prerequisites

- **Python**: 3.8 or higher
- **Git**: For cloning the repository
- **pip**: Python package installer
- **Jupyter**: For running notebooks (optional but recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/gworku/Time-series-portfolio-optimization.git
cd Time-series-portfolio-optimization
```

### 2. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
# Test basic imports
python -c "import pandas, numpy, yfinance, tensorflow; print('All packages imported successfully!')"
```

## 📁 Project Structure

```
Time-series-portfolio-optimization/
├── 📊 data/                          # Data directories
│   ├── scrap_data/                   # Raw scraped data
│   └── output/                       # Processed data and results
├── 🐍 src/                           # Source code modules
│   ├── main.py                       # Main execution script
│   ├── scrap_preprocess_data.py      # Data preprocessing and analysis
│   ├── time_series_forcasting_models.py  # Time series forecasting
│   ├── portfolio_optimization.py     # Portfolio optimization
│   └── strategy_back_testing.py      # Strategy backtesting
├── 📓 notebooks/                     # Jupyter notebooks
├── 📋 requirements.txt               # Python dependencies
├── ⚙️ config.yaml                    # Configuration file
├── 🚀 example_usage.py               # Example usage script
├── 📖 README.md                      # Project documentation
└── 🔧 SETUP.md                       # This setup guide
```

## 🎯 Usage Options

### Option 1: Run Complete Workflow

Execute the complete analysis pipeline:

```bash
python example_usage.py
```

This will run:
1. Data preprocessing and analysis
2. Time series forecasting (ARIMA + LSTM)
3. Portfolio optimization
4. Strategy backtesting

### Option 2: Run Individual Modules

#### Data Preprocessing and Analysis

```python
from src.scrap_preprocess_data import FinancialDataProcessor

processor = FinancialDataProcessor()
tickers = ['TSLA', 'BND', 'SPY']
adj_close, volume = processor.fetch_financial_data(tickers, '2015-07-01', '2025-07-31')
```

#### Time Series Forecasting

```python
from src.time_series_forcasting_models import TimeSeriesForecaster

forecaster = TimeSeriesForecaster()
train_data, test_data = forecaster.prepare_data('data/TSLA_data.csv')
arima_forecast, _ = forecaster.fit_arima_model(train_data, test_data)
```

#### Portfolio Optimization

```python
from src.portfolio_optimization import PortfolioOptimizer

optimizer = PortfolioOptimizer()
optimizer.load_historical_data()
optimizer.optimize_portfolio('monte_carlo')
```

### Option 3: Use Configuration File

Customize settings using the `config.yaml` file:

```yaml
# Modify these settings as needed
optimization:
  n_portfolios: 100000  # Increase for more accurate results
  risk_free_rate: 0.03  # Adjust risk-free rate

forecasting:
  lstm:
    epochs: 200  # Increase training epochs
    lstm_units: 100  # Increase model complexity
```

Then run with custom configuration:

```python
from src.portfolio_optimization import PortfolioOptimizer

optimizer = PortfolioOptimizer('config.yaml')
```

## 🔧 Configuration

### Key Configuration Options

#### Data Paths
- **tsla**: Path to TSLA historical data
- **bnd**: Path to BND historical data  
- **spy**: Path to SPY historical data
- **tsla_forecast**: Path to TSLA forecast data

#### Analysis Periods
- **historical**: Full data range for analysis
- **training**: Period for model training
- **testing**: Period for model testing
- **backtesting**: Period for strategy validation

#### Optimization Settings
- **n_portfolios**: Number of Monte Carlo simulations
- **risk_free_rate**: Annual risk-free rate
- **rebalance_frequency**: Portfolio rebalancing frequency

#### Forecasting Settings
- **ARIMA parameters**: p, d, q limits and seasonal settings
- **LSTM parameters**: Architecture, training parameters, validation settings

## 📊 Data Requirements

### Required Data Files

The system expects the following data files:

1. **TSLA_data.csv**: Tesla stock data with columns:
   - Date (datetime)
   - Close or Adj Close (float)
   - Volume (optional, float)

2. **BND_data.csv**: Bond ETF data (same format)

3. **SPY_data.csv**: S&P 500 ETF data (same format)

### Data Format

```csv
Date,Close,Volume
2015-07-01,15.23,1234567
2015-07-02,15.45,2345678
...
```

### Data Sources

- **yfinance**: Automatically fetches data from Yahoo Finance
- **Manual**: Place CSV files in `data/scrap_data/` directory
- **Custom**: Modify data loading functions for other sources

## 🚨 Troubleshooting

### Common Issues

#### 1. Import Errors

```bash
# Ensure you're in the correct directory
cd Time-series-portfolio-optimization

# Add src to Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

#### 2. Missing Dependencies

```bash
# Reinstall requirements
pip install -r requirements.txt --force-reinstall

# Install specific package
pip install package_name
```

#### 3. Data File Issues

```bash
# Check file permissions
ls -la data/

# Verify file format
head -5 data/TSLA_data.csv
```

#### 4. Memory Issues

```python
# Reduce Monte Carlo simulations
config['optimization']['n_portfolios'] = 10000

# Use smaller data periods
start_date = '2020-01-01'  # Instead of 2015
```

#### 5. GPU/CPU Issues

```python
# Force CPU usage for TensorFlow
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Or limit GPU memory
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

### Performance Optimization

#### For Large Datasets

```python
# Use chunked processing
processor = FinancialDataProcessor()
processor.process_in_chunks(chunk_size=1000)

# Reduce visualization complexity
config['visualization']['dpi'] = 150
```

#### For Faster Optimization

```python
# Reduce Monte Carlo simulations
config['optimization']['n_portfolios'] = 10000

# Use parallel processing
from joblib import Parallel, delayed
```

## 📈 Expected Outputs

### Generated Files

After running the complete workflow, you'll find:

1. **Data Analysis Results**
   - `data/output/analysis_summary_report.txt`
   - `data/output/risk_metrics.csv`
   - `data/output/returns_analysis.csv`

2. **Forecasting Results**
   - `data/output/forecast_analysis_report.txt`
   - `data/output/arima_forecast.csv`
   - `data/output/lstm_forecast.csv`

3. **Portfolio Optimization**
   - `data/output/portfolio_summary.json`
   - `data/output/efficient_frontier_samples.csv`
   - `data/output/efficient_frontier.png`

4. **Visualizations**
   - `plots/forecasting_results_dashboard.png`
   - `plots/financial_analysis_dashboard.png`
   - `data/output/backtesting_results.png`

5. **Models**
   - `models/arima_model.pkl`
   - `models/lstm_model.h5`

6. **Logs**
   - `example_usage.log`
   - `portfolio_analysis.log`

## 🔍 Monitoring and Debugging

### Log Files

Check log files for detailed execution information:

```bash
# View main execution log
tail -f example_usage.log

# View portfolio analysis log
tail -f portfolio_analysis.log
```

### Debug Mode

Enable verbose logging:

```bash
python main.py --verbose
```

### Progress Monitoring

The system provides progress updates for long-running operations:

- Monte Carlo optimization progress
- LSTM training progress
- Data processing status

## 🚀 Advanced Usage

### Custom Models

Extend the forecasting capabilities:

```python
class CustomForecaster(TimeSeriesForecaster):
    def fit_custom_model(self, train_data, test_data):
        # Implement custom forecasting logic
        pass
```

### Custom Metrics

Add new portfolio evaluation metrics:

```python
def custom_metric(returns, weights):
    # Implement custom metric
    return metric_value
```

### Batch Processing

Process multiple assets simultaneously:

```python
assets = ['TSLA', 'BND', 'SPY', 'AAPL', 'MSFT']
results = {}
for asset in assets:
    results[asset] = process_asset(asset)
```

## 📚 Additional Resources

### Documentation
- [Pandas Documentation](https://pandas.pydata.org/)
- [NumPy Documentation](https://numpy.org/)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [yfinance Documentation](https://pypi.org/project/yfinance/)

### Tutorials
- [Time Series Analysis with Python](https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html)
- [Portfolio Optimization](https://scipy-lectures.org/advanced/mathematical_optimization/)
- [LSTM for Time Series](https://www.tensorflow.org/tutorials/structured_data/time_series)

### Support

For issues and questions:
1. Check the troubleshooting section above
2. Review log files for error details
3. Open an issue on GitHub
4. Check the README.md for additional information

## ✅ Verification Checklist

Before running the complete workflow, ensure:

- [ ] Python 3.8+ installed
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] Data files available in `data/scrap_data/`
- [ ] Sufficient disk space for outputs
- [ ] Virtual environment activated (if using)
- [ ] Configuration file customized (if needed)

## 🎉 Success Indicators

The setup is successful when:

1. **Import test passes**: `python -c "import pandas, numpy, yfinance"`
2. **Data loading works**: Can fetch financial data
3. **Basic workflow runs**: `python example_usage.py` executes without errors
4. **Outputs generated**: Files appear in `data/output/` and `plots/` directories
5. **Logs created**: Log files show successful execution

---

**Happy optimizing! 🚀📈**
