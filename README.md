# Time Series Forecasting for Portfolio Management Optimization

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)]()

A comprehensive financial analysis project that demonstrates time series forecasting, portfolio optimization, and strategic backtesting using Modern Portfolio Theory (MPT). This project analyzes a portfolio consisting of **TSLA**, **BND**, and **SPY** using historical data from 2015-2025.

## 🎯 Project Overview

This project implements a complete financial analysis pipeline including:
- **Data Preprocessing & EDA**: Comprehensive financial data analysis and visualization
- **Time Series Forecasting**: ARIMA and LSTM models for price prediction
- **Portfolio Optimization**: Modern Portfolio Theory implementation with Monte Carlo simulation
- **Strategic Backtesting**: Performance validation against benchmark portfolios

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/gworku/Time-series-portfolio-optimization.git
   cd Time-Series-portfolio-optimization
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch Jupyter**
   ```bash
   jupyter lab
   # or
   jupyter notebook
   ```

## 📁 Project Structure

```
project-root/
├── 📊 data/
│   ├── scrap_data/                 # Raw CSV files from yfinance
│   │   ├── TSLA_data.csv
│   │   ├── SPY_data.csv
│   │   ├── BND_data.csv
│   │   ├── volume_data.csv
│   │   └── adj_close_data.csv
│   └── output/                     # Processed data and results
│       ├── adj_close.csv
│       ├── daily_returns.csv
│       ├── risk_metrics.csv
│       ├── evaluation_metrics.csv
│       ├── arima_forecast.csv
│       ├── lstm_forecast.csv
│       └── [various plots and visualizations]
├── 📈 plots/                       # Visualization outputs
│   └── forecasting/                # Forecast-specific plots
├── 🐍 src/                         # Python source code
│   ├── scrap_preprocess_data.py    # Data fetching and preprocessing
│   ├── time_series_forecasting_models.py  # ARIMA, LSTM, evaluation
│   ├── portfolio_optimization.py   # MPT implementation
│   ├── strategy_back_testing.py    # Backtesting framework
│   └── main.py                     # Main execution script
├── 📓 notebooks/                   # Jupyter notebooks
│   ├── preprocess_expore_data.ipynb        # Data preprocessing & EDA
│   ├── forcasting_future_market_trends.ipynb  # Time series forecasting
│   ├── portfolio_optimization.ipynb        # Portfolio optimization
│   ├── strategy_back_testing.ipynb         # Strategic backtesting
│   └── time_series_forcasting_model.ipynb  # Model development
├── 📋 requirements.txt             # Python dependencies
├── 📄 README.md                    # This file
└── 📝 summary.json                 # Portfolio optimization results
```

## 🔧 Dependencies

### Core Libraries
- **Data Processing**: `pandas`, `numpy`
- **Financial Data**: `yfinance`
- **Visualization**: `matplotlib`, `seaborn`
- **Time Series**: `statsmodels`, `pmdarima`
- **Machine Learning**: `scikit-learn`, `tensorflow`
- **Jupyter**: `jupyter`, `ipykernel`

### Installation Command
```bash
pip install -r requirements.txt
```

## 📊 Workflow

### 1. Data Preprocessing & EDA
- **Objective**: Prepare and analyze financial time series data
- **Data Period**: 2015-07-01 to 2025-07-31
- **Assets**: TSLA, BND, SPY
- **Outputs**: Cleaned datasets, risk metrics, exploratory visualizations

### 2. Time Series Forecasting
- **Models**: ARIMA (auto-parameter selection) and LSTM
- **Training Period**: 2015-07-01 to 2023-12-31
- **Testing Period**: 2024-01-02 to 2025-07-30
- **Evaluation Metrics**: MAE, RMSE, MAPE

### 3. Portfolio Optimization
- **Method**: Modern Portfolio Theory with Monte Carlo simulation
- **Objective**: Maximize Sharpe ratio and minimize volatility
- **Output**: Efficient frontier, optimal weights, risk-return analysis

### 4. Strategic Backtesting
- **Period**: 2024-08-01 to 2025-07-31
- **Benchmark**: 60% SPY / 40% BND static portfolio
- **Strategy**: Monthly re-optimization based on updated forecasts

## 🎯 Key Features

- **Automated Data Pipeline**: Seamless data fetching, cleaning, and processing
- **Advanced Forecasting**: State-of-the-art ARIMA and LSTM implementations
- **Portfolio Optimization**: Modern Portfolio Theory with Monte Carlo simulation
- **Comprehensive Backtesting**: Performance validation against benchmarks
- **Professional Visualizations**: Publication-ready charts and graphs
- **Modular Architecture**: Reusable functions and clean code structure

## 📈 Results & Insights

### Forecasting Performance
- **ARIMA Model**: Superior performance for TSLA price prediction
- **LSTM Model**: Deep learning approach with configurable architecture
- **Recommendations**: Use ARIMA for short-term forecasts, tune LSTM hyperparameters

### Portfolio Analysis
- **Risk Assessment**: Comprehensive volatility and VaR analysis
- **Efficient Frontier**: Optimal risk-return combinations
- **Asset Allocation**: Data-driven weight optimization

### Backtesting Results
- **Strategy Performance**: Monthly re-optimization approach
- **Benchmark Comparison**: Performance vs. static allocation
- **Risk Management**: Dynamic portfolio adjustment

## 🚨 Important Notes

- Ensure `src/` directory is in Python path for importing helper functions
- LSTM models require MinMaxScaler for data normalization
- ARIMA uses `pmdarima.auto_arima` for automatic parameter selection
- All CSV files must have correct column names (e.g., 'Date', 'Adj Close')
- Data directories are created automatically if they don't exist

## 🔮 Future Enhancements

- [ ] Additional forecasting models (Prophet, XGBoost)
- [ ] Real-time data streaming capabilities
- [ ] Advanced risk management strategies
- [ ] Interactive dashboard with Streamlit
- [ ] API endpoints for model serving
- [ ] Docker containerization

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Support

If you encounter any issues or have questions:
- Open an issue on GitHub
- Check the documentation in the notebooks
- Review the code comments for implementation details

---

**Disclaimer**: This project is for educational and research purposes only. Financial decisions should not be based solely on automated analysis. Always consult with qualified financial advisors before making investment decisions.