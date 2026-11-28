# Stock Market Analysis & Price Prediction Web Application

A Python-based stock market analysis and forecasting application built using Streamlit, Scikit-learn, TensorFlow, Pandas, and Yahoo Finance data.

The application provides historical stock analysis, technical indicators, machine-learning-based price and trend prediction, LSTM time-series forecasting, model evaluation, and interactive visualizations.

## Our Project is Live-
  🚀 **Live Demo:** [Launch Stock Price Prediction WebApp](https://stock-price-prediction-webapp-7498.streamlit.app/)

## Project Overview

The application allows users to analyze historical stock market data and experiment with different forecasting models through an interactive dashboard.

Users can select a stock ticker, historical date range, moving-average periods, trading style, and prediction model.

The system supports traditional machine-learning models and an LSTM neural network for time-series forecasting.

## Features

- Historical stock market data retrieval using Yahoo Finance
- Interactive stock price and candlestick charts
- Moving averages and RSI technical indicators
- Exploratory Data Analysis (EDA)
- Closing-price analysis and statistical summaries
- Rolling volatility and return distribution analysis
- Feature correlation heatmap
- Stock price prediction using Linear Regression
- Random Forest regression
- Optional XGBoost regression
- Stock trend classification using Logistic Regression and Random Forest
- LSTM-based time-series forecasting
- Recursive multi-step future price forecasting
- Model evaluation using RMSE and MAPE
- Naive baseline comparison
- Interactive prediction, accuracy, charts, data, and download sections
- CSV export of processed data and test predictions

## System Architecture

The application follows a modular machine-learning workflow.

```text
                 User
                  |
                  v
        Streamlit Dashboard
                  |
                  v
          User Input Layer
    (Ticker, Dates, Model, Trading Style)
                  |
                  v
       Yahoo Finance Data Source
                  |
                  v
       Data Preprocessing Layer
       (Cleaning, Features, Indicators)
                  |
                  v
          Feature Engineering
     (Moving Averages, RSI, Returns)
                  |
          +-------+-------+
          |               |
          v               v
 Traditional ML       LSTM Model
 Models               (Time-Series)
          |               |
          +-------+-------+
                  |
                  v
         Prediction Engine
    (Price and Trend Forecasting)
                  |
                  v
        Model Evaluation Layer
      (RMSE, MAPE, Baseline)
                  |
                  v
       Visualization Dashboard
    (Charts, Metrics, Forecasts)
                  |
                  v
          CSV Export
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Data Source | Yahoo Finance (`yfinance`) |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Visualization | Plotly, Matplotlib, Seaborn |
| Optional ML Library | XGBoost |

## Application Workflow

### 1. User Input

The user selects:

- Stock ticker symbol, such as AAPL or INFY
- Historical start and end dates
- Moving-average periods
- Trading style
- Prediction model
- Train-test split proportion
- Prediction date or intraday interval

### 2. Data Collection

Historical stock market data is downloaded from Yahoo Finance using the `yfinance` library.

The application retrieves available market information such as:

- Open
- High
- Low
- Close
- Volume

### 3. Data Preprocessing

The downloaded data is standardized and prepared for analysis.

The application:

- Handles downloaded column formatting
- Processes date and time indexes
- Calculates technical indicators
- Removes rows containing unavailable required features or targets
- Creates next-period closing-price targets

### 4. Feature Engineering

The application generates features such as:

- Moving averages
- Relative Strength Index (RSI)
- Percentage returns
- Open, High, Low, and Volume

These features are used by the traditional machine-learning models.

### 5. Model Training

The application trains selected models using chronological training data.

Traditional regression models:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor, when installed

Trend classification models:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier, when installed

The LSTM model learns from sequences of historical closing prices.

### 6. Prediction

The trained models generate price and trend predictions.

For future dates, the application can recursively forecast multiple steps by feeding predicted closing prices back into the forecasting sequence.

### 7. Model Evaluation

The application evaluates model performance using a chronological holdout test set.

Evaluation metrics include:

- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)

The application also compares model performance against a naive baseline, which predicts the next closing price using the current closing price.

### 8. Visualization and Export

Results are displayed through interactive Streamlit sections:

- Prediction
- Accuracy
- Charts
- Data
- Download

Users can inspect forecasts, historical data, evaluation metrics, and download CSV files.

## LSTM Time-Series Model

The application includes an LSTM neural network implemented using TensorFlow and Keras.

LSTM is designed to learn sequential patterns from time-series data.

The model uses a historical closing-price sequence to predict the next closing price.

The current implementation uses a sequence length of 60 observations.

For multi-step forecasting, the model recursively uses its previous predictions as inputs for subsequent forecast steps.

LSTM performance is evaluated using RMSE and MAPE and compared with the naive baseline.

## Model Evaluation

The application uses the following metrics:

### RMSE

Root Mean Squared Error measures the typical magnitude of prediction errors, with larger errors receiving greater weight.

Lower RMSE indicates better performance.

### MAPE

Mean Absolute Percentage Error measures the average absolute prediction error as a percentage of actual values.

Lower MAPE indicates better performance.

### Naive Baseline

The naive baseline predicts:

```text
Next Closing Price = Current Closing Price
```

This baseline is important because stock prices often exhibit strong persistence.

A machine-learning model should be compared against this simple approach to determine whether it provides meaningful predictive improvement.

## Project Requirements

- Python
- pip
- Internet connection for Yahoo Finance data retrieval
- VS Code or another Python-compatible editor

### Python Libraries

Install the required libraries using:

```bash
pip install streamlit pandas numpy yfinance scikit-learn tensorflow plotly matplotlib seaborn
```

Optional XGBoost support:

```bash
pip install xgboost
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Kshitij7498/stock-price-prediction-webapp.git
```

### 2. Navigate to the Project

```bash
cd stock-price-prediction-webapp
```

### 3. Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install streamlit pandas numpy yfinance scikit-learn tensorflow plotly matplotlib seaborn
```

For optional XGBoost:

```bash
pip install xgboost
```

## How to Run

Start the Streamlit application:

```bash
streamlit run Stock_price_prediction.py
```

The application will open in your browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

## Usage

1. Enter a stock ticker symbol.
2. Select the historical date range.
3. Choose moving-average periods.
4. Select the trading style.
5. Open Advanced Options.
6. Select a price prediction model.
7. Select a trend prediction model.
8. Configure the train-test split.
9. Click Run Prediction.
10. Explore the Prediction, Accuracy, Charts, Data, and Download sections.

## Project Structure

```text
stock-price-prediction-webapp/
│
├── Stock_price_prediction.py
├── README.md
├── requirements.txt
└── .gitignore
```

The primary application logic is implemented in `app.py`.

## Limitations

- Stock market predictions are estimates and are not guaranteed to be accurate.
- Historical data may contain missing values or inconsistencies.
- Recursive multi-step forecasts can accumulate prediction errors.
- The naive baseline may outperform complex machine-learning models.
- The current forecast date logic skips weekends but may not account for all exchange holidays.
- Intraday data availability depends on Yahoo Finance and the selected interval.
- The application is intended for educational, analytical, and project-demonstration purposes.

## Future Improvements

- Improve LSTM performance through systematic hyperparameter tuning
- Evaluate models using identical test dates and target values
- Add exchange holiday-aware forecasting
- Add more technical indicators
- Improve forecast visualization and confidence estimation
- Add model persistence to avoid retraining on every run
- Add automated model comparison and selection
- Deploy the application using a cloud hosting platform

## Disclaimer

This application is developed for educational and analytical purposes only.

It does not provide financial advice or guarantee future stock prices. Users should not make investment decisions solely based on model predictions.

## Author

**Kshitij Raghatate**

GitHub: https://github.com/Kshitij7498

Project Repository: https://github.com/Kshitij7498/stock-price-prediction-webapp