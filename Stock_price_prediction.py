
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import textwrap
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, mean_absolute_percentage_error
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

# Optional XGBoost
try:
    from xgboost import XGBRegressor, XGBClassifier
    has_xgb = True
except Exception:
    has_xgb = False

# ---------------- Page config ----------------
st.set_page_config(page_title="Stock Prediction Dashboard", layout="wide")
st.title("📈 Stock Price & Trend Prediction")


# ---------------- Stock Market Summary Cards ----------------

st.markdown("""
<style>
.stock-card {
    background: linear-gradient(145deg, #111827, #1e293b);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 18px;
    min-height: 310px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
    transition: all 0.25s ease;
    color: #f8fafc;
}

.stock-card:hover {
    transform: translateY(-5px);
    border-color: #60a5fa;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.30);
}

.stock-card-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 20px;
}

.stock-card-logo {
    width: 46px;
    height: 46px;
    object-fit: contain;
    border-radius: 12px;
    padding: 5px;
    background: #ffffff;
}

.stock-card-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 3px;
}

.stock-card-symbol {
    color: #94a3b8;
    font-size: 0.85rem;
}

.stock-card-price-label {
    color: #94a3b8;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 5px;
}

.stock-card-price {
    font-size: 1.85rem;
    font-weight: 750;
    color: #ffffff;
    margin-bottom: 8px;
}

.stock-card-change {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 18px;
}

.stock-card-change.positive {
    color: #4ade80;
    background: rgba(34, 197, 94, 0.12);
}

.stock-card-change.negative {
    color: #f87171;
    background: rgba(239, 68, 68, 0.12);
}

.stock-card-change.neutral {
    color: #cbd5e1;
    background: rgba(148, 163, 184, 0.12);
}

.stock-card-stats {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
}

.stock-card-stat {
    background: rgba(255, 255, 255, 0.045);
    border: 1px solid rgba(148, 163, 184, 0.10);
    border-radius: 10px;
    padding: 11px;
}

.stock-card-stat-label {
    color: #94a3b8;
    font-size: 0.72rem;
    margin-bottom: 5px;
}

.stock-card-stat-value {
    color: #e2e8f0;
    font-size: 0.95rem;
    font-weight: 650;
}

.stock-card-volume {
    margin-top: 10px;
    background: rgba(96, 165, 250, 0.08);
    border: 1px solid rgba(96, 165, 250, 0.14);
    border-radius: 10px;
    padding: 11px;
}

.stock-card-volume .stock-card-stat-value {
    color: #93c5fd;
}
</style>
""", unsafe_allow_html=True)


# Company names, ticker symbols, and logos
stock_symbols = {
    "Google": {
        "symbol": "GOOGL",
        "logo": "https://www.google.com/s2/favicons?domain=google.com&sz=128"
    },
    "NVIDIA": {
        "symbol": "NVDA",
        "logo": "https://www.google.com/s2/favicons?domain=nvidia.com&sz=128"
    },
    "Tesla": {
        "symbol": "TSLA",
        "logo": "https://www.google.com/s2/favicons?domain=tesla.com&sz=128"
    },
    "Amazon": {
        "symbol": "AMZN",
        "logo": "https://www.google.com/s2/favicons?domain=amazon.com&sz=128"
    },
    "Apple": {
        "symbol": "AAPL",
        "logo": "https://www.google.com/s2/favicons?domain=apple.com&sz=128"
    },
    "TCS": {
        "symbol": "TCS.NS",
        "logo": "https://www.google.com/s2/favicons?domain=tcs.com&sz=128"
    }
}


# Fetch stock data and cache it for 5 minutes
@st.cache_data(ttl=300, show_spinner=False)
def get_stock_summary(symbol):
    try:
        data = yf.Ticker(symbol).history(
            period="1y",
            interval="1d",
            auto_adjust=False
        )

        data = data.dropna(subset=["Close"])

        if len(data) < 2:
            return None

        latest = data.iloc[-1]
        previous = data.iloc[-2]

        current_price = float(latest["Close"])
        previous_close = float(previous["Close"])

        daily_change = current_price - previous_close

        daily_change_pct = (
            daily_change / previous_close * 100
            if previous_close != 0
            else 0
        )

        year_data = data.tail(252)

        return {
            "price": current_price,
            "change": daily_change,
            "change_pct": daily_change_pct,
            "high": float(year_data["High"].max()),
            "low": float(year_data["Low"].min()),
            "volume": int(latest["Volume"])
        }

    except Exception:
        return None


# Format stock prices
def format_stock_price(value, symbol):
    if symbol == "TCS.NS":
        return f"₹{value:,.2f}"

    return f"${value:,.2f}"


# Format trading volume
def format_stock_volume(value):
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"

    elif value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"

    elif value >= 1_000:
        return f"{value / 1_000:.2f}K"

    return f"{value:,}"


# Display the stock market overview
st.subheader("📊 Stock Market Overview")

st.caption(
    "Latest available daily market data · Refreshes every 5 minutes"
)

stock_list = list(stock_symbols.items())


# Display 3 cards in each row
for row_start in range(0, len(stock_list), 3):

    card_columns = st.columns(3)

    for column, (company, company_info) in zip(
        card_columns,
        stock_list[row_start:row_start + 3]
    ):

        symbol = company_info["symbol"]
        logo_url = company_info["logo"]

        with column:

            summary = get_stock_summary(symbol)

            if summary is None:
                st.warning(
                    f"{company}: Market data currently unavailable."
                )
                continue

            currency_symbol = "₹" if symbol == "TCS.NS" else "$"

            price_text = format_stock_price(
                summary["price"],
                symbol
            )

            change = summary["change"]
            change_pct = summary["change_pct"]

            if change > 0:
                change_class = "positive"
                change_sign = "+"

            elif change < 0:
                change_class = "negative"
                change_sign = "-"

            else:
                change_class = "neutral"
                change_sign = ""

            change_text = (
                f"{change_sign}{currency_symbol}"
                f"{abs(change):,.2f} "
                f"({change_sign}{abs(change_pct):.2f}%)"
            )

            high_text = format_stock_price(
                summary["high"],
                symbol
            )

            low_text = format_stock_price(
                summary["low"],
                symbol
            )

            volume_text = format_stock_volume(
                summary["volume"]
            )


            # Complete HTML for one stock card
            card_html = f"""
<div class="stock-card">

    <div class="stock-card-header">

        <img
            src="{logo_url}"
            class="stock-card-logo"
            alt="{company} logo"
        />

        <div>
            <div class="stock-card-title">
                {company}
            </div>

            <div class="stock-card-symbol">
                {symbol}
            </div>
        </div>

    </div>

    <div class="stock-card-price-label">
        Current Price
    </div>

    <div class="stock-card-price">
        {price_text}
    </div>

    <div class="stock-card-change {change_class}">
        {change_text}
    </div>

    <div class="stock-card-stats">

        <div class="stock-card-stat">
            <div class="stock-card-stat-label">
                52-Week High
            </div>

            <div class="stock-card-stat-value">
                {high_text}
            </div>
        </div>

        <div class="stock-card-stat">
            <div class="stock-card-stat-label">
                52-Week Low
            </div>

            <div class="stock-card-stat-value">
                {low_text}
            </div>
        </div>

    </div>

    <div class="stock-card-volume">

        <div class="stock-card-stat-label">
            Trading Volume
        </div>

        <div class="stock-card-stat-value">
            {volume_text}
        </div>

    </div>

</div>
"""

            # Render the card as HTML, not as Python code
            
            st.html(card_html)
                
            
            


st.divider()

# ---------------- End Stock Summary Cards ----------------



# ---------------- Sidebar (Beginner UX) -------------
st.sidebar.header("Inputs")

@st.cache_data(ttl=900, show_spinner=False)
def search_companies(company_query: str):
    """Search Yahoo Finance for companies matching a company name."""
    query = company_query.strip()
    if not query:
        return []

    try:
        search_result = yf.Search(query, max_results=10, news_count=0)
        quotes = getattr(search_result, "quotes", []) or []
        matches = []

        for quote in quotes:
            symbol = quote.get("symbol")
            name = quote.get("longname") or quote.get("shortname") or symbol
            exchange = quote.get("exchange") or quote.get("exchDisp") or "Exchange"
            quote_type = quote.get("quoteType", "")

            if symbol and quote_type in ("", "EQUITY", "ETF"):
                matches.append({
                    "symbol": symbol,
                    "name": name,
                    "exchange": exchange,
                })

        return matches
    except Exception:
        return []


company_query = st.sidebar.text_input(
    "Search company by name",
    placeholder="e.g. Toyota, Microsoft, Reliance",
    key="company_search_query"
)

search_clicked = st.sidebar.button("Search Companies", key="company_search_button")

if search_clicked:
    if company_query.strip():
        with st.sidebar.spinner("Searching companies..."):
            st.session_state["company_search_results"] = search_companies(company_query)
        st.session_state.pop("selected_company_option", None)
    else:
        st.sidebar.warning("Enter a company name to search.")

company_results = st.session_state.get("company_search_results", [])

if company_results:
    company_labels = [
        f'{item["name"]} — {item["symbol"]} ({item["exchange"]})'
        for item in company_results
    ]

    selected_company_label = st.sidebar.selectbox(
        "Select company and exchange",
        company_labels,
        key="selected_company_option"
    )

    selected_index = company_labels.index(selected_company_label)
    selected_company = company_results[selected_index]
    ticker = selected_company["symbol"]

    st.sidebar.caption(f"Selected ticker: {ticker}")
else:
    ticker = st.sidebar.text_input(
        "Or enter ticker manually",
        value="AAPL",
        help="Use this if company search doesn't find the listing.",
        key="ticker_in"
    )

start_date = st.sidebar.date_input("Start date", pd.to_datetime("2020-01-01"), key="start_in")
end_date = st.sidebar.date_input("End date", pd.Timestamp.today().date(), key="end_in")

ma_choices = st.sidebar.multiselect("Moving averages (periods)", [5, 10, 20, 50, 100], default=[5, 20, 50], key="ma")

trade_type = st.sidebar.radio("Trading style", ["Scalping / Intraday Trading", "Swing / Positional Trading"], index=0)

# Trade Type Specific Inputs
if trade_type == "Scalping / Intraday Trading":
    intraday_date = st.sidebar.date_input("Intraday date", pd.Timestamp.today().date(), key="intraday_date")
    intraday_time = st.sidebar.time_input("Intraday time (HH:MM)", datetime.now().time(), key="intraday_time")
    intraday_interval = st.sidebar.selectbox("Intraday interval", ["1m", "2m", "5m", "15m", "30m", "60m"], index=2)
else:
    default_predict_date = pd.Timestamp.today().date() + timedelta(days=1)
    predict_date = st.sidebar.date_input("Predict for date", default_predict_date, key="predict_date")
    max_days = 30


# ---------------- Sidebar (Advanced UX) -------------
with st.sidebar.expander("⚙️ Advanced Options"):
    st.markdown("##### Model Selection & Split")
    
    regressor_options = ["Ensemble (All Models)"] + ["LinearRegression", "RandomForest", "LSTM"]
    if has_xgb:
        regressor_options.append("XGBoost")
    regressor_choice = st.selectbox("Price Prediction Model", regressor_options, index=0, key="adv_regressor")

    classifier_options = ["Ensemble (All Models)"] + ["LogisticRegression", "RandomForest"]
    if has_xgb:
        classifier_options.append("XGBoost")
    classifier_choice = st.selectbox("Trend Prediction Model", classifier_options, index=0, key="adv_classifier")

    split_ratio = st.slider("Train set proportion", 0.6, 0.95, 0.8, 0.05, key="adv_split_ratio")
    
# Global variables for model logic
REGRESSOR_SELECTION = regressor_choice
CLASSIFIER_SELECTION = classifier_choice
SPLIT_RATIO = split_ratio

run_button = st.sidebar.button("Run Prediction")


# ---------------- utilities ----------------
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Relative Strength Index (RSI)."""
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    roll_up = up.rolling(period).mean()
    roll_down = down.rolling(period).mean()
    rs = roll_up / roll_down
    rsi_val = 100 - (100 / (1 + rs.replace([np.inf, -np.inf], np.nan).fillna(0.0001)))
    return rsi_val

def make_features(df: pd.DataFrame, ma_windows: list) -> pd.DataFrame:
    """Compute MA, RSI, and Return based on 'Close' price."""
    df = df.copy()
    df["Return"] = df["Close"].pct_change().fillna(0)
    for w in ma_windows:
        df[f"MA{w}"] = df["Close"].rolling(window=w).mean()
    df["RSI"] = rsi(df["Close"], 14)
    return df

def choose_features(df: pd.DataFrame) -> list:
    """Select the feature columns to be used for model training."""
    base = ["Open", "High", "Low", "Volume"]
    feats = [c for c in base if c in df.columns]
    feats += [c for c in df.columns if c.startswith("MA")]
    if "RSI" in df.columns and "RSI" not in feats:
        feats.append("RSI")
    if not feats:
        feats = ["Close"]
    return list(dict.fromkeys(feats))

# Model Training Functions (Logic preserved)
def train_regressors(X_train, y_train, selection):
    models = []
    
    models_to_train = [selection] if selection != "Ensemble (All Models)" else ["LinearRegression", "RandomForest"] + (["XGBoost"] if has_xgb else [])

    for model_name in models_to_train:
        if model_name == "LinearRegression":
            lr = LinearRegression()
            lr.fit(X_train, y_train)
            models.append(lr)
        elif model_name == "RandomForest":
            rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            models.append(rf)
        elif model_name == "XGBoost" and has_xgb:
            xgb = XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
            xgb.fit(X_train, y_train)
            models.append(xgb)
            
    return models

def train_classifiers(X_train, y_train, X_train_scaled, selection):
    models = []
    
    models_to_train = []
    if selection == "Ensemble (All Models)":
        models_to_train = [("LogisticRegression", True), ("RandomForest", False)] + ([("XGBoost", False)] if has_xgb else [])
    else:
        requires_scaling = (selection == "LogisticRegression")
        models_to_train = [(selection, requires_scaling)]

    for model_name, requires_scaling in models_to_train:
        if model_name == "LogisticRegression":
            log = LogisticRegression(max_iter=2000)
            log.fit(X_train_scaled, y_train)
            models.append(("logistic", log))
        elif model_name == "RandomForest":
            rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            models.append(("rf", rf))
        elif model_name == "XGBoost" and has_xgb:
            xgbc = XGBClassifier(n_estimators=200, random_state=42, use_label_encoder=False, verbosity=0)
            xgbc.fit(X_train, y_train)
            models.append(("xgb", xgbc))
            
    return models

def ensemble_predict_reg(models, X):
    """Averages predictions across ensemble models."""
    preds = [m.predict(X) for m in models]
    return np.mean(preds, axis=0)

def ensemble_predict_clf(models, X_raw=None, X_scaled=None):
    """Averages and rounds predictions across ensemble classifiers."""
    preds = []
    for name, m in models:
        try:
            if name == "logistic":
                preds.append(m.predict(X_scaled))
            else:
                preds.append(m.predict(X_raw))
        except Exception:
            preds.append(np.zeros(X_raw.shape[0]))
            
    return np.round(np.mean(preds, axis=0)).astype(int)

def iterative_forecast_daily(df_full, ma_windows, days_ahead, reg_models, clf_models, scaler, features):
    """Performs recursive multi-day forecasting."""
    df = df_full.copy()
    preds = []
    
    for i in range(days_ahead):
        # 1. Re-calculate features on the extended dataframe
        last_features_df = make_features(df, ma_windows)
        
        # 2. Extract and check the feature row (must be clean)
        last_features_row = last_features_df[features].iloc[-1:]
        
        # Check if any new feature calculation failed (due to insufficient window size)
        if last_features_row.isnull().any().any():
            st.warning("Cannot forecast further: insufficient clean data for technical indicators. Stopping forecast.")
            break

        last_features = last_features_row.values
        last_features_scaled = scaler.transform(last_features)
        
        # 3. Predict next Close and Trend
        price_pred = ensemble_predict_reg(reg_models, last_features)[0]
        trend_pred = ensemble_predict_clf(clf_models, X_raw=last_features, X_scaled=last_features_scaled)[0]
        
        # 4. Append a new row with predicted Close to feed back into the loop
        next_date = df.index[-1] + pd.Timedelta(days=1)
        new_row = {
            "Open": df['Close'].iloc[-1], # Use last close as proxy for open
            "High": max(df['Close'].iloc[-1], price_pred),
            "Low": min(df['Close'].iloc[-1], price_pred),
            "Close": price_pred,
            "Volume": df['Volume'].iloc[-1] if 'Volume' in df.columns else np.nan
        }
        # Use concat for modern pandas compatibility
        df = pd.concat([df, pd.DataFrame(new_row, index=[next_date])])
        preds.append((next_date, price_pred, int(trend_pred)))
        
    return preds, df

def forecast_with_lstm(model, history_close, scaler, steps, sequence_length=60):
    """Recursively forecast closing prices with scaled input and target values."""
    history = np.asarray(history_close, dtype=float).reshape(-1)
    if len(history) < sequence_length:
        raise ValueError(f"LSTM needs at least {sequence_length} closing prices.")
    if steps < 1:
        return []

    scaled_history = scaler.transform(history.reshape(-1, 1)).flatten().tolist()
    forecasts = []
    for _ in range(steps):
        sequence = np.asarray(
            scaled_history[-sequence_length:], dtype=np.float32
        ).reshape(1, sequence_length, 1)

        predicted_scaled = float(model.predict(sequence, verbose=0).flatten()[0])
        if not np.isfinite(predicted_scaled):
            raise ValueError("LSTM returned a non-finite prediction.")

        predicted_close = float(
            scaler.inverse_transform([[predicted_scaled]])[0, 0]
        )
        forecasts.append(predicted_close)
        scaled_history.append(predicted_scaled)

    return forecasts

# ------------- Main run -------------
if run_button:
    if not ma_choices:
        st.error("Please select at least one Moving Average period.")
        st.stop()
        
    with st.spinner("Fetching data and computing predictions..."):
        
        # --- Data Fetching and Preprocessing ---
        
        if trade_type == "Scalping / Intraday Trading":
            interval = intraday_interval
            target_dt = pd.Timestamp.combine(intraday_date, intraday_time)
            target_col = "Next_Close"
            
            try:
                raw = yf.download(ticker, period="7d", interval=interval, progress=False)
            except Exception as e:
                st.error(f"Error downloading intraday data: {e}")
                st.stop()
            
            if raw.empty:
                st.error("No intraday data found for ticker/interval.")
                st.stop()
            
            # Column standardization and Timezone cleanup
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            raw.columns = [c.capitalize() for c in raw.columns]
            if 'Close' not in raw.columns:
                 st.error("Downloaded intraday data does not contain a 'Close' column after standardization. Aborting.")
                 st.stop()
            if raw.index.tz is not None:
                raw.index = raw.index.tz_localize(None)

            df = raw.copy()
            df = make_features(df, ma_choices)
            df[target_col] = df["Close"].shift(-1) 
            
            features = choose_features(df)
            
            # Drop NaN rows based on features, current price, and target price
            required_cols = features + [target_col, "Close"] 
            df = df.dropna(subset=required_cols).copy() 
            
            if len(df) < 10:
                st.error("Not enough intraday rows after preprocessing and cleaning.")
                st.stop()
                
            X = df[features]
            y_price = df[target_col]
            y_trend = (df[target_col].values > df["Close"].values).astype(int)
            
            # Determine feature row for the immediate prediction target
            feat_row_candidates = X.loc[X.index <= target_dt]
            last_feat_row = feat_row_candidates.iloc[[-1]] if not feat_row_candidates.empty else X.iloc[[-1]]
            
        else: # Swing / Positional Trading
            target_col = "Tomorrow_Close"
            
            try:
                raw = yf.download(ticker, start=start_date, end=end_date, progress=False)
            except Exception as e:
                st.error(f"Error downloading daily data: {e}")
                st.stop()
                
            if raw.empty:
                st.error("No daily data found.")
                st.stop()
                
            # Column standardization and Timezone cleanup
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            raw.columns = [c.capitalize() for c in raw.columns]
            if 'Close' not in raw.columns:
                 st.error("Downloaded daily data does not contain a 'Close' column after standardization. Aborting.")
                 st.stop()
            if raw.index.tz is not None:
                raw.index = raw.index.tz_localize(None)

            df = raw.copy()
            df = make_features(df, ma_choices)
            df[target_col] = df["Close"].shift(-1)
            
            features = choose_features(df)
            
            # Drop NaN rows based on features and target
            required_cols = features + [target_col]
            df = df.dropna(subset=required_cols).copy()
            
            if len(df) < 10:
                st.error("Not enough daily rows after preprocessing and cleaning.")
                st.stop()
                
            X = df[features]
            y_price = df[target_col]
            y_trend = (df[target_col] > df["Close"]).astype(int)
            
        # --- Model Training and Splitting ---
        
        split_idx = int(len(X) * SPLIT_RATIO)

        # Chronological split: keep future observations out of training.
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]

        # Fit the scaler only on training data to prevent data leakage.
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_scaled = scaler.transform(X)
        X_train_scaled, X_test_scaled = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train_price, y_test_price = y_price.iloc[:split_idx], y_price.iloc[split_idx:]
        
        # Align y_trend with the train/test split indices
        y_trend = pd.Series(y_trend, index=X.index)
        y_train_trend, y_test_trend = y_trend.iloc[:split_idx], y_trend.iloc[split_idx:]

        # Train models 
        traditional_regressor_selection = (
            "Ensemble (All Models)" if REGRESSOR_SELECTION == "LSTM"
            else REGRESSOR_SELECTION
        )
        reg_models = train_regressors(
            X_train, y_train_price, traditional_regressor_selection
        )
        
        can_train_clf = len(np.unique(y_train_trend)) >= 2
        clf_models = train_classifiers(X_train, y_train_trend, X_train_scaled, CLASSIFIER_SELECTION) if can_train_clf else []

        # Ensemble predictions on test set
        preds_price_test = ensemble_predict_reg(reg_models, X_test)
        preds_trend_test = ensemble_predict_clf(clf_models, X_raw=X_test.values, X_scaled=X_test_scaled) if clf_models and len(X_test) > 0 else np.array([])
            
        # Metrics
        if len(y_test_price) > 0:
            mse_test = mean_squared_error(y_test_price, preds_price_test)
            rmse_test = np.sqrt(mse_test)
            mape_test = mean_absolute_percentage_error(y_test_price, preds_price_test) * 100
        else:
            mse_test, rmse_test, mape_test = np.nan, np.nan, np.nan
        
        acc_test = accuracy_score(y_test_trend, preds_trend_test) if len(preds_trend_test) > 0 else None

        # Naive benchmark: tomorrow's close is predicted as today's close.
        baseline_price_test = df["Close"].iloc[split_idx:split_idx + len(y_test_price)]
        if len(y_test_price) > 0 and len(baseline_price_test) == len(y_test_price):
            baseline_rmse_test = np.sqrt(mean_squared_error(y_test_price, baseline_price_test))
            baseline_mape_test = mean_absolute_percentage_error(y_test_price, baseline_price_test) * 100
        else:
            baseline_rmse_test, baseline_mape_test = np.nan, np.nan

        
        
        # --- LSTM Time-Series Model: Test Set Evaluation ---
        lstm_rmse_test = np.nan
        lstm_mape_test = np.nan
        lstm_history = None
        lstm_test_predictions = np.array([])
        lstm_model = None
        close_scaler = None
        lstm_comparison_df = pd.DataFrame()
        sequence_length = 60

        try:
            close_values = df["Close"].astype(float).values
            target_values = y_price.astype(float).values

            # Fit price scaler only on the training-period close values.
            close_scaler = MinMaxScaler()
            close_scaler.fit(close_values[:split_idx].reshape(-1, 1))

            close_scaled = close_scaler.transform(
                close_values.reshape(-1, 1)
            ).flatten()

            X_lstm, y_lstm_scaled, y_lstm_raw, endpoint_indices = [], [], [], []

            # Sequence ending at t predicts the next close (target at row t).
            for endpoint in range(sequence_length - 1, len(df)):
                seq_start = endpoint - sequence_length + 1
                X_lstm.append(close_scaled[seq_start:endpoint + 1])
                raw_target = float(target_values[endpoint])
                y_lstm_raw.append(raw_target)
                y_lstm_scaled.append(
                    float(close_scaler.transform([[raw_target]])[0, 0])
                )
                endpoint_indices.append(endpoint)

            X_lstm = np.asarray(X_lstm, dtype=np.float32)
            y_lstm_scaled = np.asarray(y_lstm_scaled, dtype=np.float32)
            y_lstm_raw = np.asarray(y_lstm_raw, dtype=np.float32)
            endpoint_indices = np.asarray(endpoint_indices, dtype=int)

            train_mask = endpoint_indices < split_idx
            test_mask = endpoint_indices >= split_idx

            X_lstm_train = X_lstm[train_mask]
            y_lstm_train = y_lstm_scaled[train_mask]
            X_lstm_test = X_lstm[test_mask]
            y_lstm_test_raw = y_lstm_raw[test_mask]

            if len(X_lstm_train) < 10 or len(X_lstm_test) == 0:
                st.warning(
                    "Not enough data to train and evaluate LSTM. "
                    "Try selecting a longer historical date range."
                )
            else:
                X_lstm_train = X_lstm_train.reshape(
                    X_lstm_train.shape[0], sequence_length, 1
                )
                X_lstm_test = X_lstm_test.reshape(
                    X_lstm_test.shape[0], sequence_length, 1
                )

                tf.keras.utils.set_random_seed(42)
                lstm_model = Sequential([
                    LSTM(50, return_sequences=True,
                         input_shape=(sequence_length, 1)),
                    Dropout(0.2),
                    LSTM(50),
                    Dropout(0.2),
                    Dense(25, activation="relu"),
                    Dense(1, activation="linear")
                ])
                lstm_model.compile(optimizer="adam", loss="mean_squared_error")

                early_stop = EarlyStopping(
                    monitor="val_loss", patience=3, restore_best_weights=True
                )
                lstm_history = lstm_model.fit(
                    X_lstm_train,
                    y_lstm_train,
                    epochs=20,
                    batch_size=32,
                    validation_split=0.1,
                    callbacks=[early_stop],
                    shuffle=False,
                    verbose=0
                )

                test_predictions_scaled = lstm_model.predict(
                    X_lstm_test, verbose=0
                ).flatten()
                lstm_test_predictions = close_scaler.inverse_transform(
                    test_predictions_scaled.reshape(-1, 1)
                ).flatten()

                lstm_rmse_test = np.sqrt(
                    mean_squared_error(
                        y_lstm_test_raw, lstm_test_predictions
                    )
                )
                lstm_mape_test = (
                    mean_absolute_percentage_error(
                        y_lstm_test_raw, lstm_test_predictions
                    ) * 100
                )

                # Explicit comparison: identical test endpoint rows and targets.
                test_endpoints = endpoint_indices[test_mask]
                comparison_origins = df.index[test_endpoints]
                comparison_actual = y_lstm_test_raw
                comparison_baseline = df["Close"].iloc[test_endpoints].to_numpy(dtype=float)
                comparison_lstm = lstm_test_predictions

                # The target is the next available market close after each origin.
                raw_close_index = raw["Close"].dropna().index
                comparison_target_dates = []
                for origin_date in comparison_origins:
                    origin_position = raw_close_index.get_indexer([origin_date])[0]
                    if origin_position >= 0 and origin_position + 1 < len(raw_close_index):
                        comparison_target_dates.append(raw_close_index[origin_position + 1])
                    else:
                        comparison_target_dates.append(origin_date)

                lstm_comparison_df = pd.DataFrame({
                    "Forecast Origin": comparison_origins,
                    "Target Date": comparison_target_dates,
                    "Actual Next Close": comparison_actual,
                    "Naive Baseline (Today Close)": comparison_baseline,
                    "LSTM Prediction": comparison_lstm,
                    "Baseline Absolute Error": np.abs(comparison_actual - comparison_baseline),
                    "LSTM Absolute Error": np.abs(comparison_actual - comparison_lstm),
                })

        except Exception as lstm_error:
            st.warning(f"LSTM evaluation could not be completed: {lstm_error}")

        # --- Final Prediction Calculation ---
        use_lstm_for_prediction = REGRESSOR_SELECTION == "LSTM"
        lstm_future_forecast_df = None
        lstm_forecast_dates = []

        if use_lstm_for_prediction:
            if lstm_model is None or close_scaler is None:
                st.error(
                    "LSTM could not be trained. Select a longer historical date range "
                    "and run the prediction again."
                )
                st.stop()

            # Use all downloaded raw observations for inference; training data
            # drops the final row because its next-day target is unavailable.
            raw_history = raw["Close"].astype(float).dropna()
            if len(raw_history) < sequence_length:
                st.error(f"LSTM requires at least {sequence_length} closing prices.")
                st.stop()

            historical_display = make_features(raw.copy(), ma_choices)

            if trade_type == "Scalping / Intraday Trading":
                history_close = raw_history.values
                result_pred_price = forecast_with_lstm(
                    lstm_model, history_close, close_scaler, 1, sequence_length
                )[0]
                result_pred_trend = int(result_pred_price > float(history_close[-1]))
                df_for_display = historical_display.copy()
                target_date_display = target_dt
            else:
                target_date = pd.Timestamp(predict_date).normalize()
                last_actual_date = pd.Timestamp(raw_history.index[-1]).normalize()
                target_date_display = target_date

                if target_date <= last_actual_date:
                    eligible = raw_history.loc[
                        raw_history.index.normalize() <= target_date
                    ]
                    if len(eligible) < sequence_length:
                        st.error(
                            "Not enough historical closing prices before the selected date "
                            "for LSTM. Choose a later date or longer history."
                        )
                        st.stop()

                    result_pred_price = forecast_with_lstm(
                        lstm_model, eligible.values, close_scaler, 1, sequence_length
                    )[0]
                    result_pred_trend = int(
                        result_pred_price > float(eligible.iloc[-1])
                    )
                    df_for_display = historical_display.copy()
                else:
                    calendar_days_ahead = (target_date.date() - last_actual_date.date()).days
                    if calendar_days_ahead > max_days:
                        st.warning(
                            f"Forecast horizon limited to {max_days} calendar days."
                        )
                        target_date = last_actual_date + pd.Timedelta(days=max_days)
                        target_date_display = target_date

                    # Forecast only future business dates, starting after the
                    # latest downloaded market observation (not the target-cleaned df).
                    forecast_dates = list(pd.bdate_range(
                        start=last_actual_date + pd.Timedelta(days=1),
                        end=target_date
                    ))
                    if not forecast_dates:
                        forecast_dates = list(pd.bdate_range(
                            start=last_actual_date + pd.Timedelta(days=1),
                            periods=1
                        ))

                    lstm_forecasts = forecast_with_lstm(
                        lstm_model,
                        raw_history.values,
                        close_scaler,
                        len(forecast_dates),
                        sequence_length
                    )
                    lstm_forecast_dates = forecast_dates
                    lstm_future_forecast_df = pd.DataFrame(
                        {
                            "Date": forecast_dates,
                            "Predicted_Close": lstm_forecasts
                        }
                    ).set_index("Date")

                    result_pred_price = float(lstm_forecasts[-1])
                    result_pred_trend = int(
                        result_pred_price > float(raw_history.iloc[-1])
                    )

                    df_for_display = historical_display.copy()
                    future_rows = []
                    previous_close = float(raw_history.iloc[-1])
                    last_volume = raw["Volume"].iloc[-1] if "Volume" in raw.columns else np.nan
                    for date_value, close_value in zip(forecast_dates, lstm_forecasts):
                        future_rows.append({
                            "Open": previous_close,
                            "High": max(previous_close, close_value),
                            "Low": min(previous_close, close_value),
                            "Close": close_value,
                            "Volume": last_volume
                        })
                        previous_close = close_value

                    future_frame = pd.DataFrame(
                        future_rows, index=pd.DatetimeIndex(forecast_dates)
                    )
                    df_extended = pd.concat([df_for_display, future_frame])
                    df_for_display = df_extended.copy()

        else:
            if trade_type == "Scalping / Intraday Trading":
                last_feat = last_feat_row.values
                last_feat_scaled = scaler.transform(last_feat)
                result_pred_price = float(ensemble_predict_reg(reg_models, last_feat)[0])
                result_pred_trend = int(ensemble_predict_clf(
                    clf_models, X_raw=last_feat, X_scaled=last_feat_scaled
                )[0]) if clf_models else 0
                df_for_display = df.copy()
                target_date_display = target_dt
            else:
                target_date = pd.to_datetime(predict_date).normalize()
                last_index = df.index[-1].normalize()
                target_date_display = target_date
                if target_date <= last_index:
                    feat_row_candidates = X.loc[X.index.normalize() <= target_date]
                    feat_row = feat_row_candidates.iloc[[-1]] if not feat_row_candidates.empty else X.iloc[[-1]]
                    last_feat = feat_row.values
                    last_feat_scaled = scaler.transform(last_feat)
                    result_pred_price = float(ensemble_predict_reg(reg_models, last_feat)[0])
                    result_pred_trend = int(ensemble_predict_clf(
                        clf_models, X_raw=last_feat, X_scaled=last_feat_scaled
                    )[0]) if clf_models else 0
                    df_for_display = df.copy()
                else:
                    days_ahead = (target_date.date() - last_index.date()).days
                    if days_ahead > max_days:
                        st.warning(f"Forecast horizon limited to {max_days} days. Using {max_days} days ahead instead.")
                        days_ahead = max_days
                    preds_list, df_extended = iterative_forecast_daily(
                        df, ma_choices, days_ahead, reg_models, clf_models, scaler, features
                    )
                    if preds_list:
                        target_pred = preds_list[-1]
                        result_pred_price = float(target_pred[1])
                        result_pred_trend = int(target_pred[2])
                    else:
                        st.error("Forecasting failed due to data limitations.")
                        result_pred_price, result_pred_trend = np.nan, np.nan
                    df_for_display = df_extended.copy()

                # Save the completed prediction results and open the separate analysis page.
        _prediction_locals = locals()
        _analysis_keys = ['ticker', 'trade_type', 'target_date_display', 'intraday_interval', 'REGRESSOR_SELECTION', 'use_lstm_for_prediction', 'result_pred_price', 'result_pred_trend', 'lstm_future_forecast_df', 'CLASSIFIER_SELECTION', 'can_train_clf', 'traditional_regressor_selection', 'rmse_test', 'mape_test', 'baseline_rmse_test', 'baseline_mape_test', 'lstm_rmse_test', 'lstm_mape_test', 'lstm_comparison_df', 'y_test_trend', 'acc_test', 'preds_trend_test', 'y_test_price', 'df_for_display', 'ma_choices', 'df_extended', 'df', 'preds_price_test']
        st.session_state["analysis_results"] = {
            key: _prediction_locals[key]
            for key in _analysis_keys
            if key in _prediction_locals
        }
        st.switch_page("pages/1_Stock_Analysis.py")
        st.stop()
