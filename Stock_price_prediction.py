# app.py
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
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

# ---------------- Sidebar (Beginner UX) -------------
st.sidebar.header("Inputs")

ticker = st.sidebar.text_input("Ticker (e.g. AAPL, INFY)", value="AAPL", key="ticker_in")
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

        # ---------- Tabs: Prediction | Accuracy | Charts | Data | Download ----------
        tab_pred, tab_acc, tab_charts, tab_data, tab_download = st.tabs(["Prediction", "Accuracy", "Charts", "Data", "Download"])

        with tab_pred:
            st.header("🔮 Prediction")
            st.write(f"**Ticker:** {ticker}")
            if trade_type == "Scalping / Intraday Trading":
                st.write(f"**Requested timestamp:** `{target_date_display}` (Interval: {intraday_interval})")
            else:
                st.write(f"**Requested date:** `{target_date_display.date()}`")
            st.write(f"**Price Model:** `{REGRESSOR_SELECTION}`")
            if use_lstm_for_prediction:
                st.caption("LSTM recursively forecasts closing prices from the latest 60 observations. Multi-step forecasts can accumulate error.")
            st.write(f"**Trend Model:** `{CLASSIFIER_SELECTION if can_train_clf else 'N/A'}`")
            
            c1, c2 = st.columns(2)
            c1.metric("Predicted Close Price", f"{result_pred_price:.2f}")
            c2.metric("Predicted Trend", "📈 Up (1)" if result_pred_trend == 1 else "📉 Down (0)")
            if REGRESSOR_SELECTION == "LSTM":
                st.caption("The displayed price is the LSTM forecast. Trend is predicted by the selected trend model.")
            else:
                st.caption("Note: 'Ensemble' results are an average/vote of all selected model types.")
            if use_lstm_for_prediction and 'lstm_future_forecast_df' in locals():
                st.subheader("LSTM Future Forecast")
                st.dataframe(lstm_future_forecast_df, use_container_width=True)

        with tab_acc:
            st.header("📊 Accuracy & Test Metrics")
            st.markdown(f"#### Price Prediction ({traditional_regressor_selection if REGRESSOR_SELECTION == 'LSTM' else REGRESSOR_SELECTION}) on Test Set")
            if REGRESSOR_SELECTION == "LSTM":
                st.caption("Traditional model metrics are shown as a comparison; the main Prediction tab uses LSTM.")
            if not np.isnan(rmse_test):
                metric_col1, metric_col2 = st.columns(2)
                metric_col1.metric("Model RMSE", f"{rmse_test:.4f}")
                metric_col2.metric("Model MAPE", f"{mape_test:.2f}%")
                st.caption("Metrics are calculated on the chronological holdout test set.")
            else:
                st.info("Not enough test data to compute regression metrics.")

            st.markdown("#### Naive Baseline Comparison")
            st.caption("Baseline prediction: next closing price = current closing price.")
            if not np.isnan(baseline_rmse_test):
                baseline_col1, baseline_col2 = st.columns(2)
                baseline_col1.metric("Baseline RMSE", f"{baseline_rmse_test:.4f}")
                baseline_col2.metric("Baseline MAPE", f"{baseline_mape_test:.2f}%")
                if rmse_test < baseline_rmse_test:
                    st.success("The selected ML model performs better than the naive baseline on RMSE.")
                elif rmse_test > baseline_rmse_test:
                    st.warning("The naive baseline performs better than the selected ML model on RMSE.")
                else:
                    st.info("The selected ML model and naive baseline have equal RMSE.")
            else:
                st.info("Baseline metrics could not be calculated for this test set.")
                

            
            st.markdown("#### LSTM Time-Series Model")

            if not np.isnan(lstm_rmse_test):
                lstm_col1, lstm_col2 = st.columns(2)
                lstm_col1.metric("LSTM RMSE", f"{lstm_rmse_test:.4f}")
                lstm_col2.metric("LSTM MAPE", f"{lstm_mape_test:.2f}%")

                if lstm_rmse_test < rmse_test:
                    st.success(
                        "LSTM achieved lower RMSE than the selected "
                        "traditional ML model on this test set."
                    )
                elif lstm_rmse_test > rmse_test:
                    st.info(
                        "The selected traditional ML model achieved "
                        "lower RMSE than LSTM on this test set."
                    )
                else:
                    st.info("Both models achieved equal RMSE.")
            else:
                st.info(
                    "LSTM metrics are unavailable. Check the training "
                    "message above or use a longer historical date range."
                )

            if not lstm_comparison_df.empty:
                st.markdown("#### Same-Test-Date Comparison")
                st.caption(
                    "Each row compares the naive baseline and LSTM on the same "
                    "forecast origin and next-close target."
                )
                st.dataframe(
                    lstm_comparison_df,
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "Download same-date LSTM vs baseline comparison (CSV)",
                    data=lstm_comparison_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{ticker.lower()}_lstm_baseline_test_comparison.csv",
                    mime="text/csv"
                )

            st.markdown(f"#### Trend Prediction ({CLASSIFIER_SELECTION}) on Test Set")
            if can_train_clf and acc_test is not None:
                st.write(f"- **Trend Accuracy:** **{acc_test*100:.2f}%**")
                try:
                    cm = confusion_matrix(y_test_trend, preds_trend_test)
                    cm_df = pd.DataFrame(cm, index=["Actual Down(0)","Actual Up(1)"], columns=["Pred Down(0)","Pred Up(1)"])
                    st.write("Confusion matrix (test):")
                    st.dataframe(cm_df)
                except Exception:
                    st.info("Confusion matrix calculation failed.")
            else:
                st.info("Trend classifier not trained or not enough test data.")

        with tab_charts:
            st.header("📈 Charts")
            st.subheader("Candlestick + Moving Averages")
            fig = go.Figure(data=[go.Candlestick(x=df_for_display.index,
                                    open=df_for_display['Open'],
                                    high=df_for_display['High'],
                                    low=df_for_display['Low'],
                                    close=df_for_display['Close'],
                                    name='Price')])
            for w in ma_choices:
                col = f"MA{w}"
                if col in df_for_display.columns:
                    fig.add_trace(go.Scatter(x=df_for_display.index, y=df_for_display[col], mode='lines', name=col))
            
            # Highlight future predictions in the chart.
            if use_lstm_for_prediction and lstm_future_forecast_df is not None:
                fig.add_trace(go.Scatter(
                    x=lstm_future_forecast_df.index,
                    y=lstm_future_forecast_df["Predicted_Close"],
                    mode="markers+lines",
                    name="LSTM Forecast",
                    line=dict(dash="dot", width=2),
                    marker=dict(symbol="circle", size=5, color="orange")
                ))
            elif trade_type != "Scalping / Intraday Trading" and 'df_extended' in locals():
                prediction_index = df_extended.index[len(df)-1:]
                fig.add_trace(go.Scatter(
                    x=prediction_index,
                    y=df_extended.loc[prediction_index, 'Close'],
                    mode='markers+lines',
                    name='Forecasted Price',
                    line=dict(dash='dot', width=2),
                    marker=dict(symbol='circle', size=5, color='orange')
                ))
            
            fig.update_layout(xaxis_rangeslider_visible=True, height=650)
            plotly_config = {"displayModeBar": True, "scrollZoom": True}
            st.plotly_chart(fig, use_container_width=True, config=plotly_config)

            st.subheader("Predicted vs Actual (Test set)")
            if 'preds_price_test' in locals() and len(preds_price_test) > 0:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=y_test_price.index, y=y_test_price, mode='lines', name='Actual Price'))
                fig2.add_trace(go.Scatter(x=y_test_price.index, y=preds_price_test, mode='lines', name='Predicted Price'))
                fig2.update_layout(height=420)
                st.plotly_chart(fig2, use_container_width=True, config=plotly_config)
            else:
                st.info("No test predictions to plot (not enough data).")

        # ---------- Exploratory Data Analysis ----------
        st.subheader("Exploratory Data Analysis")

        # Use historical processed data for analysis (not recursive forecast rows)
        eda_df = df.copy()

        # Summary statistics for core market columns
        st.markdown("#### Statistical Summary")
        summary_columns = [
            col for col in ["Open", "High", "Low", "Close", "Adj close", "Volume"]
            if col in eda_df.columns
        ]
        if summary_columns:
            st.dataframe(
                eda_df[summary_columns].describe().round(2),
                use_container_width=True
            )
        else:
            st.info("No standard OHLCV columns are available for summary statistics.")

        # Daily / intraday returns and rolling volatility
        if "Return" not in eda_df.columns:
            eda_df["Return"] = eda_df["Close"].pct_change()

        eda_df["Rolling_Volatility"] = (
            eda_df["Return"].rolling(window=20).std()
        )

        st.markdown("#### Closing Price & Rolling Volatility")
        fig_eda, ax = plt.subplots(figsize=(12, 4))
        ax.plot(eda_df.index, eda_df["Close"], label="Close Price")
        ax.set_title(f"{ticker} Closing Price")
        ax.set_xlabel("Date / Time")
        ax.set_ylabel("Price")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig_eda.tight_layout()
        st.pyplot(fig_eda, use_container_width=True)
        plt.close(fig_eda)

        fig_vol, ax = plt.subplots(figsize=(12, 4))
        ax.plot(
            eda_df.index,
            eda_df["Rolling_Volatility"],
            label="20-period Rolling Volatility"
        )
        ax.set_title("Rolling Volatility")
        ax.set_xlabel("Date / Time")
        ax.set_ylabel("Volatility (standard deviation of returns)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig_vol.tight_layout()
        st.pyplot(fig_vol, use_container_width=True)
        plt.close(fig_vol)

        st.markdown("#### Return Distribution")
        returns = eda_df["Return"].replace([np.inf, -np.inf], np.nan).dropna()
        if not returns.empty:
            fig_returns, ax = plt.subplots(figsize=(10, 4))
            ax.hist(returns, bins=40, edgecolor="black")
            ax.set_title("Distribution of Returns")
            ax.set_xlabel("Return")
            ax.set_ylabel("Frequency")
            ax.grid(True, alpha=0.25)
            fig_returns.tight_layout()
            st.pyplot(fig_returns, use_container_width=True)
            plt.close(fig_returns)
        else:
            st.info("Not enough return data to plot the distribution.")

        st.markdown("#### Feature Correlation Heatmap")
        correlation_columns = [
            col for col in ["Open", "High", "Low", "Close", "Volume", "Return", "RSI"]
            if col in eda_df.columns
        ]
        correlation_columns += [
            col for col in eda_df.columns
            if col.startswith("MA") and col not in correlation_columns
        ]
        correlation_data = eda_df[correlation_columns].select_dtypes(include=np.number)

        if len(correlation_data.columns) >= 2:
            correlation = correlation_data.corr()
            fig_corr, ax = plt.subplots(
                figsize=(max(8, len(correlation.columns) * 0.8), 6)
            )
            sns.heatmap(
                correlation,
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                linewidths=0.4,
                ax=ax
            )
            ax.set_title("Correlation Between Market Features")
            fig_corr.tight_layout()
            st.pyplot(fig_corr, use_container_width=True)
            plt.close(fig_corr)
        else:
            st.info("At least two numeric features are required for correlation analysis.")

        with tab_data:
            st.header("📄 Processed Data")
            st.dataframe(df_for_display.tail(50))

        with tab_download:
            st.header("📥 Download")
            csv1 = df_for_display.to_csv().encode("utf-8")
            st.download_button("Download processed data (CSV)", csv1, f"{ticker}_processed.csv", "text/csv")

            if use_lstm_for_prediction and lstm_future_forecast_df is not None:
                forecast_csv = lstm_future_forecast_df.to_csv().encode("utf-8")
                st.download_button(
                    "Download LSTM forecast (CSV)",
                    forecast_csv,
                    f"{ticker}_lstm_forecast.csv",
                    "text/csv"
                )
            
            try:
                preds_table = pd.DataFrame({
                    "Date": y_test_price.index,
                    "Actual_Price": y_test_price.values,
                    "Predicted_Price": preds_price_test
                }).set_index("Date")
                csv2 = preds_table.to_csv().encode("utf-8")
                st.download_button("Download test predictions (CSV)", csv2, f"{ticker}_predictions_test.csv", "text/csv")
            except Exception:
                st.info("No test predictions available for download.")