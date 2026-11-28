import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Stock Analysis", layout="wide")
st.title("Stock Analysis Results")

if "analysis_results" not in st.session_state:
    st.warning("No prediction results found. Return to the dashboard and click Run Prediction.")
    st.switch_page("Stock_price_prediction.py")
    st.stop()

# Restore the completed prediction results for the existing analysis tabs.
globals().update(st.session_state["analysis_results"])

if st.button("← Back to Dashboard"):
    st.switch_page("Stock_price_prediction.py")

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
