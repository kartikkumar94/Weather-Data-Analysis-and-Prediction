import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ---------------- Embedded Dataset (in code) ----------------
def generate_weather_data(
    start_date="2019-01-01",
    periods=1200,
    freq="D",
    seed=42,
    noise_std=2.0,
    trend_strength=0.002
):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=int(periods), freq=freq)

    n = len(dates)
    trend = trend_strength * np.arange(n)

    if freq.startswith("D"):
        dayofyear = dates.dayofyear
        dow = dates.dayofweek
        yearly = 15 + 10 * np.sin(2 * np.pi * dayofyear / 365.0)
        weekly = 2.5 * np.sin(2 * np.pi * dow / 7.0)
        base = yearly + weekly
    else:
        month = dates.month
        base = 15 + 10 * np.sin(2 * np.pi * month / 12.0)

    noise = rng.normal(0, noise_std, size=n)
    temperature = base + trend + noise

    return pd.DataFrame({"date": dates, "temperature": temperature})


def cyclical_exog(dates: pd.DatetimeIndex) -> np.ndarray:
    dow = dates.dayofweek.astype(float)
    month = dates.month.astype(float)

    dow_sin = np.sin(2 * np.pi * dow / 7.0)
    dow_cos = np.cos(2 * np.pi * dow / 7.0)

    month_sin = np.sin(2 * np.pi * month / 12.0)
    month_cos = np.cos(2 * np.pi * month / 12.0)

    return np.column_stack([dow_sin, dow_cos, month_sin, month_cos])


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Weather Forecast - SARIMAX", layout="wide")
st.title("🌦️ Weather Forecast — SARIMAX (Embedded Dataset, Interface)")

with st.sidebar:
    st.header("Dataset (Auto-generated)")
    freq_mode = st.selectbox("Frequency", ["Daily (D)", "Monthly (MS)"], index=0)
    start_date = st.text_input("Start date", value="2019-01-01")

    if freq_mode.startswith("Daily"):
        freq = "D"
        total_periods = st.number_input("Total periods (days)", min_value=200, max_value=5000, value=1200, step=50)
        seasonal_period = 7
    else:
        freq = "MS"
        total_periods = st.number_input("Total periods (months)", min_value=24, max_value=600, value=120, step=12)
        seasonal_period = 12

    noise_std = st.slider("Noise (std dev)", 0.5, 6.0, 2.0, 0.1)
    trend_strength = st.slider("Trend strength", 0.0, 0.01, 0.002, 0.0005)

    st.divider()
    st.header("Model Settings")
    train_ratio = st.slider("Train ratio", 0.5, 0.95, 0.8, 0.01)
    horizon = st.number_input("Forecast horizon (steps)", min_value=1, max_value=3650, value=90, step=10)

    run_btn = st.button("🚀 Run Forecast", type="primary")


if run_btn:
    df = generate_weather_data(
        start_date=start_date,
        periods=int(total_periods),
        freq=freq,
        seed=42,
        noise_std=float(noise_std),
        trend_strength=float(trend_strength)
    ).sort_values("date").reset_index(drop=True)

    n = len(df)
    split_idx = int(n * train_ratio)

    if split_idx <= 20 or split_idx >= n - 5:
        st.error("Train ratio se train/test properly split nahi ho raha. Train ratio adjust karo.")
        st.stop()

    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()

    y_train = train["temperature"].to_numpy(dtype=float)
    y_test = test["temperature"].to_numpy(dtype=float)

    train_dates = pd.DatetimeIndex(train["date"])
    test_dates = pd.DatetimeIndex(test["date"])

    exog_train = cyclical_exog(train_dates)
    exog_test = cyclical_exog(test_dates)

    # ----- SARIMAX (high-level stable defaults) -----
    order = (1, 1, 1)
    seasonal_order = (0, 1, 1, int(seasonal_period))
    trend = "c"

    try:
        model = SARIMAX(
            y_train,
            exog=exog_train,
            order=order,
            seasonal_order=seasonal_order,
            trend=trend,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        res = model.fit(disp=False, maxiter=300)

        # Test forecast
        test_fc = res.get_forecast(steps=len(y_test), exog=exog_test)
        y_pred_test = test_fc.predicted_mean

        mae = mean_absolute_error(y_test, y_pred_test)
        test_rmse = rmse(y_test, y_pred_test)

        st.success("✅ Training complete")
        st.write(f"**Order:** {order} | **Seasonal order:** {seasonal_order}")
        st.write(f"**Test MAE:** {mae:.3f}")
        st.write(f"**Test RMSE:** {test_rmse:.3f}")

        # Future forecast
        last_date = df["date"].max()
        future_dates = pd.date_range(
            start=last_date + pd.tseries.frequencies.to_offset(freq),
            periods=int(horizon),
            freq=freq
        )

        exog_future = cyclical_exog(pd.DatetimeIndex(future_dates))
        future_fc = res.get_forecast(steps=int(horizon), exog=exog_future)

        y_future = future_fc.predicted_mean
        ci = future_fc.conf_int()
        ci_arr = np.asarray(ci)  # works for ndarray/DataFrame

        future_df = pd.DataFrame({
            "date": future_dates,
            "yhat": np.asarray(y_future),
            "lower": ci_arr[:, 0],
            "upper": ci_arr[:, 1],
        })

        st.subheader("Future Forecast (first 50)")
        st.dataframe(future_df.head(50), use_container_width=True)

        # Plot
        plt.figure(figsize=(14, 6))
        plt.plot(train["date"], train["temperature"], label="Train (actual)", color="tab:blue", alpha=0.7)
        plt.plot(test["date"], test["temperature"], label="Test (actual)", color="tab:green", alpha=0.85)
        plt.plot(test["date"], y_pred_test, label="Test (pred)", color="tab:red", linewidth=2)
        plt.plot(future_df["date"], future_df["yhat"], label="Future (pred)", color="tab:orange", linewidth=2)
        plt.fill_between(
            future_df["date"],
            future_df["lower"].values,
            future_df["upper"].values,
            color="tab:orange",
            alpha=0.2,
            label="Uncertainty"
        )
        plt.title("Weather Forecast — SARIMAX (Embedded Dataset)")
        plt.xlabel("Date")
        plt.ylabel("Temperature")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        st.pyplot(plt.gcf(), clear_figure=True)

        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

    except Exception as e:
        st.error(f"Run failed: {e}")