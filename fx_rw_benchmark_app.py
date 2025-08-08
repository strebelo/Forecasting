
import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
import matplotlib.pyplot as plt

st.set_page_config(page_title="FX: Why the Random Walk Wins", layout="wide")

st.title("FX Forecast Lab: Why the Random Walk Is Hard to Beat")

st.markdown("""
This lab lets students pit a few models against the **random walk** (RW) benchmark for exchange rates.
Upload a CSV with **Date** and **Price** (the FX rate, e.g., EUR per USD). Optionally include extra columns as features.
We'll do rolling **1-step-ahead** forecasts and compare models out-of-sample (OOS).
""")

with st.expander("Data format & tips", expanded=False):
    st.markdown("""
    **CSV format (wide):**
    - `Date` in ISO format (YYYY-MM or YYYY-MM-DD)
    - `Price` as the level of the exchange rate (e.g., EUR per USD)
    - Optional extra columns for features (e.g., interest differentials, carry, commodities).

    **Example:**
    ```
    Date,Price,US_EU_rate_diff,Oil
    2000-01-31,0.98,0.50,28.1
    2000-02-29,0.97,0.52,27.4
    ...
    ```
    """)

# --- Sidebar controls ---
st.sidebar.header("Settings")
data_src = st.sidebar.radio("Data source", ["Upload CSV", "Use synthetic demo"], index=0)
test_size_frac = st.sidebar.slider("OOS fraction (test split)", 0.1, 0.6, 0.33, 0.01)
min_train = st.sidebar.slider("Minimum training window (observations)", 60, 240, 120, 6)
max_lag = st.sidebar.slider("Max lags for lags-based models", 1, 24, 12, 1)
use_returns = st.sidebar.checkbox("Model *returns* instead of levels (recommended)", True)
standardize_X = st.sidebar.checkbox("Standardize features (except Price/lag)", True)

model_choices = st.sidebar.multiselect(
    "Models (OOS 1-step-ahead)",
    ["Random Walk", "AR(p)", "Linear (OLS)", "Ridge", "Lasso", "Gradient Boosting", "Random Forest", "ARIMA(p,1,q)"],
    default=["Random Walk", "AR(p)", "Ridge", "Gradient Boosting", "ARIMA(p,1,q)"]
)

seed = st.sidebar.number_input("Random seed (for synthetic demo)", 1, 10_000, 42, 1)

# --- Load data ---
def load_demo(seed=42, n=240, drift=0.0, sigma=0.02):
    rng = np.random.default_rng(seed)
    # Monthly dates
    idx = pd.date_range("2005-01-31", periods=n, freq="M")
    # Random walk in logs: log S_t = log S_{t-1} + drift + eps
    logS = np.zeros(n)
    for t in range(1, n):
        logS[t] = logS[t-1] + drift + rng.normal(0.0, sigma)
    S = np.exp(logS) * 1.2  # start around ~1.2
    df = pd.DataFrame({"Date": idx, "Price": S})
    # Add a "rate differential" feature that has weak predictive content
    x = drift + rng.normal(0, 0.01, size=n)
    df["rate_diff"] = x
    return df

if data_src == "Use synthetic demo":
    df = load_demo(seed=seed)
    st.success("Loaded synthetic random-walk-like FX series.")
    st.dataframe(df.head())
else:
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV to proceed, or switch to the synthetic demo in the sidebar.")
        st.stop()
    df = pd.read_csv(uploaded)

# --- Preprocess ---
def clean_df(df):
    if "Date" not in df.columns or "Price" not in df.columns:
        st.error("CSV must include columns: Date, Price")
        st.stop()
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").reset_index(drop=True)
    out = out.dropna(subset=["Price"])
    # Drop non-numeric columns except Date
    for c in out.columns:
        if c != "Date":
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna().reset_index(drop=True)
    return out

df = clean_df(df)

# Compute returns if requested
if use_returns:
    df["logP"] = np.log(df["Price"])
    df["ret"] = df["logP"].diff()
else:
    df["ret"] = df["Price"].diff()

df = df.dropna().reset_index(drop=True)

# Build features: lags of target and any extra columns
target = "ret" if use_returns else "Price"
feature_cols = [c for c in df.columns if c not in ["Date", "Price", "logP", "ret"]]

def add_lags(df, col, L):
    out = df.copy()
    for l in range(1, L+1):
        out[f"{col}_lag{l}"] = out[col].shift(l)
    return out

Xdf = add_lags(df, target, max_lag)
for c in feature_cols:
    Xdf = add_lags(Xdf, c, min(6, max_lag))

Xdf = Xdf.dropna().reset_index(drop=True)

# Split train/test (rolling evaluation will handle inside)
n = len(Xdf)
test_size = int(np.ceil(test_size_frac * n))
train_size = n - test_size
if train_size < min_train:
    st.warning("Minimum training window too large for the chosen sample. Adjust sliders.")
    st.stop()

y = Xdf[target].values
X = Xdf.drop(columns=["Date", "Price", "logP", "ret"], errors="ignore")
X = X.select_dtypes(include=[np.number]).values

dates = Xdf["Date"].values if "Date" in Xdf.columns else df["Date"].iloc[-len(Xdf):].values

# --- Utility: rolling OOS ---
def rolling_forecast(models_dict, X, y, dates, min_train):
    """
    For each t from min_train to len(y)-1:
      - fit on [0:t)
      - predict yhat_t using X[t]
    """
    results = {name: {"yhat": [], "y": [], "date": []} for name in models_dict}
    n = len(y)
    for t in range(min_train, n):
        Xt = X[:t]
        yt = y[:t]
        x_next = X[t].reshape(1, -1)

        for name, fn in models_dict.items():
            yhat = fn(Xt, yt, x_next, t)
            results[name]["yhat"].append(float(yhat))
            results[name]["y"].append(float(y[t]))
            results[name]["date"].append(dates[t])
    # Convert to DataFrames
    out = {}
    for name, d in results.items():
        out[name] = pd.DataFrame({"Date": d["date"], "y": d["y"], "yhat": d["yhat"]})
    return out

# --- Define model functions ---
def rw_model(Xt, yt, x_next, t):
    # Random walk:
    # If targeting returns, RW forecast for return is 0.
    # If targeting levels, RW forecast for level is last observed level (implemented via feature lag1).
    # Here we assume target is returns or levels lag included; we just return 0 for returns.
    return 0.0 if use_returns else Xt[-1, 0]  # expects first column to be Price/target lag1 if levels

def arp_model(p=12):
    def _model(Xt, yt, x_next, t):
        # Use only the first p lags of the target (assumes they are first in X)
        Xp = Xt[:, :p]
        x_next_p = x_next[:, :p]
        reg = LinearRegression().fit(Xp, yt)
        return reg.predict(x_next_p)[0]
    return _model

def linear_model():
    def _model(Xt, yt, x_next, t):
        reg = LinearRegression().fit(Xt, yt)
        return reg.predict(x_next)[0]
    return _model

def ridge_model():
    def _model(Xt, yt, x_next, t):
        if standardize_X:
            pipe = Pipeline([("scaler", StandardScaler(with_mean=True, with_std=True)),
                             ("model", RidgeCV(alphas=np.logspace(-4, 4, 21))) ])
        else:
            pipe = Pipeline([("model", RidgeCV(alphas=np.logspace(-4, 4, 21))) ])
        pipe.fit(Xt, yt)
        return pipe.predict(x_next)[0]
    return _model

def lasso_model():
    def _model(Xt, yt, x_next, t):
        if standardize_X:
            pipe = Pipeline([("scaler", StandardScaler()), ("model", LassoCV(cv=5, n_alphas=50, max_iter=5000))])
        else:
            pipe = Pipeline([("model", LassoCV(cv=5, n_alphas=50, max_iter=5000))])
        pipe.fit(Xt, yt)
        return pipe.predict(x_next)[0]
    return _model

def gbr_model():
    def _model(Xt, yt, x_next, t):
        gbr = GradientBoostingRegressor(random_state=0)
        gbr.fit(Xt, yt)
        return gbr.predict(x_next)[0]
    return _model

def rf_model():
    def _model(Xt, yt, x_next, t):
        rf = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)
        rf.fit(Xt, yt)
        return rf.predict(x_next)[0]
    return _model

def arima_model(p=1, q=0):
    def _model(Xt, yt, x_next, t):
        # If modeling returns, ARIMA on returns with differencing 0; if levels, ARIMA(p,1,q) on level
        # Our y is target series; we fit ARIMA on yt with (p,0,q) if returns, else (p,1,q)
        try:
            order = (p, 0 if use_returns else 1, q)
            mod = ARIMA(yt, order=order)
            res = mod.fit(method_kwargs={"warn_convergence":False})
            f = res.forecast(steps=1)[0]
            return f
        except Exception:
            # Fallback to RW if numerical issues
            return 0.0 if use_returns else Xt[-1, 0]
    return _model

# Build selected model dict
models = {}
for m in model_choices:
    if m == "Random Walk":
        models[m] = rw_model
    elif m == "AR(p)":
        models[m] = arp_model(p=min(max_lag, 12))
    elif m == "Linear (OLS)":
        models[m] = linear_model()
    elif m == "Ridge":
        models[m] = ridge_model()
    elif m == "Lasso":
        models[m] = lasso_model()
    elif m == "Gradient Boosting":
        models[m] = gbr_model()
    elif m == "Random Forest":
        models[m] = rf_model()
    elif m == "ARIMA(p,1,q)":
        models[m] = arima_model(p=min(max_lag, 3), q=0)

if not models:
    st.error("Select at least one model.")
    st.stop()

# --- Run rolling forecasts ---
results = rolling_forecast(models, X, y, df["Date"].iloc[-len(X):].values, min_train=min_train)

# --- Evaluation metrics & tests ---
def metrics(df_res):
    e = df_res["y"] - df_res["yhat"]
    mse = np.mean(e**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(e))
    # Directional accuracy (on returns)
    direction = np.mean(np.sign(df_res["y"]) == np.sign(df_res["yhat"])) if (df_res["y"].abs().sum() > 0) else np.nan
    return {"RMSE": rmse, "MAE": mae, "DA": direction}

def clark_west_adjusted_mspe(model_df, rw_df):
    # Clark & West (2007) MSPE-adjusted test for nested models (RW null)
    # d_t = e_rw^2 - ( e_m^2 - (yhat_m - yhat_rw)^2 )
    e_rw = rw_df["y"] - rw_df["yhat"]
    e_m  = model_df["y"] - model_df["yhat"]
    d = (e_rw**2) - (e_m**2 - (model_df["yhat"] - rw_df["yhat"])**2)
    d = d.values
    T = len(d)
    # HAC-robust (Newey-West with lag 0 for 1-step ahead approx): use simple t-stat
    dbar = d.mean()
    s2 = np.var(d, ddof=1)
    t = dbar / np.sqrt(s2 / T) if s2 > 0 else np.nan
    return dbar, t

# Collect metrics
rows = []
rw_key = "Random Walk"
rw_df = results[rw_key] if rw_key in results else None

for name, df_res in results.items():
    m = metrics(df_res)
    row = {"Model": name, **m, "Obs": len(df_res)}
    if rw_df is not None and name != rw_key:
        dbar, t = clark_west_adjusted_mspe(df_res, rw_df)
        row["CW dbar"] = dbar
        row["CW t-stat"] = t
    rows.append(row)

eval_df = pd.DataFrame(rows).set_index("Model").sort_values("RMSE")
st.subheader("Out-of-sample performance")
st.dataframe(eval_df.style.format({"RMSE": "{:.6f}", "MAE": "{:.6f}", "DA": "{:.2%}", "CW dbar": "{:.6f}", "CW t-stat": "{:.2f}"}))

st.caption("Clark–West test: positive d̄ and large t suggest the model *could* outperform RW; usually they don't.")

# --- Plot cumulative MSPE differential vs RW ---
if rw_df is not None:
    st.subheader("Cumulative MSPE differential vs Random Walk")
    fig = plt.figure()
    for name, df_res in results.items():
        if name == rw_key: 
            continue
        e_rw = rw_df["y"] - rw_df["yhat"]
        e_m  = df_res["y"] - df_res["yhat"]
        # MSPE differential (model - RW): negative is good for the model
        diff = (e_m**2 - e_rw**2).cumsum()
        plt.plot(df_res["Date"], diff, label=name)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Date"); plt.ylabel("Cumulative (MSPE_model - MSPE_RW)")
    plt.legend()
    st.pyplot(fig)

# --- Residual diagnostics for a selected model ---
st.subheader("Residual diagnostics")
model_sel = st.selectbox("Choose a model for residual checks", list(results.keys()), index=0)
res_df = results[model_sel]
residuals = res_df["y"] - res_df["yhat"]

c1, c2, c3 = st.columns(3)
with c1:
    jb = jarque_bera(residuals)
    st.metric("Jarque–Bera stat", f"{jb[0]:.2f}", help="Normality test (higher = less normal)")
with c2:
    lb = acorr_ljungbox(residuals, lags=[1, 5, 10], return_df=True)
    st.write("Ljung–Box p-values")
    st.dataframe(lb["lb_pvalue"])

with c3:
    fig2 = plt.figure()
    plt.plot(res_df["Date"], residuals)
    plt.title(f"Residuals: {model_sel}")
    plt.xlabel("Date"); plt.ylabel("y - ŷ")
    st.pyplot(fig2)

st.markdown("""
---
### Teaching notes
- The **random walk** forecast (0 return or last level) is a formidable benchmark for FX.
- Rolling, strictly post-sample evaluation is critical. In-sample fits will deceive.
- Even flexible ML (trees/regularization) usually **fails to beat RW** on MSPE out-of-sample.
- Use the **Clark–West** adjustment to test against RW in nested settings.
- If students add numerous features, emphasize the need for **real-time availability**, **no look-ahead**, and **proper cross-validation**.
""")
