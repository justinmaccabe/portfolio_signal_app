
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Tuple

st.set_page_config(page_title="Portfolio Signal Terminal", layout="wide")

# =========================================================
# Portfolio Signal Terminal
# ---------------------------------------------------------
# Run:
#   pip3 install streamlit pandas numpy yfinance plotly
#   python3 -m streamlit run portfolio_signal_app.py
#
# CSV accepted formats:
#   1) ticker,quantity
#   2) ticker,quantity,cost_basis,asset_class
#   3) ticker,weight
#   4) ticker,weight,cost_basis,asset_class
#
# Notes:
# - If you provide weight, weights can be decimals (0.20) or percents (20).
# - If you provide quantity, the app calculates live weights from current prices.
# =========================================================


@st.cache_data(show_spinner=False)
def load_prices(tickers: List[str], period: str = "2y") -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()

    data = yf.download(
        tickers=tickers,
        period=period,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        closes = {}
        for t in tickers:
            try:
                closes[t] = data[t]["Close"]
            except Exception:
                pass
        prices = pd.DataFrame(closes)
    else:
        prices = pd.DataFrame({tickers[0]: data["Close"]})

    return prices.dropna(how="all")


@st.cache_data(show_spinner=False)
def load_intraday_snapshot(tickers: List[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        try:
            info = yf.Ticker(t).fast_info
            rows.append(
                {
                    "ticker": t,
                    "last_price": info.get("lastPrice"),
                    "day_high": info.get("dayHigh"),
                    "day_low": info.get("dayLow"),
                    "previous_close": info.get("previousClose"),
                    "market_cap": info.get("marketCap"),
                }
            )
        except Exception:
            rows.append({"ticker": t})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_benchmark(period: str, benchmark: str) -> pd.Series:
    df = load_prices([benchmark], period=period)
    if df.empty or benchmark not in df.columns:
        return pd.Series(dtype=float)
    return df[benchmark].dropna()


def safe_pct_change(series: pd.Series) -> pd.Series:
    return series.pct_change().replace([np.inf, -np.inf], np.nan)


def annualized_return(daily_returns: pd.Series) -> float:
    daily_returns = daily_returns.dropna()
    if daily_returns.empty:
        return np.nan
    return (1 + daily_returns.mean()) ** 252 - 1


def annualized_vol(daily_returns: pd.Series) -> float:
    daily_returns = daily_returns.dropna()
    if daily_returns.empty:
        return np.nan
    return daily_returns.std() * np.sqrt(252)


def sharpe_ratio(daily_returns: pd.Series, rf: float = 0.0) -> float:
    ar = annualized_return(daily_returns)
    av = annualized_vol(daily_returns)
    if pd.isna(ar) or pd.isna(av) or av == 0:
        return np.nan
    return (ar - rf) / av


def max_drawdown(nav: pd.Series) -> float:
    nav = nav.dropna()
    if nav.empty:
        return np.nan
    peak = nav.cummax()
    dd = nav / peak - 1
    return dd.min()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def rolling_zscore(series: pd.Series, window: int = 20) -> pd.Series:
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std.replace(0, np.nan)


def build_signals(price_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker in price_df.columns:
        s = price_df[ticker].dropna()
        if len(s) < 60:
            continue

        sma20 = s.rolling(20).mean().iloc[-1]
        sma50 = s.rolling(50).mean().iloc[-1]
        sma200 = s.rolling(200).mean().iloc[-1] if len(s) >= 200 else np.nan
        last = s.iloc[-1]
        ret_5d = s.pct_change(5).iloc[-1]
        ret_21d = s.pct_change(21).iloc[-1]
        rsi_14 = rsi(s, 14).iloc[-1]
        z20 = rolling_zscore(s, 20).iloc[-1]
        vol20 = safe_pct_change(s).rolling(20).std().iloc[-1] * np.sqrt(252)

        trend_score = 0
        if pd.notna(sma20) and last > sma20:
            trend_score += 1
        if pd.notna(sma50) and last > sma50:
            trend_score += 1
        if pd.notna(sma200) and last > sma200:
            trend_score += 1
        if pd.notna(sma20) and pd.notna(sma50) and sma20 > sma50:
            trend_score += 1
        if pd.notna(ret_21d) and ret_21d > 0:
            trend_score += 1

        if trend_score >= 4 and pd.notna(rsi_14) and rsi_14 < 75:
            regime = "Bullish"
        elif trend_score <= 1:
            regime = "Bearish"
        else:
            regime = "Neutral"

        if pd.notna(rsi_14) and rsi_14 >= 75:
            action = "Trim / Overbought"
        elif pd.notna(rsi_14) and rsi_14 <= 30 and trend_score >= 2:
            action = "Add on Weakness"
        elif regime == "Bullish":
            action = "Hold / Trend Intact"
        elif regime == "Bearish":
            action = "Reduce / Review Risk"
        else:
            action = "Watch"

        rows.append(
            {
                "ticker": ticker,
                "last": last,
                "sma20": sma20,
                "sma50": sma50,
                "sma200": sma200,
                "ret_5d": ret_5d,
                "ret_21d": ret_21d,
                "rsi14": rsi_14,
                "zscore20": z20,
                "vol20": vol20,
                "trend_score": trend_score,
                "regime": regime,
                "signal": action,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["trend_score", "ret_21d"], ascending=[False, False]).reset_index(drop=True)
    return out


def normalize_weights(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return s
    if s.max() > 1.0001:
        s = s / 100.0
    total = s.sum()
    if total and not np.isclose(total, 1.0):
        s = s / total
    return s


def infer_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}

    ticker_col = None
    qty_col = None
    weight_col = None

    for candidate in ["ticker", "symbol", "security", "asset"]:
        if candidate in cols:
            ticker_col = cols[candidate]
            break

    for candidate in ["quantity", "qty", "shares", "position", "units"]:
        if candidate in cols:
            qty_col = cols[candidate]
            break

    for candidate in ["weight", "weights", "target_weight", "portfolio_weight", "allocation"]:
        if candidate in cols:
            weight_col = cols[candidate]
            break

    if ticker_col is None:
        raise ValueError("CSV must include a ticker column.")
    if qty_col is None and weight_col is None:
        raise ValueError("CSV must include either quantity or weight.")

    rename_map = {ticker_col: "ticker"}
    if qty_col is not None:
        rename_map[qty_col] = "quantity"
    if weight_col is not None:
        rename_map[weight_col] = "weight"

    for optional in ["cost_basis", "entry_price", "asset_class", "benchmark"]:
        if optional in cols:
            rename_map[cols[optional]] = optional

    out = df.rename(columns=rename_map).copy()
    out["ticker"] = out["ticker"].astype(str).str.upper().str.strip()

    if "quantity" in out.columns:
        out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    else:
        out["quantity"] = np.nan

    if "weight" in out.columns:
        out["weight"] = normalize_weights(out["weight"])
    else:
        out["weight"] = np.nan

    if "cost_basis" in out.columns:
        out["cost_basis"] = pd.to_numeric(out["cost_basis"], errors="coerce")
    elif "entry_price" in out.columns:
        out["cost_basis"] = pd.to_numeric(out["entry_price"], errors="coerce")
    else:
        out["cost_basis"] = np.nan

    if "asset_class" not in out.columns:
        out["asset_class"] = "Unknown"

    return out.dropna(subset=["ticker"])


def portfolio_nav(price_df: pd.DataFrame, positions: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    pos = positions.copy()
    pos = pos[pos["ticker"].isin(price_df.columns)].copy()

    latest = price_df.ffill().iloc[-1]
    pos["last_price"] = pos["ticker"].map(latest)

    # Quantity mode
    if pos["quantity"].notna().any():
        pos["market_value"] = pos["quantity"] * pos["last_price"]
        weights = pos.groupby("ticker", as_index=False)["market_value"].sum()
        total = weights["market_value"].sum()
        weights["weight"] = weights["market_value"] / total if total else 0.0
    # Weight mode
    else:
        weights = pos.groupby("ticker", as_index=False)["weight"].sum()
        total = weights["weight"].sum()
        weights["weight"] = weights["weight"] / total if total else 0.0
        portfolio_notional = 1_000_000
        pos = pos.merge(weights, on="ticker", how="left", suffixes=("", "_agg"))
        pos["market_value"] = portfolio_notional * pos["weight_agg"]
        pos["quantity"] = pos["market_value"] / pos["last_price"]

    aligned = price_df[weights["ticker"].tolist()].copy().ffill().dropna()
    rets = aligned.pct_change().dropna()
    w = weights.set_index("ticker")["weight"].reindex(rets.columns).fillna(0)
    port_rets = rets.mul(w, axis=1).sum(axis=1)
    nav = (1 + port_rets).cumprod()
    return nav, pos


def exposure_table(position_values: pd.DataFrame) -> pd.DataFrame:
    g = position_values.groupby("asset_class", as_index=False)["market_value"].sum()
    total = g["market_value"].sum()
    g["weight"] = g["market_value"] / total if total else 0
    return g.sort_values("market_value", ascending=False)


def top_contributors(price_df: pd.DataFrame, position_values: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
    last = price_df.ffill().iloc[-1]
    prev = price_df.ffill().shift(lookback).iloc[-1]
    out = position_values.groupby("ticker", as_index=False).agg(
        quantity=("quantity", "sum"),
        market_value=("market_value", "sum"),
    )
    out["last"] = out["ticker"].map(last)
    out["prev"] = out["ticker"].map(prev)
    out["ret_lb"] = out["last"] / out["prev"] - 1
    out["pnl_est"] = out["quantity"] * (out["last"] - out["prev"])
    return out.sort_values("pnl_est", ascending=False)


def compare_to_benchmark(nav: pd.Series, benchmark_prices: pd.Series) -> pd.DataFrame:
    if nav.empty or benchmark_prices.empty:
        return pd.DataFrame()
    bmk = benchmark_prices.reindex(nav.index).ffill().dropna()
    common = nav.reindex(bmk.index).dropna()
    bmk = bmk.reindex(common.index).dropna()
    common = common.reindex(bmk.index).dropna()
    if common.empty or bmk.empty:
        return pd.DataFrame()
    return pd.DataFrame({"Portfolio": common / common.iloc[0], "Benchmark": bmk / bmk.iloc[0]})


def demo_positions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["EEM", "QMOM", "AVUV", "EFA", "HYG", "QUAL", "SCHP", "DBMF", "KMLM", "IEF", "SPY"],
            "quantity": [322, 272, 151, 154, 109, 38, 199, 99, 91, 26, 3],
            "cost_basis": [58.68, 67.71, 106.26, 97.46, 79.67, 196.22, 26.77, 30.70, 27.87, 95.99, 667.25],
            "asset_class": [
                "ETF_EM_Equity",
                "ETF_US_Momentum",
                "ETF_SmallCap_Value",
                "ETF_Intl_Equity",
                "ETF_HighYield_Bond",
                "ETF_US_Quality",
                "ETF_TIPS",
                "ETF_ManagedFutures",
                "ETF_ManagedFutures",
                "ETF_Treasury",
                "ETF_US_Equity",
            ],
        }
    )


st.title("Portfolio Signal Terminal")
st.caption("Upload a positions CSV and get dashboarding, portfolio analytics, and signal generation in one place.")

with st.sidebar:
    st.header("Settings")
    benchmark = st.text_input("Benchmark ticker", value="SPY")
    lookback_period = st.selectbox("History", ["6mo", "1y", "2y", "5y"], index=2)
    rf_rate = st.number_input("Risk-free rate", min_value=0.0, max_value=0.15, value=0.03, step=0.005)
    uploaded = st.file_uploader("Upload positions CSV", type=["csv"])

    st.markdown("### CSV requirements")
    st.code("ticker,quantity,cost_basis,asset_class", language="text")
    st.code("ticker,weight,cost_basis,asset_class", language="text")

try:
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        positions = infer_required_columns(raw)
    else:
        positions = demo_positions()
        st.info("No CSV uploaded yet. Showing your default portfolio so you can explore the app.")
except Exception as e:
    st.error(f"Could not read the CSV: {e}")
    st.stop()

tickers = sorted(positions["ticker"].dropna().unique().tolist())
prices = load_prices(tickers, period=lookback_period)
if prices.empty:
    st.error("No price data could be loaded for the uploaded symbols.")
    st.stop()

snapshot = load_intraday_snapshot(tickers)
bmk_prices = load_benchmark(lookback_period, benchmark)
nav, valued_positions = portfolio_nav(prices, positions)
signals = build_signals(prices)
exposure = exposure_table(valued_positions)
contributors = top_contributors(prices, valued_positions, lookback=21)
comparison = compare_to_benchmark(nav, bmk_prices)

latest_port_value = valued_positions["market_value"].sum()
weighted_cost = (valued_positions["quantity"] * valued_positions["cost_basis"]).sum()
unrealized = latest_port_value - weighted_cost if pd.notna(weighted_cost) else np.nan
port_rets = nav.pct_change().dropna()

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Portfolio Value", f"${latest_port_value:,.0f}")
metric2.metric("Unrealized P/L", "N/A" if pd.isna(unrealized) else f"${unrealized:,.0f}")
metric3.metric("Ann. Return", "N/A" if port_rets.empty else f"{annualized_return(port_rets):.1%}")
metric4.metric("Max Drawdown", "N/A" if nav.empty else f"{max_drawdown(nav):.1%}")

metric5, metric6, metric7, metric8 = st.columns(4)
metric5.metric("Ann. Vol", "N/A" if port_rets.empty else f"{annualized_vol(port_rets):.1%}")
metric6.metric("Sharpe", "N/A" if port_rets.empty else f"{sharpe_ratio(port_rets, rf=rf_rate):.2f}")
metric7.metric("Positions", f"{len(tickers)}")
metric8.metric("Benchmark", benchmark)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Terminal", "Signals", "Portfolio", "Risk", "Position Drilldown"])

with tab1:
    st.subheader("Portfolio vs Benchmark")
    if not comparison.empty:
        comp_long = comparison.reset_index().melt(id_vars="Date", var_name="Series", value_name="Indexed")
        fig = px.line(comp_long, x="Date", y="Indexed", color="Series")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Benchmark comparison unavailable.")

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.subheader("Live Position Board")
        board = valued_positions.groupby(["ticker", "asset_class"], as_index=False).agg(
            quantity=("quantity", "sum"),
            market_value=("market_value", "sum"),
            cost_basis=("cost_basis", "mean"),
        )
        board = board.merge(snapshot, on="ticker", how="left")
        board["weight"] = board["market_value"] / board["market_value"].sum()
        board["distance_from_cost"] = board["last_price"] / board["cost_basis"] - 1
        board = board.sort_values("market_value", ascending=False)
        st.dataframe(
            board[
                [
                    "ticker",
                    "asset_class",
                    "quantity",
                    "last_price",
                    "market_value",
                    "weight",
                    "distance_from_cost",
                    "day_high",
                    "day_low",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with col_b:
        st.subheader("Exposure")
        fig2 = px.pie(exposure, names="asset_class", values="market_value", hole=0.45)
        fig2.update_layout(height=420)
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("Signal Engine")
    if signals.empty:
        st.warning("Not enough data to calculate signals.")
    else:
        regime_filter = st.multiselect(
            "Filter regime",
            options=sorted(signals["regime"].dropna().unique().tolist()),
            default=sorted(signals["regime"].dropna().unique().tolist()),
        )
        signal_filter = st.multiselect(
            "Filter signal",
            options=sorted(signals["signal"].dropna().unique().tolist()),
            default=sorted(signals["signal"].dropna().unique().tolist()),
        )
        filtered = signals[
            signals["regime"].isin(regime_filter) & signals["signal"].isin(signal_filter)
        ]
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        st.markdown("### Highest Priority Reviews")
        review = filtered[
            filtered["signal"].isin(["Trim / Overbought", "Reduce / Review Risk", "Add on Weakness"])
        ]
        if review.empty:
            st.success("No urgent review flags right now.")
        else:
            st.dataframe(
                review[["ticker", "regime", "signal", "rsi14", "ret_21d", "trend_score"]],
                use_container_width=True,
                hide_index=True,
            )

with tab3:
    st.subheader("Contributors and Allocation")
    left, right = st.columns(2)
    with left:
        top_up = contributors.head(10).copy()
        fig3 = px.bar(top_up, x="ticker", y="pnl_est")
        fig3.update_layout(height=380, title="Top 21-Day Estimated Contributors")
        st.plotly_chart(fig3, use_container_width=True)
    with right:
        top_down = contributors.sort_values("pnl_est", ascending=True).head(10).copy()
        fig4 = px.bar(top_down, x="ticker", y="pnl_est")
        fig4.update_layout(height=380, title="Bottom 21-Day Estimated Contributors")
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("### Allocation Table")
    st.dataframe(exposure, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Risk Dashboard")
    returns = prices.pct_change().dropna(how="all")

    if len(returns.columns) > 1:
        corr = returns.corr()
        fig5 = px.imshow(corr, text_auto=False, aspect="auto")
        fig5.update_layout(height=550, title="Correlation Matrix")
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("Need more than one asset for a correlation matrix.")

    drawdown = nav / nav.cummax() - 1
    dd_df = drawdown.rename("drawdown").reset_index()
    fig6 = px.line(dd_df, x="Date", y="drawdown")
    fig6.update_layout(height=320, title="Portfolio Drawdown")
    st.plotly_chart(fig6, use_container_width=True)

with tab5:
    st.subheader("Position Drilldown")
    selected = st.selectbox("Select ticker", tickers)
    s = prices[selected].dropna()
    sig_row = signals[signals["ticker"] == selected]

    chart_df = pd.DataFrame(
        {
            "price": s,
            "sma20": s.rolling(20).mean(),
            "sma50": s.rolling(50).mean(),
            "sma200": s.rolling(200).mean(),
        }
    ).dropna(how="all")

    fig7 = go.Figure()
    fig7.add_trace(go.Scatter(x=chart_df.index, y=chart_df["price"], name="Price"))
    fig7.add_trace(go.Scatter(x=chart_df.index, y=chart_df["sma20"], name="SMA 20"))
    fig7.add_trace(go.Scatter(x=chart_df.index, y=chart_df["sma50"], name="SMA 50"))
    fig7.add_trace(go.Scatter(x=chart_df.index, y=chart_df["sma200"], name="SMA 200"))
    fig7.update_layout(height=460, title=f"{selected} Price and Trend")
    st.plotly_chart(fig7, use_container_width=True)

    rsi_series = rsi(s).rename(selected)
    fig8 = px.line(rsi_series.reset_index(), x="Date", y=selected)
    fig8.add_hline(y=70)
    fig8.add_hline(y=30)
    fig8.update_layout(height=280, title=f"{selected} RSI (14)")
    st.plotly_chart(fig8, use_container_width=True)

    if not sig_row.empty:
        row = sig_row.iloc[0]
        st.markdown("### Current Read")
        st.write(
            {
                "Ticker": row["ticker"],
                "Regime": row["regime"],
                "Signal": row["signal"],
                "Trend Score": int(row["trend_score"]),
                "5D Return": None if pd.isna(row["ret_5d"]) else round(float(row["ret_5d"]), 4),
                "21D Return": None if pd.isna(row["ret_21d"]) else round(float(row["ret_21d"]), 4),
                "RSI14": None if pd.isna(row["rsi14"]) else round(float(row["rsi14"]), 2),
                "20D Z-Score": None if pd.isna(row["zscore20"]) else round(float(row["zscore20"]), 2),
                "20D Ann. Vol": None if pd.isna(row["vol20"]) else round(float(row["vol20"]), 4),
            }
        )

st.markdown("---")
st.subheader("Export Signal Table")
if not signals.empty:
    csv_bytes = signals.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download signals CSV",
        data=csv_bytes,
        file_name="portfolio_signals.csv",
        mime="text/csv",
    )

st.caption("For institutional-grade data, replace yfinance with your paid market-data feed.")
