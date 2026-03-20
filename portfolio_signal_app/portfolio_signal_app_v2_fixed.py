
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Portfolio Signal Terminal", layout="wide")

# =========================================================
# Portfolio Signal Terminal
# Upgraded single-file Streamlit app
#
# Run:
#   pip3 install streamlit pandas numpy yfinance plotly
#   python3 -m streamlit run portfolio_signal_app_v2.py
#
# Supported CSV styles:
#   ticker,quantity,cost_basis,asset_class
#   symbol,shares,entry_price,asset_class
#   ticker,weight,asset_class
# =========================================================


@st.cache_data(show_spinner=False, ttl=900)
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
                continue
        prices = pd.DataFrame(closes)
    else:
        prices = pd.DataFrame({tickers[0]: data["Close"]})

    return prices.dropna(how="all")


@st.cache_data(show_spinner=False, ttl=900)
def load_snapshot(tickers: List[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        row = {"ticker": t}
        try:
            info = yf.Ticker(t).fast_info
            row.update(
                {
                    "last_price": info.get("lastPrice"),
                    "previous_close": info.get("previousClose"),
                    "day_high": info.get("dayHigh"),
                    "day_low": info.get("dayLow"),
                    "market_cap": info.get("marketCap"),
                }
            )
        except Exception:
            pass
        rows.append(row)
    return pd.DataFrame(rows)


def safe_pct_change(series: pd.Series) -> pd.Series:
    return series.pct_change().replace([np.inf, -np.inf], np.nan)


def annualized_return(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if r.empty:
        return np.nan
    return (1 + r.mean()) ** 252 - 1


def annualized_vol(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if r.empty:
        return np.nan
    return r.std() * np.sqrt(252)


def sharpe_ratio(daily_returns: pd.Series, rf: float = 0.0) -> float:
    ar = annualized_return(daily_returns)
    av = annualized_vol(daily_returns)
    if pd.isna(ar) or pd.isna(av) or av == 0:
        return np.nan
    return (ar - rf) / av


def max_drawdown(nav: pd.Series) -> float:
    s = nav.dropna()
    if s.empty:
        return np.nan
    peak = s.cummax()
    dd = s / peak - 1
    return dd.min()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean().replace(0, np.nan)
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def zscore(series: pd.Series, window: int = 20) -> pd.Series:
    m = series.rolling(window).mean()
    s = series.rolling(window).std().replace(0, np.nan)
    return (series - m) / s


def infer_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}

    ticker_col = next((cols[c] for c in ["ticker", "symbol", "security", "asset"] if c in cols), None)
    quantity_col = next((cols[c] for c in ["quantity", "qty", "shares", "position", "units"] if c in cols), None)
    weight_col = next((cols[c] for c in ["weight", "portfolio_weight", "target_weight"] if c in cols), None)

    if ticker_col is None:
        raise ValueError("CSV needs a ticker column (or symbol/security/asset).")
    if quantity_col is None and weight_col is None:
        raise ValueError("CSV needs either quantity/shares or weight.")

    rename_map = {ticker_col: "ticker"}
    if quantity_col is not None:
        rename_map[quantity_col] = "quantity"
    if weight_col is not None:
        rename_map[weight_col] = "weight"

    for optional in ["cost_basis", "entry_price", "asset_class", "benchmark"]:
        if optional in cols:
            rename_map[cols[optional]] = optional

    out = df.rename(columns=rename_map).copy()
    out["ticker"] = out["ticker"].astype(str).str.upper().str.strip()

    if "quantity" in out.columns:
        out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    if "weight" in out.columns:
        out["weight"] = pd.to_numeric(out["weight"], errors="coerce")

    if "cost_basis" not in out.columns and "entry_price" in out.columns:
        out["cost_basis"] = pd.to_numeric(out["entry_price"], errors="coerce")
    elif "cost_basis" in out.columns:
        out["cost_basis"] = pd.to_numeric(out["cost_basis"], errors="coerce")
    else:
        out["cost_basis"] = np.nan

    if "asset_class" not in out.columns:
        out["asset_class"] = "Unknown"

    return out.dropna(subset=["ticker"]).copy()


def build_position_values(prices: pd.DataFrame, positions: pd.DataFrame, assumed_capital: float) -> pd.DataFrame:
    latest = prices.ffill().iloc[-1]
    pos = positions.copy()
    pos = pos[pos["ticker"].isin(prices.columns)].copy()
    pos["last_price"] = pos["ticker"].map(latest)

    has_quantity = "quantity" in pos.columns and pos["quantity"].notna().any()

    if has_quantity:
        pos["quantity"] = pd.to_numeric(pos["quantity"], errors="coerce").fillna(0.0)
        pos["market_value"] = pos["quantity"] * pos["last_price"]
    else:
        pos["weight"] = pd.to_numeric(pos["weight"], errors="coerce").fillna(0.0)
        weight_sum = pos["weight"].sum()
        if weight_sum > 0:
            pos["weight"] = pos["weight"] / weight_sum
        pos["market_value"] = pos["weight"] * assumed_capital
        pos["quantity"] = pos["market_value"] / pos["last_price"]

    total_mv = pos["market_value"].sum()
    pos["weight"] = pos["market_value"] / total_mv if total_mv else 0.0
    return pos


def portfolio_nav(price_df: pd.DataFrame, valued_positions: pd.DataFrame) -> pd.Series:
    weights = valued_positions.groupby("ticker", as_index=False)["market_value"].sum()
    total = weights["market_value"].sum()
    weights["weight"] = weights["market_value"] / total if total else 0.0

    aligned = price_df[weights["ticker"].tolist()].copy().ffill().dropna()
    if aligned.empty:
        return pd.Series(dtype=float)

    rets = aligned.pct_change().dropna()
    if rets.empty:
        return pd.Series(dtype=float)

    w = weights.set_index("ticker")["weight"].reindex(rets.columns).fillna(0.0)
    port_rets = rets.mul(w, axis=1).sum(axis=1)
    return (1 + port_rets).cumprod()


def exposure_table(valued_positions: pd.DataFrame) -> pd.DataFrame:
    g = valued_positions.groupby("asset_class", as_index=False)["market_value"].sum()
    total = g["market_value"].sum()
    g["weight"] = g["market_value"] / total if total else 0.0
    return g.sort_values("market_value", ascending=False)


def top_contributors(price_df: pd.DataFrame, valued_positions: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
    latest = price_df.ffill().iloc[-1]
    prev = price_df.ffill().shift(lookback).iloc[-1]

    out = valued_positions.groupby("ticker", as_index=False).agg(
        quantity=("quantity", "sum"),
        market_value=("market_value", "sum"),
        weight=("weight", "sum"),
    )
    out["last"] = out["ticker"].map(latest)
    out["prev"] = out["ticker"].map(prev)
    out["ret_lb"] = out["last"] / out["prev"] - 1
    out["pnl_est"] = out["quantity"] * (out["last"] - out["prev"])
    return out.sort_values("pnl_est", ascending=False)


def compare_to_benchmark(nav: pd.Series, benchmark_prices: pd.Series) -> pd.DataFrame:
    if nav.empty or benchmark_prices.empty:
        return pd.DataFrame()

    bmk = benchmark_prices.reindex(nav.index).ffill().dropna()
    port = nav.reindex(bmk.index).dropna()
    bmk = bmk.reindex(port.index).dropna()
    port = port.reindex(bmk.index).dropna()

    if port.empty or bmk.empty:
        return pd.DataFrame()

    return pd.DataFrame(
        {
            "Portfolio": port / port.iloc[0],
            "Benchmark": bmk / bmk.iloc[0],
        }
    )


def build_signal_engine(price_df: pd.DataFrame, benchmark_ticker: str) -> pd.DataFrame:
    price_df = price_df.dropna(axis=1, how="all").copy()
    if price_df.empty:
        return pd.DataFrame()

    signal_rows = []
    benchmark_series = price_df[benchmark_ticker].dropna() if benchmark_ticker in price_df.columns else pd.Series(dtype=float)

    for ticker in price_df.columns:
        s = price_df[ticker].dropna()
        if len(s) < 80:
            continue

        ret_5d = s.pct_change(5).iloc[-1]
        ret_21d = s.pct_change(21).iloc[-1]
        ret_63d = s.pct_change(63).iloc[-1]

        sma20 = s.rolling(20).mean().iloc[-1]
        sma50 = s.rolling(50).mean().iloc[-1]
        sma200 = s.rolling(200).mean().iloc[-1] if len(s) >= 200 else np.nan
        rsi14 = rsi(s, 14).iloc[-1]
        z20 = zscore(s, 20).iloc[-1]
        vol20 = safe_pct_change(s).rolling(20).std().iloc[-1] * np.sqrt(252)
        vol63 = safe_pct_change(s).rolling(63).std().iloc[-1] * np.sqrt(252)

        prior_60_high = s.shift(1).rolling(60).max().iloc[-1]
        prior_60_low = s.shift(1).rolling(60).min().iloc[-1]
        breakout_up = bool(pd.notna(prior_60_high) and s.iloc[-1] >= prior_60_high)
        breakdown = bool(pd.notna(prior_60_low) and s.iloc[-1] <= prior_60_low)

        trend_points = 0
        trend_points += int(pd.notna(sma20) and s.iloc[-1] > sma20)
        trend_points += int(pd.notna(sma50) and s.iloc[-1] > sma50)
        trend_points += int(pd.notna(sma200) and s.iloc[-1] > sma200)
        trend_points += int(pd.notna(sma20) and pd.notna(sma50) and sma20 > sma50)
        trend_points += int(pd.notna(sma50) and pd.notna(sma200) and sma50 > sma200)
        trend_score = trend_points / 5

        mean_reversion_score = np.nan
        if pd.notna(z20):
            mean_reversion_score = 1 - min(abs(z20) / 3, 1)

        rel_strength_score = np.nan
        rel_strength_21d = np.nan
        if not benchmark_series.empty and ticker != benchmark_ticker:
            common = pd.concat([s, benchmark_series], axis=1, join="inner").dropna()
            if len(common) >= 22:
                asset_21d = common.iloc[:, 0].pct_change(21).iloc[-1]
                bench_21d = common.iloc[:, 1].pct_change(21).iloc[-1]
                rel_strength_21d = asset_21d - bench_21d
                rel_strength_score = np.clip((rel_strength_21d + 0.10) / 0.20, 0, 1)

        vol_regime = "High" if pd.notna(vol20) and pd.notna(vol63) and vol20 > vol63 * 1.2 else "Normal"
        if pd.notna(vol20) and pd.notna(vol63) and vol20 < vol63 * 0.85:
            vol_regime = "Compressed"

        breakout_score = 1.0 if breakout_up else (0.0 if breakdown else 0.5)
        momentum_score = np.nan
        if pd.notna(ret_21d) and pd.notna(ret_63d):
            momentum_score = np.clip(((ret_21d * 0.6 + ret_63d * 0.4) + 0.15) / 0.30, 0, 1)

        components = {
            "trend": trend_score,
            "momentum": momentum_score,
            "breakout": breakout_score,
            "mean_reversion": mean_reversion_score,
            "relative_strength": rel_strength_score if not pd.isna(rel_strength_score) else 0.5,
        }

        valid_components = [v for v in components.values() if pd.notna(v)]
        composite_score = float(np.mean(valid_components) * 100) if valid_components else np.nan

        if pd.notna(rsi14) and rsi14 >= 75:
            action = "Trim / Overbought"
        elif breakout_up and composite_score >= 65:
            action = "Add / Breakout"
        elif pd.notna(z20) and z20 <= -1.5 and trend_score >= 0.6:
            action = "Add on Weakness"
        elif breakdown or composite_score < 35:
            action = "Reduce / Review"
        else:
            action = "Hold / Watch"

        if composite_score >= 75:
            regime = "Strong Long"
        elif composite_score >= 60:
            regime = "Long"
        elif composite_score >= 40:
            regime = "Neutral"
        else:
            regime = "Weak"

        signal_rows.append(
            {
                "ticker": ticker,
                "last": s.iloc[-1],
                "ret_5d": ret_5d,
                "ret_21d": ret_21d,
                "ret_63d": ret_63d,
                "rsi14": rsi14,
                "zscore20": z20,
                "vol20": vol20,
                "trend_score": round(trend_score * 100, 1),
                "breakout_up": breakout_up,
                "breakdown": breakdown,
                "rel_strength_21d": rel_strength_21d,
                "vol_regime": vol_regime,
                "signal_score": round(composite_score, 1) if pd.notna(composite_score) else np.nan,
                "regime": regime,
                "signal": action,
            }
        )

    out = pd.DataFrame(signal_rows)
    if out.empty:
        return out
    return out.sort_values(["signal_score", "ret_21d"], ascending=[False, False]).reset_index(drop=True)


def build_position_intelligence(valued_positions: pd.DataFrame, prices: pd.DataFrame, signals: pd.DataFrame) -> pd.DataFrame:
    if valued_positions.empty:
        return pd.DataFrame()

    returns = prices.pct_change().dropna(how="all")
    port_weights = valued_positions.groupby("ticker", as_index=False)["weight"].sum()

    risk_rows = []
    for _, row in port_weights.iterrows():
        t = row["ticker"]
        w = row["weight"]
        s = returns[t].dropna() if t in returns.columns else pd.Series(dtype=float)
        ann_vol = s.std() * np.sqrt(252) if not s.empty else np.nan
        risk_rows.append(
            {
                "ticker": t,
                "asset_vol": ann_vol,
                "weight": w,
                "risk_contribution_proxy": (ann_vol * w) if pd.notna(ann_vol) else np.nan,
            }
        )
    risk_df = pd.DataFrame(risk_rows)

    agg = valued_positions.groupby(["ticker", "asset_class"], as_index=False).agg(
        quantity=("quantity", "sum"),
        market_value=("market_value", "sum"),
        weight=("weight", "sum"),
        cost_basis=("cost_basis", "mean"),
        last_price=("last_price", "mean"),
    )

    agg["pnl_pct_vs_cost"] = agg["last_price"] / agg["cost_basis"] - 1
    agg["pnl_dollar_vs_cost"] = (agg["last_price"] - agg["cost_basis"]) * agg["quantity"]

    merged = agg.merge(
        signals[["ticker", "signal_score", "signal", "regime", "rsi14", "zscore20"]],
        on="ticker",
        how="left",
    )
    merged = merged.merge(
        risk_df[["ticker", "asset_vol", "risk_contribution_proxy"]],
        on="ticker",
        how="left",
    )

    merged["stop_level"] = np.where(
        merged["last_price"].notna(),
        merged["last_price"] * np.where(merged["signal_score"] >= 70, 0.92, np.where(merged["signal_score"] >= 50, 0.90, 0.88)),
        np.nan,
    )
    merged["trim_level"] = merged["last_price"] * np.where(merged["rsi14"] >= 70, 1.00, 1.08)
    merged["add_zone_low"] = merged["last_price"] * np.where(merged["signal_score"] >= 70, 0.97, 0.94)
    merged["add_zone_high"] = merged["last_price"] * np.where(merged["signal_score"] >= 70, 1.00, 0.98)
    merged["target_low"] = merged["last_price"] * np.where(merged["signal_score"] >= 70, 1.08, 1.04)
    merged["target_high"] = merged["last_price"] * np.where(merged["signal_score"] >= 70, 1.15, 1.08)

    merged["conviction"] = pd.cut(
        merged["signal_score"],
        bins=[-np.inf, 35, 55, 75, np.inf],
        labels=["Low", "Medium", "High", "Very High"],
    )

    merged = merged.sort_values(["signal_score", "risk_contribution_proxy"], ascending=[False, False]).reset_index(drop=True)
    return merged


def build_alerts(position_intel: pd.DataFrame) -> pd.DataFrame:
    if position_intel.empty:
        return pd.DataFrame()

    alerts = []
    for _, row in position_intel.iterrows():
        if pd.notna(row.get("rsi14")) and row["rsi14"] >= 75:
            alerts.append({"ticker": row["ticker"], "priority": "High", "alert": "RSI overbought", "detail": "Consider trim review"})
        if pd.notna(row.get("zscore20")) and row["zscore20"] <= -1.5 and pd.notna(row.get("signal_score")) and row["signal_score"] >= 55:
            alerts.append({"ticker": row["ticker"], "priority": "Medium", "alert": "Mean reversion setup", "detail": "Weakness into acceptable trend"})
        if pd.notna(row.get("signal_score")) and row["signal_score"] < 35:
            alerts.append({"ticker": row["ticker"], "priority": "High", "alert": "Weak composite score", "detail": "Review thesis / risk"})
        if row.get("signal") == "Add / Breakout":
            alerts.append({"ticker": row["ticker"], "priority": "Medium", "alert": "Breakout detected", "detail": "Momentum continuation setup"})

    out = pd.DataFrame(alerts)
    if out.empty:
        return out

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    out["priority_rank"] = out["priority"].map(priority_rank).fillna(9)
    return out.sort_values(["priority_rank", "ticker"]).drop(columns="priority_rank").reset_index(drop=True)


def drilldown_chart(series: pd.Series, ticker: str) -> go.Figure:
    chart_df = pd.DataFrame(
        {
            "price": series,
            "sma20": series.rolling(20).mean(),
            "sma50": series.rolling(50).mean(),
            "sma200": series.rolling(200).mean(),
        }
    ).dropna(how="all")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["price"], name="Price"))
    fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["sma20"], name="SMA 20"))
    fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["sma50"], name="SMA 50"))
    fig.add_trace(go.Scatter(x=chart_df.index, y=chart_df["sma200"], name="SMA 200"))
    fig.update_layout(height=460, title=f"{ticker} Price + Trend")
    return fig


def demo_positions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "SPY", "TLT"],
            "quantity": [100, 35, 20, 15, 18, 25, 30],
            "cost_basis": [175, 380, 100, 155, 420, 500, 92],
            "asset_class": ["Equity", "Equity", "Equity", "Equity", "Equity", "ETF", "Bond ETF"],
        }
    )


st.title("Portfolio Signal Terminal")
st.caption("PortfolioVisualizer analytics + Bloomberg-style monitor + signal scoring")

with st.sidebar:
    st.header("Settings")
    benchmark = st.text_input("Benchmark ticker", value="SPY").upper().strip()
    lookback_period = st.selectbox("History", ["6mo", "1y", "2y", "5y"], index=2)
    rf_rate = st.number_input("Risk-free rate", min_value=0.0, max_value=0.15, value=0.03, step=0.005)
    assumed_capital = st.number_input("Assumed portfolio capital for weight-only files", min_value=1000.0, value=100000.0, step=5000.0)
    uploaded = st.file_uploader("Upload positions CSV", type=["csv"])

    st.markdown("### Supported CSV styles")
    st.code("ticker,quantity,cost_basis,asset_class", language="text")
    st.code("ticker,weight,asset_class", language="text")

try:
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        positions = infer_columns(raw)
        st.success("Portfolio loaded.")
    else:
        positions = demo_positions()
        st.info("No CSV uploaded yet. Showing demo portfolio.")
except Exception as e:
    st.error(f"Could not read the CSV: {e}")
    st.stop()

tickers = sorted(positions["ticker"].dropna().unique().tolist())
tickers_for_prices = sorted(set(tickers + ([benchmark] if benchmark else [])))

prices = load_prices(tickers_for_prices, period=lookback_period)
if prices.empty:
    st.error("No price data could be loaded for the symbols in the file.")
    st.stop()

portfolio_prices = prices[[c for c in tickers if c in prices.columns]].copy()
if portfolio_prices.empty:
    st.error("None of the portfolio tickers returned price history.")
    st.stop()

snapshot = load_snapshot([c for c in tickers if c in portfolio_prices.columns])
valued_positions = build_position_values(portfolio_prices, positions, assumed_capital)
nav = portfolio_nav(portfolio_prices, valued_positions)
signals = build_signal_engine(prices, benchmark)
signals_portfolio = signals[signals["ticker"].isin(valued_positions["ticker"])].copy()
position_intel = build_position_intelligence(valued_positions, portfolio_prices, signals_portfolio)
alerts = build_alerts(position_intel)
exposure = exposure_table(valued_positions)
contributors = top_contributors(portfolio_prices, valued_positions, lookback=21)

benchmark_prices = prices[benchmark].dropna() if benchmark in prices.columns else pd.Series(dtype=float)
comparison = compare_to_benchmark(nav, benchmark_prices)

latest_port_value = valued_positions["market_value"].sum()
weighted_cost = (valued_positions["quantity"] * valued_positions["cost_basis"]).sum()
unrealized = latest_port_value - weighted_cost if pd.notna(weighted_cost) else np.nan
port_rets = nav.pct_change().dropna()

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Portfolio Value", f"${latest_port_value:,.0f}")
m2.metric("Unrealized P/L", "N/A" if pd.isna(unrealized) else f"${unrealized:,.0f}")
m3.metric("Ann. Return", "N/A" if port_rets.empty else f"{annualized_return(port_rets):.1%}")
m4.metric("Ann. Vol", "N/A" if port_rets.empty else f"{annualized_vol(port_rets):.1%}")
m5.metric("Sharpe", "N/A" if port_rets.empty else f"{sharpe_ratio(port_rets, rf_rate):.2f}")
m6.metric("Max DD", "N/A" if nav.empty else f"{max_drawdown(nav):.1%}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Terminal", "Signals", "Position Intel", "Risk", "Drilldown"]
)

with tab1:
    left, right = st.columns([1.7, 1])

    with left:
        st.subheader("Portfolio vs Benchmark")
        if not comparison.empty:
            comp_long = comparison.reset_index().rename(columns={"index": "Date"}).melt(id_vars="Date", var_name="Series", value_name="Indexed")
            fig = px.line(comp_long, x="Date", y="Indexed", color="Series")
            fig.update_layout(height=390)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Benchmark comparison unavailable.")

        st.subheader("Live Position Board")
        board = valued_positions.groupby(["ticker", "asset_class"], as_index=False).agg(
            quantity=("quantity", "sum"),
            market_value=("market_value", "sum"),
            weight=("weight", "sum"),
            cost_basis=("cost_basis", "mean"),
            last_price=("last_price", "mean"),
        )
        board = board.merge(snapshot, on="ticker", how="left", suffixes=("", "_snap"))
        if "last_price_snap" in board.columns:
            board["last_price"] = board["last_price"].fillna(board["last_price_snap"])
            board = board.drop(columns=["last_price_snap"])
        board = board.merge(signals_portfolio[["ticker", "signal_score", "signal", "regime"]], on="ticker", how="left")
        if "last_price" not in board.columns:
            board["last_price"] = np.nan
        board["distance_from_cost"] = board["last_price"] / board["cost_basis"] - 1
        board = board.sort_values(["signal_score", "market_value"], ascending=[False, False])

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
                    "signal_score",
                    "regime",
                    "signal",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with right:
        st.subheader("Alerts")
        if alerts.empty:
            st.success("No active alerts.")
        else:
            st.dataframe(alerts, use_container_width=True, hide_index=True)

        st.subheader("Exposure")
        fig2 = px.pie(exposure, names="asset_class", values="market_value", hole=0.5)
        fig2.update_layout(height=300)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Signal Heatmap")
        heat = signals_portfolio[["ticker", "signal_score", "trend_score", "ret_21d"]].copy()
        if not heat.empty:
            heat["ret_21d"] = heat["ret_21d"] * 100
            fig_heat = px.bar(heat.sort_values("signal_score", ascending=False), x="ticker", y="signal_score", hover_data=["trend_score", "ret_21d"])
            fig_heat.update_layout(height=280)
            st.plotly_chart(fig_heat, use_container_width=True)

with tab2:
    st.subheader("Signal Engine")
    if signals_portfolio.empty:
        st.warning("Not enough history to calculate signals.")
    else:
        regime_filter = st.multiselect(
            "Filter regime",
            options=sorted(signals_portfolio["regime"].dropna().unique().tolist()),
            default=sorted(signals_portfolio["regime"].dropna().unique().tolist()),
        )
        signal_filter = st.multiselect(
            "Filter signal",
            options=sorted(signals_portfolio["signal"].dropna().unique().tolist()),
            default=sorted(signals_portfolio["signal"].dropna().unique().tolist()),
        )

        filtered = signals_portfolio[
            signals_portfolio["regime"].isin(regime_filter) &
            signals_portfolio["signal"].isin(signal_filter)
        ].copy()

        st.dataframe(filtered, use_container_width=True, hide_index=True)

        st.subheader("Highest Score Names")
        top_names = filtered.nlargest(min(10, len(filtered)), "signal_score")[["ticker", "signal_score", "signal", "regime", "ret_21d", "rel_strength_21d", "rsi14"]]
        st.dataframe(top_names, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Position Intelligence")
    if position_intel.empty:
        st.warning("Position intelligence unavailable.")
    else:
        st.dataframe(
            position_intel[
                [
                    "ticker",
                    "asset_class",
                    "weight",
                    "market_value",
                    "pnl_pct_vs_cost",
                    "signal_score",
                    "conviction",
                    "stop_level",
                    "add_zone_low",
                    "add_zone_high",
                    "trim_level",
                    "target_low",
                    "target_high",
                    "risk_contribution_proxy",
                    "signal",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            top_up = contributors.head(10).copy()
            fig3 = px.bar(top_up, x="ticker", y="pnl_est", title="Top 21D Estimated Contributors")
            fig3.update_layout(height=360)
            st.plotly_chart(fig3, use_container_width=True)
        with c2:
            top_down = contributors.sort_values("pnl_est", ascending=True).head(10).copy()
            fig4 = px.bar(top_down, x="ticker", y="pnl_est", title="Bottom 21D Estimated Contributors")
            fig4.update_layout(height=360)
            st.plotly_chart(fig4, use_container_width=True)

with tab4:
    st.subheader("Risk Dashboard")
    returns = portfolio_prices.pct_change().dropna(how="all")

    if len(returns.columns) > 1:
        corr = returns.corr()
        fig5 = px.imshow(corr, aspect="auto", title="Correlation Matrix")
        fig5.update_layout(height=520)
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("Need more than one holding for a correlation matrix.")

    if not nav.empty:
        drawdown = nav / nav.cummax() - 1
        dd_df = drawdown.reset_index()
        dd_df.columns = ["Date", "Drawdown"]
        fig6 = px.line(dd_df, x="Date", y="Drawdown", title="Portfolio Drawdown")
        fig6.update_layout(height=320)
        st.plotly_chart(fig6, use_container_width=True)

with tab5:
    st.subheader("Position Drilldown")
    available_tickers = valued_positions["ticker"].dropna().unique().tolist()
    selected = st.selectbox("Select ticker", available_tickers)

    series = portfolio_prices[selected].dropna()
    st.plotly_chart(drilldown_chart(series, selected), use_container_width=True)

    rsi_series = rsi(series).dropna()
    if not rsi_series.empty:
        rsi_df = rsi_series.reset_index()
        rsi_df.columns = ["Date", "RSI"]
        fig7 = px.line(rsi_df, x="Date", y="RSI", title=f"{selected} RSI (14)")
        fig7.add_hline(y=70)
        fig7.add_hline(y=30)
        fig7.update_layout(height=280)
        st.plotly_chart(fig7, use_container_width=True)

    current_read = position_intel[position_intel["ticker"] == selected]
    if not current_read.empty:
        st.write(current_read.iloc[0][[
            "ticker",
            "weight",
            "market_value",
            "pnl_pct_vs_cost",
            "signal_score",
            "conviction",
            "signal",
            "regime",
            "stop_level",
            "add_zone_low",
            "add_zone_high",
            "trim_level",
            "target_low",
            "target_high",
            "risk_contribution_proxy",
        ]])

st.markdown("---")
st.subheader("Export")
if not signals_portfolio.empty:
    st.download_button(
        "Download signals CSV",
        data=signals_portfolio.to_csv(index=False).encode("utf-8"),
        file_name="portfolio_signals.csv",
        mime="text/csv",
    )

if not position_intel.empty:
    st.download_button(
        "Download position intelligence CSV",
        data=position_intel.to_csv(index=False).encode("utf-8"),
        file_name="portfolio_position_intelligence.csv",
        mime="text/csv",
    )

st.caption("Upload your portfolio, review signal score / alerts / risk, and use the drilldown tab to inspect each name.")
