import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

from eri_core import (
    ERIEngine, ERIState, DEFAULT_PARAMS, train_ls_coefficients
)

# ============================================================
# CÁC HÀM GIỐNG HỆT test_two_legs.py
# ============================================================
def load_data_with_index(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    ts_candidates = ["timestamp", "time", "date", "datetime", "open_time"]
    ts_col = None
    for cand in ts_candidates:
        if cand in df.columns:
            ts_col = cand
            break
    if ts_col is None:
        df['timestamp'] = pd.date_range(start='2000-01-01', periods=len(df), freq='5min')
        ts_col = 'timestamp'
    df[ts_col] = pd.to_datetime(df[ts_col], unit='ms', errors='coerce')
    if df[ts_col].isna().all():
        df[ts_col] = pd.date_range(start='2000-01-01', periods=len(df), freq='5min')
    df.set_index(ts_col, inplace=True)
    df.sort_index(inplace=True)
    col_map = {}
    for target in ["open", "high", "low", "close"]:
        candidates = [target, target[0], f"{target}_price"]
        found = next((c for c in candidates if c in df.columns), None)
        if found:
            col_map[target] = found
    if col_map:
        df = df.rename(columns={v: k for k, v in col_map.items()})
    required = ["open", "high", "low", "close"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    df = df[required].copy()
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df[df["close"] > 0].copy()
    df['bar_idx'] = np.arange(len(df))
    return df

def compute_entry_signals(df, fast=12, slow=48):
    fast_ma = df["close"].rolling(fast).mean()
    slow_ma = df["close"].rolling(slow).mean()
    signal = pd.Series(0, index=df.index)
    signal[fast_ma > slow_ma] = 1
    signal[fast_ma < slow_ma] = -1
    entry = signal.diff().fillna(0)
    return entry, signal

def calibrate_cusum(engine, df):
    trade_temp = ERIState()
    log_liks = []
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    opens = df["open"].values
    for n in range(1, len(df)):
        O, H, L, C = opens[n], highs[n], lows[n], closes[n]
        C_prev = closes[n-1]
        res = engine.step(O, H, L, C, C_prev, trade_temp, q=0)
        log_liks.append(res["log_lik"])
    cusum_vals = []
    for i in range(len(log_liks)):
        subset = log_liks[:i+1]
        l50 = np.mean(subset[-50:]) if len(subset) >= 50 else np.mean(subset)
        l500 = np.mean(subset[-500:]) if len(subset) >= 500 else np.mean(subset)
        cusum_vals.append(l50 - l500)
    engine.cusum.calibrate_tau(cusum_vals)
    return engine.cusum.tau

def run_backtest_leg(csv_path, train_bars, test_offset, max_trades, n_paths):
    """Chạy leg đầu tiên, trả về (df_result, trades_df, tau)"""
    df_full = load_data_with_index(csv_path)
    total_bars = len(df_full)
    # Điều chỉnh offset nếu cần
    if test_offset + train_bars > total_bars:
        test_offset = max(1000, total_bars // 3)
        train_bars = min(train_bars, test_offset)
    train_start = test_offset - train_bars
    if train_start < 0:
        train_start = 0
        train_bars = test_offset
    df_train = df_full.iloc[train_start:test_offset].copy()
    df_test = df_full.iloc[test_offset:].copy()
    
    p = DEFAULT_PARAMS.copy()
    # Huấn luyện LS
    betas = train_ls_coefficients(
        p=p, N_paths=n_paths, T_bars=min(len(df_train), 2000),
        K_substeps=20, verbose=False, symmetric_q=True
    )
    engine = ERIEngine(p)
    engine.reset()
    engine.load_betas(betas)
    tau = calibrate_cusum(engine, df_train)
    engine.cusum.tau = tau
    
    entry_signal, _ = compute_entry_signals(df_test)
    trade = ERIState()
    records = []
    trades = []
    current_trade = {}
    trade_count = 0
    for n in range(1, len(df_test)):
        O, H, L, C = df_test['open'].iloc[n], df_test['high'].iloc[n], df_test['low'].iloc[n], df_test['close'].iloc[n]
        C_prev = df_test['close'].iloc[n-1]
        if not trade.open:
            res = engine.step(O, H, L, C, C_prev, trade, q=0)
        else:
            res = engine.step(O, H, L, C, C_prev, trade, q=trade.q)
        
        # Entry
        if not trade.open and not res["halt"]:
            e = entry_signal.iloc[n]
            if e != 0:
                trade.open_trade(C, q=int(e))
                current_trade = {
                    "entry_time": df_test.index[n],
                    "entry_price": C,
                    "q": int(e),
                    "entry_bar": df_test['bar_idx'].iloc[n]
                }
        
        # Exit
        if trade.open and res["exit_signal"]:
            pnl = trade.Pi
            c0 = p["c0_ticks"] * p["tick_size"] * p["position_size"]
            current_trade.update({
                "exit_time": df_test.index[n],
                "exit_price": C,
                "pnl": pnl - c0,
                "duration_bars": df_test['bar_idx'].iloc[n] - current_trade["entry_bar"],
                "exit_reason": "ERI",
                "peak_pnl": trade.M,
                "final_ERI": res["ERI_n"],
            })
            trades.append(current_trade)
            trade.close_trade()
            trade_count += 1
            current_trade = {}
            if trade_count >= max_trades:
                # Ghi bar hiện tại (có exit) và dừng
                records.append({
                    "time": df_test.index[n],
                    "close": C,
                    "X_hat": res["X_hat"],
                    "Y_hat": res["Y_hat"],
                    "pi1": res["pi1"],
                    "ERI": res["ERI_n"],
                    "Lambda": res["Lambda_n"],
                    "C": res["C_n"],
                    "giveback": res["g_n"],
                    "z_sigma": res["z_sigma"],
                    "a_star": res["a_star"],
                    "in_trade": False,
                    "exit_signal": True
                })
                break
        # Ghi bar nếu chưa dừng
        records.append({
            "time": df_test.index[n],
            "close": C,
            "X_hat": res["X_hat"],
            "Y_hat": res["Y_hat"],
            "pi1": res["pi1"],
            "ERI": res["ERI_n"],
            "Lambda": res["Lambda_n"],
            "C": res["C_n"],
            "giveback": res["g_n"],
            "z_sigma": res["z_sigma"],
            "a_star": res["a_star"],
            "in_trade": trade.open,
            "exit_signal": False
        })
    
    # Nếu kết thúc vòng lặp mà vẫn còn trade mở (chưa đủ max_trades)
    if trade.open and current_trade:
        pnl = trade.Pi
        c0 = p["c0_ticks"] * p["tick_size"] * p["position_size"]
        current_trade.update({
            "exit_time": df_test.index[-1],
            "exit_price": df_test['close'].iloc[-1],
            "pnl": pnl - c0,
            "duration_bars": df_test['bar_idx'].iloc[-1] - current_trade["entry_bar"],
            "exit_reason": "EOD",
            "peak_pnl": trade.M,
            "final_ERI": 0.0,
        })
        trades.append(current_trade)
    
    df_result = pd.DataFrame(records).set_index("time")
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    return df_result, trades_df, tau

def compute_metrics(trades_df):
    if trades_df.empty:
        return {}
    pnls = trades_df['pnl'].values
    n = len(pnls)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    total_pnl = pnls.sum()
    win_rate = len(wins) / n if n > 0 else 0
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = losses.mean() if len(losses) > 0 else 0
    profit_factor = abs(wins.sum() / losses.sum()) if losses.sum() != 0 else np.inf
    cum_pnl = pnls.cumsum()
    # Sử dụng np.maximum.accumulate thay vì cummax()
    peak = np.maximum.accumulate(cum_pnl)
    dd = peak - cum_pnl
    max_dd = dd.max() if len(dd) > 0 else 0
    # Sharpe (trade-based)
    if len(pnls) > 1:
        sharpe = pnls.mean() / (pnls.std() + 1e-8) * np.sqrt(n)
    else:
        sharpe = 0
    # Sortino
    neg = pnls[pnls < 0]
    downside_std = neg.std() if len(neg) > 0 else 1e-8
    sortino = pnls.mean() / downside_std * np.sqrt(n) if downside_std > 0 else 0
    return {
        "n_trades": n,
        "total_pnl": total_pnl,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "sortino": sortino,
    }

# ============================================================
# DASHBOARD STREAMLIT
# ============================================================
st.set_page_config(page_title="ERI v3.6 - Full Backtest Dashboard", layout="wide")
st.title("📊 ERI v3.6 - Phân tích hiệu suất & Replay giao dịch")
st.markdown("**Chạy backtest leg đầu tiên (giống `test_two_legs.py`), hiển thị chi tiết các lệnh, chỉ số Sharpe, Drawdown, đường cong vốn.**")

with st.sidebar:
    st.header("⚙️ Cấu hình")
    csv_path = st.text_input("Đường dẫn file CSV", value="data/BTC_5m.csv")
    train_bars = st.number_input("Số bar huấn luyện", min_value=50, value=200, step=50)
    test_offset = st.number_input("Bar bắt đầu test", min_value=500, value=6000, step=100)
    max_trades = st.number_input("Số trade tối đa", min_value=1, value=5, step=1)
    n_paths = st.number_input("Số đường Monte Carlo (paths)", min_value=50, value=200, step=50)
    if st.button("🚀 Chạy backtest", type="primary"):
        if not os.path.exists(csv_path):
            st.error("File không tồn tại!")
        else:
            with st.spinner("Đang chạy backtest (có thể mất 1-2 phút)..."):
                df_result, trades_df, tau = run_backtest_leg(
                    csv_path, train_bars, test_offset, max_trades, n_paths
                )
                st.session_state['df_result'] = df_result
                st.session_state['trades_df'] = trades_df
                st.session_state['tau'] = tau
                st.success(f"✅ Hoàn tất! {len(trades_df)} trades, tổng PnL = {trades_df['pnl'].sum():.2f}")
                st.info(f"CUSUM tau = {tau:.4f}")

if 'df_result' in st.session_state:
    df_result = st.session_state['df_result']
    trades_df = st.session_state['trades_df']
    tau = st.session_state['tau']
    
    # Metrics tổng hợp
    metrics = compute_metrics(trades_df)
    st.subheader("📈 Tổng quan hiệu suất")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Số trade", metrics.get('n_trades', 0))
    col2.metric("Tổng PnL", f"{metrics.get('total_pnl', 0):.2f}")
    col3.metric("Win rate", f"{metrics.get('win_rate', 0)*100:.1f}%")
    col4.metric("Max Drawdown", f"{metrics.get('max_drawdown', 0):.2f}")
    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Sharpe (trade-based)", f"{metrics.get('sharpe', 0):.2f}")
    col6.metric("Sortino", f"{metrics.get('sortino', 0):.2f}")
    col7.metric("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}")
    col8.metric("CUSUM tau", f"{tau:.4f}")
    
    # Bảng trades chi tiết
    st.subheader("📋 Chi tiết các lệnh (Entry → Exit)")
    if not trades_df.empty:
        display = trades_df.copy()
        display['q'] = display['q'].map({1: 'LONG', -1: 'SHORT'})
        display['pnl'] = display['pnl'].round(2)
        display['duration_bars'] = display['duration_bars'].astype(int)
        st.dataframe(display[['entry_time', 'entry_price', 'q', 'exit_time', 'exit_price', 'pnl', 'duration_bars', 'exit_reason']],
                     use_container_width=True)
    else:
        st.info("Không có lệnh nào được thực hiện.")
    
    # Đường cong vốn
    if not trades_df.empty:
        st.subheader("💰 Đường cong vốn (Equity Curve)")
        trades_sorted = trades_df.sort_values('exit_time')
        trades_sorted['cum_pnl'] = trades_sorted['pnl'].cumsum()
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=trades_sorted['exit_time'], y=trades_sorted['cum_pnl'],
                                    mode='lines+markers', name='Cumulative PnL',
                                    line=dict(color='green'), marker=dict(size=6)))
        fig_eq.update_layout(xaxis_title="Thời gian", yaxis_title="PnL tích lũy")
        st.plotly_chart(fig_eq, use_container_width=True)
    
    # Replay biểu đồ
    st.subheader("🎞️ Replay lịch sử (kéo thanh trượt để xem từng bar)")
    max_idx = len(df_result) - 1
    bar_idx = st.slider("Bar (thời gian)", 0, max_idx, 0, key="slider")
    cur = df_result.iloc[bar_idx]
    
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Giá đóng cửa", f"{cur['close']:.2f}")
    col_b.metric("Alpha ước lượng (X_hat)", f"{cur['X_hat']:.5f}")
    col_c.metric("ERI (chỉ số thoát)", f"{cur['ERI']:.4f}", 
                 delta="Âm → đóng lệnh" if cur['ERI']<=0 else "Dương → giữ")
    
    # Biểu đồ đa tầng
    df_plot = df_result.iloc[:bar_idx+1].copy().reset_index()
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=("Giá & điểm đóng lệnh", "Alpha (X_hat)", "ERI"))
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['close'], name="Price", line=dict(color='blue')), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['X_hat'], name="X_hat", line=dict(color='red')), row=2, col=1)
    fig.add_trace(go.Scatter(x=df_plot['time'], y=df_plot['ERI'], name="ERI", line=dict(color='green')), row=3, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)
    # Đánh dấu exit
    exit_points = df_result[df_result['exit_signal']]
    if not exit_points.empty:
        fig.add_trace(go.Scatter(x=exit_points.index, y=exit_points['close'], mode='markers',
                                 marker=dict(color='red', size=12, symbol='x'),
                                 name="Exit"), row=1, col=1)
    fig.update_layout(height=800, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)
    
else:
    st.info("👈 Hãy nhập cấu hình ở thanh bên trái và nhấn 'Chạy backtest' để bắt đầu.")