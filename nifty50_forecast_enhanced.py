import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD & PREPARE DATA
# ─────────────────────────────────────────────
def prepare_data(file_path):
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'], format='%d %b %Y')
    df = df.sort_values('Date').reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def create_features(df):
    data = df.copy()
    for i in range(1, 8):
        data[f'lag_{i}'] = data['Close'].shift(i)

    data['sma_5']      = data['Close'].rolling(window=5).mean()
    data['sma_20']     = data['Close'].rolling(window=20).mean()
    data['sma_50']     = data['Close'].rolling(window=50).mean()
    data['ema_12']     = data['Close'].ewm(span=12, adjust=False).mean()
    data['ema_26']     = data['Close'].ewm(span=26, adjust=False).mean()
    data['macd']       = data['ema_12'] - data['ema_26']
    data['daily_range']= data['High'] - data['Low']

    # RSI (14-period)
    delta = data['Close'].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    data['rsi'] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    data['bb_mid']   = data['Close'].rolling(20).mean()
    data['bb_std']   = data['Close'].rolling(20).std()
    data['bb_upper'] = data['bb_mid'] + 2 * data['bb_std']
    data['bb_lower'] = data['bb_mid'] - 2 * data['bb_std']
    data['bb_width'] = data['bb_upper'] - data['bb_lower']

    # Volume ratio (if Volume column exists)
    if 'Volume' in data.columns:
        data['vol_ratio'] = data['Volume'] / data['Volume'].rolling(20).mean()

    return data


# ─────────────────────────────────────────────
# 3. SIGNAL GENERATION
# ─────────────────────────────────────────────
def generate_signals(data):
    """
    Rule-based signals combining: SMA crossover, RSI, MACD, Bollinger Band
    Signal: +1 = BUY, -1 = SELL, 0 = HOLD
    """
    df = data.copy()
    signals = pd.Series(0, index=df.index)

    bullish = pd.Series(0, index=df.index)
    bearish = pd.Series(0, index=df.index)

    # --- SMA Crossover ---
    bullish += ((df['sma_5'] > df['sma_20']) & (df['sma_5'].shift(1) <= df['sma_20'].shift(1))).astype(int)
    bearish += ((df['sma_5'] < df['sma_20']) & (df['sma_5'].shift(1) >= df['sma_20'].shift(1))).astype(int)

    # --- RSI ---
    bullish += (df['rsi'] < 35).astype(int)    # oversold → buy
    bearish += (df['rsi'] > 65).astype(int)    # overbought → sell

    # --- MACD cross zero ---
    bullish += ((df['macd'] > 0) & (df['macd'].shift(1) <= 0)).astype(int)
    bearish += ((df['macd'] < 0) & (df['macd'].shift(1) >= 0)).astype(int)

    # --- Bollinger Band squeeze ---
    bullish += (df['Close'] < df['bb_lower']).astype(int)   # price below lower band
    bearish += (df['Close'] > df['bb_upper']).astype(int)   # price above upper band

    # Combine: net score ≥ 2 triggers a directional signal
    signals[bullish >= 2] =  1
    signals[bearish >= 2] = -1

    df['signal']       = signals
    df['signal_label'] = signals.map({1: 'BUY', -1: 'SELL', 0: 'HOLD'})
    return df


# ─────────────────────────────────────────────
# 4. BACKTESTING ENGINE
# ─────────────────────────────────────────────
def backtest(df, initial_capital=100000):
    """
    Simple long-only strategy: enter on BUY, exit on SELL.
    Returns trade log + equity curve.
    """
    capital      = initial_capital
    position     = 0        # units held
    entry_price  = 0.0
    entry_date   = None
    trades       = []
    equity       = []

    for i, row in df.iterrows():
        price  = row['Close']
        signal = row['signal']
        date   = row['Date']

        if signal == 1 and position == 0:          # BUY
            position    = capital / price
            entry_price = price
            entry_date  = date
            capital     = 0

        elif signal == -1 and position > 0:        # SELL
            capital    = position * price
            pnl        = (price - entry_price) * position
            pct_return = (price - entry_price) / entry_price * 100
            trades.append({
                'Entry Date'  : entry_date,
                'Exit Date'   : date,
                'Entry Price' : round(entry_price, 2),
                'Exit Price'  : round(price, 2),
                'PnL (₹)'    : round(pnl, 2),
                'Return (%)'  : round(pct_return, 2),
                'Result'      : 'WIN' if pnl > 0 else 'LOSS'
            })
            position    = 0
            entry_price = 0.0

        # Mark-to-market equity
        mtm = capital + position * price
        equity.append({'Date': date, 'Equity': mtm})

    # Close any open position at last price
    if position > 0:
        last_price = df['Close'].iloc[-1]
        capital    = position * last_price
        pnl        = (last_price - entry_price) * position
        pct_return = (last_price - entry_price) / entry_price * 100
        trades.append({
            'Entry Date'  : entry_date,
            'Exit Date'   : df['Date'].iloc[-1],
            'Entry Price' : round(entry_price, 2),
            'Exit Price'  : round(last_price, 2),
            'PnL (₹)'    : round(pnl, 2),
            'Return (%)'  : round(pct_return, 2),
            'Result'      : 'WIN' if pnl > 0 else 'LOSS'
        })
        position = 0
        equity[-1]['Equity'] = capital

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity).set_index('Date')
    return trades_df, equity_df


# ─────────────────────────────────────────────
# 5. ACCURACY METRICS
# ─────────────────────────────────────────────
def compute_accuracy_metrics(trades_df, equity_df, df, model_preds, y_true, initial_capital=100000):
    metrics = {}

    # ── Trade-level metrics ──────────────────
    if not trades_df.empty:
        metrics['Total Trades']      = len(trades_df)
        wins                         = trades_df[trades_df['Result'] == 'WIN']
        losses                       = trades_df[trades_df['Result'] == 'LOSS']
        metrics['Win Rate (%)']      = round(len(wins) / len(trades_df) * 100, 2)
        metrics['Avg Win (₹)']      = round(wins['PnL (₹)'].mean(), 2) if not wins.empty else 0
        metrics['Avg Loss (₹)']     = round(losses['PnL (₹)'].mean(), 2) if not losses.empty else 0
        metrics['Profit Factor']     = round(abs(wins['PnL (₹)'].sum() / losses['PnL (₹)'].sum()), 2) if not losses.empty else float('inf')
        metrics['Total PnL (₹)']    = round(trades_df['PnL (₹)'].sum(), 2)
        metrics['Best Trade (₹)']   = round(trades_df['PnL (₹)'].max(), 2)
        metrics['Worst Trade (₹)']  = round(trades_df['PnL (₹)'].min(), 2)

    # ── Equity / Portfolio metrics ───────────
    if not equity_df.empty:
        final_equity                   = equity_df['Equity'].iloc[-1]
        metrics['Final Portfolio (₹)'] = round(final_equity, 2)
        metrics['Total Return (%)']    = round((final_equity - initial_capital) / initial_capital * 100, 2)

        # Max Drawdown
        rolling_max                   = equity_df['Equity'].cummax()
        drawdown                      = (equity_df['Equity'] - rolling_max) / rolling_max * 100
        metrics['Max Drawdown (%)']   = round(drawdown.min(), 2)

        # Sharpe Ratio (annualised, assuming 252 trading days)
        daily_returns                 = equity_df['Equity'].pct_change().dropna()
        if daily_returns.std() > 0:
            sharpe                    = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
            metrics['Sharpe Ratio']   = round(sharpe, 3)
        else:
            metrics['Sharpe Ratio']   = 0.0

        # Calmar Ratio
        ann_return = metrics['Total Return (%)']
        if metrics['Max Drawdown (%)'] != 0:
            metrics['Calmar Ratio']   = round(ann_return / abs(metrics['Max Drawdown (%)']), 3)

    # ── ML Model directional accuracy ────────
    if len(model_preds) > 0 and len(y_true) > 0:
        y_true_arr  = np.array(y_true)
        y_pred_arr  = np.array(model_preds)

        # For 1-step-ahead (first target column)
        yt1 = y_true_arr[:, 0]
        yp1 = y_pred_arr[:, 0]
        close_prices = df['Close'].values[:len(yt1)]

        mae  = mean_absolute_error(yt1, yp1)
        rmse = np.sqrt(mean_squared_error(yt1, yp1))
        mape = np.mean(np.abs((yt1 - yp1) / yt1)) * 100

        # Directional accuracy
        actual_dir    = np.sign(yt1 - close_prices)
        predicted_dir = np.sign(yp1 - close_prices)
        dir_acc       = np.mean(actual_dir == predicted_dir) * 100

        metrics['MAE (₹)']               = round(mae, 2)
        metrics['RMSE (₹)']              = round(rmse, 2)
        metrics['MAPE (%)']              = round(mape, 2)
        metrics['Directional Accuracy (%)'] = round(dir_acc, 2)

    return metrics


# ─────────────────────────────────────────────
# 6. MAIN PIPELINE
# ─────────────────────────────────────────────
def run_forecast(file_path, initial_capital=100000):
    # ── Load & feature-engineer ──────────────
    df         = prepare_data(file_path)
    data_feat  = create_features(df)
    data_sig   = generate_signals(data_feat)

    # ── Prepare targets (5-day horizon) ──────
    horizon    = 5
    data_clean = data_sig.copy()
    for i in range(1, horizon + 1):
        data_clean[f'target_{i}'] = data_clean['Close'].shift(-i)

    train_df   = data_clean.dropna()

    feature_cols = (
        [f'lag_{i}' for i in range(1, 8)]
        + ['sma_5', 'sma_20', 'sma_50', 'ema_12', 'ema_26',
           'macd', 'rsi', 'bb_width', 'daily_range',
           'Open', 'High', 'Low', 'Close']
    )
    # Keep only columns that exist
    feature_cols = [c for c in feature_cols if c in train_df.columns]

    X = train_df[feature_cols]
    y = train_df[[f'target_{i}' for i in range(1, horizon + 1)]]

    # ── Hyperparameter tuning ─────────────────
    param_grid = {
        'estimator__n_estimators'  : [100, 200],
        'estimator__max_depth'     : [10, 20],
        'estimator__min_samples_split': [2, 5]
    }
    tscv        = TimeSeriesSplit(n_splits=3)
    rf          = MultiOutputRegressor(RandomForestRegressor(random_state=42))
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=tscv, n_jobs=-1)

    print("\n[INFO] Tuning model and calculating predictions...")
    grid_search.fit(X, y)
    best_model = grid_search.best_estimator_

    # ── In-sample predictions for metrics ────
    y_pred_all = best_model.predict(X)

    # ── Forecast next 5 days ──────────────────
    latest_row      = data_feat.iloc[-1:]
    X_forecast      = latest_row[[c for c in feature_cols if c in latest_row.columns]]
    forecasted_vals = best_model.predict(X_forecast)[0]

    last_date      = df['Date'].max()
    forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

    # ── Backtest ──────────────────────────────
    trades_df, equity_df = backtest(data_sig, initial_capital=initial_capital)

    # ── Accuracy metrics ──────────────────────
    metrics = compute_accuracy_metrics(
        trades_df, equity_df, train_df,
        y_pred_all, y.values, initial_capital
    )

    # ──────────────────────────────────────────
    # TERMINAL OUTPUT
    # ──────────────────────────────────────────
    print("\n" + "="*55)
    print("   NIFTY 50 — HISTORICAL DATA (LAST 5 DAYS)")
    print("="*55)
    print(df[['Date', 'Close']].tail(5).to_string(index=False))

    print("\n" + "="*55)
    print("   NIFTY 50 — PREDICTED PRICES (NEXT WEEK)")
    print("="*55)
    forecast_table = pd.DataFrame({
        'Forecast Date' : forecast_dates.strftime('%Y-%m-%d'),
        'Predicted Close': np.round(forecasted_vals, 2)
    })
    print(forecast_table.to_string(index=False))

    print("\n" + "="*55)
    print("   SIGNAL SUMMARY (LAST 10 TRADING DAYS)")
    print("="*55)
    sig_cols = ['Date', 'Close', 'rsi', 'macd', 'signal_label']
    sig_cols = [c for c in sig_cols if c in data_sig.columns]
    print(data_sig[sig_cols].tail(10).to_string(index=False))

    print("\n" + "="*55)
    print("   BACKTESTING — TRADE LOG")
    print("="*55)
    if trades_df.empty:
        print("  No completed trades found in the period.")
    else:
        print(trades_df.to_string(index=False))

    print("\n" + "="*55)
    print("   PERFORMANCE & ACCURACY METRICS")
    print("="*55)
    for k, v in metrics.items():
        print(f"  {k:<35} {v}")
    print("="*55 + "\n")

    # ──────────────────────────────────────────
    # VISUALIZATION  (4-panel dashboard)
    # ──────────────────────────────────────────
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor('#0d1117')
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    DARK_BG  = '#0d1117'
    PANEL_BG = '#161b22'
    GRID_CLR = '#30363d'
    TEXT_CLR = '#e6edf3'
    BLUE     = '#58a6ff'
    GREEN    = '#3fb950'
    RED      = '#f85149'
    ORANGE   = '#d29922'

    def style_ax(ax, title):
        ax.set_facecolor(PANEL_BG)
        ax.set_title(title, color=TEXT_CLR, fontsize=11, fontweight='bold', pad=8)
        ax.tick_params(colors=TEXT_CLR, labelsize=8)
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.grid(True, color=GRID_CLR, linestyle='--', linewidth=0.5, alpha=0.7)

    # ── Panel 1: Price + Forecast + Signals ──
    ax1 = fig.add_subplot(gs[0, :])
    tail = data_sig.tail(60)
    ax1.plot(tail['Date'], tail['Close'], color=BLUE, linewidth=1.8, label='Historical Close')
    ax1.plot(tail['Date'], tail['sma_5'],  color=GREEN,  linewidth=1, linestyle='--', alpha=0.8, label='SMA 5')
    ax1.plot(tail['Date'], tail['sma_20'], color=ORANGE, linewidth=1, linestyle='--', alpha=0.8, label='SMA 20')

    buys  = tail[tail['signal'] ==  1]
    sells = tail[tail['signal'] == -1]
    ax1.scatter(buys['Date'],  buys['Close'],  marker='^', color=GREEN, s=80, zorder=5, label='BUY Signal')
    ax1.scatter(sells['Date'], sells['Close'], marker='v', color=RED,   s=80, zorder=5, label='SELL Signal')

    ax1.plot(forecast_dates, forecasted_vals, color=RED, linestyle='--', marker='s',
             linewidth=2, label='ML Forecast')
    for i, val in enumerate(forecasted_vals):
        ax1.text(forecast_dates[i], val + (tail['Close'].max() * 0.003),
                 f'{val:.0f}', color=RED, fontsize=7.5, fontweight='bold', ha='center')

    style_ax(ax1, 'NIFTY 50 — Price, Signals & ML Forecast')
    ax1.legend(loc='upper left', fontsize=8, facecolor=PANEL_BG,
               labelcolor=TEXT_CLR, edgecolor=GRID_CLR)
    ax1.set_ylabel('Price (₹)')

    # ── Panel 2: RSI ─────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(tail['Date'], tail['rsi'], color=ORANGE, linewidth=1.5)
    ax2.axhline(70, color=RED,   linestyle='--', linewidth=0.8, alpha=0.7)
    ax2.axhline(30, color=GREEN, linestyle='--', linewidth=0.8, alpha=0.7)
    ax2.fill_between(tail['Date'], tail['rsi'], 70, where=(tail['rsi'] > 70),
                     color=RED, alpha=0.2)
    ax2.fill_between(tail['Date'], tail['rsi'], 30, where=(tail['rsi'] < 30),
                     color=GREEN, alpha=0.2)
    ax2.set_ylim(0, 100)
    style_ax(ax2, 'RSI (14)')
    ax2.set_ylabel('RSI')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right')

    # ── Panel 3: MACD ─────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(tail['Date'], tail['macd'], color=BLUE, linewidth=1.5, label='MACD')
    ax3.axhline(0, color=GRID_CLR, linewidth=0.8)
    ax3.fill_between(tail['Date'], tail['macd'], 0,
                     where=(tail['macd'] >= 0), color=GREEN, alpha=0.25)
    ax3.fill_between(tail['Date'], tail['macd'], 0,
                     where=(tail['macd'] <  0), color=RED, alpha=0.25)
    style_ax(ax3, 'MACD (12, 26)')
    ax3.set_ylabel('MACD')
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=30, ha='right')

    # ── Panel 4: Equity Curve ─────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    if not equity_df.empty:
        ax4.plot(equity_df.index, equity_df['Equity'], color=GREEN, linewidth=1.8)
        ax4.axhline(initial_capital, color=ORANGE, linestyle='--', linewidth=0.8,
                    alpha=0.8, label=f'Initial ₹{initial_capital:,.0f}')
        ax4.fill_between(equity_df.index, equity_df['Equity'], initial_capital,
                         where=(equity_df['Equity'] >= initial_capital),
                         color=GREEN, alpha=0.15)
        ax4.fill_between(equity_df.index, equity_df['Equity'], initial_capital,
                         where=(equity_df['Equity'] <  initial_capital),
                         color=RED, alpha=0.15)
        ax4.legend(fontsize=7, facecolor=PANEL_BG, labelcolor=TEXT_CLR, edgecolor=GRID_CLR)
    style_ax(ax4, 'Backtest — Equity Curve')
    ax4.set_ylabel('Portfolio Value (₹)')
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30, ha='right')

    # ── Panel 5: Metrics Table ────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_facecolor(PANEL_BG)
    ax5.axis('off')
    style_ax(ax5, 'Performance Summary')

    display_metrics = {k: v for k, v in metrics.items()}
    rows = list(display_metrics.items())
    y_pos = 0.97
    for key, val in rows:
        color = TEXT_CLR
        if isinstance(val, (int, float)):
            if 'Return' in key or 'Win Rate' in key or 'Accuracy' in key or 'Profit' in key:
                color = GREEN if val > 0 else RED
            elif 'Drawdown' in key or 'Loss' in key:
                color = RED
        ax5.text(0.02, y_pos, key,  transform=ax5.transAxes,
                 fontsize=8.5, color='#8b949e', va='top')
        ax5.text(0.98, y_pos, str(val), transform=ax5.transAxes,
                 fontsize=8.5, color=color, va='top', ha='right', fontweight='bold')
        y_pos -= 0.067

    fig.suptitle('NIFTY 50 — ML Forecast + Signal Backtesting Dashboard',
                 color=TEXT_CLR, fontsize=15, fontweight='bold', y=0.98)

    plt.savefig('nifty50_dashboard.png', dpi=150, bbox_inches='tight',
                facecolor=DARK_BG)
    plt.show()
    print("[INFO] Dashboard saved as nifty50_dashboard.png")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    file_name = r"C:\Users\sande\Downloads\NIFTY 50_Historical_PR_25032025to25032026.csv"
    run_forecast(file_name, initial_capital=100_000)
