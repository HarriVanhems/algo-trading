# ML-Driven Algorithmic Trading

A collection of machine-learning models and live trading infrastructure built during 2024. The project covers three main areas: a live forex trading system connected to a real broker account, deep-learning models for price prediction with systematic hyperparameter optimisation, and portfolio-level risk analysis.

## Structure

```
├── live_trading/
│   ├── rf_indicator.py       # Random Forest direction classifier (OANDA live)
│   └── dnn_trader.py         # Live DNN trading bot with risk management
│
├── models/
│   ├── lstm_attention.ipynb  # LSTM + self-attention with Keras Tuner HPO
│   └── random_forest_direction.ipynb  # Multi-stock RF direction classifier
│
└── portfolio/
    └── monte_carlo_optimization.ipynb  # Efficient frontier via Monte Carlo
```

## Components

### Live Trading System (`live_trading/`)

Two complementary modules that connect to the [OANDA v20 API](https://developer.oanda.com/) via [tpqoa](https://github.com/yhilpisch/tpqoa):

**`rf_indicator.py`** — Random Forest classifier trained on 25+ technical indicators computed from hourly EUR/USD OHLCV data: SMA, EMA, RSI, MACD, Bollinger Bands, ATR, ADX, Stochastic Oscillator, Parabolic SAR, Williams %R, OBV, MFI, CCI, ROC, and others. Target variable is next-bar log-return direction. Hyperparameters are selected via `GridSearchCV`.

**`dnn_trader.py`** — Real-time trading bot that streams tick data from OANDA, resamples to a configurable bar length, computes the same indicator set, and generates signals from a pre-trained DNN. Supports configurable stop-loss, take-profit, and trailing stop-loss at the order level. Includes session error handling with automatic retry and graceful position closing on stop.

To use: place your OANDA credentials in `oanda.cfg`, train (or load) a model, and run:

```python
from tensorflow.keras.models import load_model
from live_trading.dnn_trader import DNNTrader

model = load_model("weights-best.keras")
trader = DNNTrader("oanda.cfg", "EUR_USD", "1min", model=model,
                   units=10_000, sl_perc=0.01, tp_perc=0.01)
trader.start_trading(days=5)
```

### LSTM with Attention (`models/lstm_attention.ipynb`)

A stacked LSTM network with a self-attention mechanism (Keras `AdditiveAttention`) for close-price prediction on AAPL (2010–2024). Architecture:

- 1–3 LSTM layers (tuned), with Dropout and BatchNormalization
- Additive self-attention on the LSTM sequence output
- Dense output layer

Hyperparameters — number of LSTM layers, units (96–320), dropout rate (0.3–0.6), learning rate — are selected by `keras_tuner.RandomSearch` across 10 trials with EarlyStopping. Five independent tuning runs are stored in `hyperparam_tuning_*/`.

### Random Forest Direction Classifier (`models/random_forest_direction.ipynb`)

Standalone RF classifier evaluated across 9 large-cap stocks (AAPL, MSFT, AMZN, GOOGL, TSLA, NVDA, DIS, JPM, NFLX) over 2010–2021. Feature set: 13 technical indicators. Achieves 64–68% out-of-sample direction accuracy across tickers.

### Monte Carlo Portfolio Optimisation (`portfolio/monte_carlo_optimization.ipynb`)

Simulates 5,000 random weight portfolios over a 6-asset equity universe (AAPL, GOOGL, AMZN, MSFT, TSLA, NFLX) using 2021–2024 daily returns. Identifies the **maximum Sharpe ratio** and **minimum volatility** portfolios and plots the Efficient Frontier.

## Requirements

```
pip install -r requirements.txt
```

Requires a valid OANDA practice or live account and credentials file (`oanda.cfg`) for the live trading modules.

## Disclaimer

This code is for educational purposes. Past performance does not guarantee future results.
