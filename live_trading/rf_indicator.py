#!/usr/bin/env python3
"""
Random Forest direction classifier for live OANDA forex trading.

Computes 25+ technical indicators from OHLCV data, trains a Random Forest
classifier to predict next-bar direction (long/short), and optionally
optimises hyperparameters with GridSearchCV.
"""

import pandas as pd
import numpy as np
import talib
import joblib
import tpqoa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler


OANDA_CONFIG = "oanda.cfg"


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    data = data.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})

    indicators = {
        "SMA":                   talib.SMA(data["close"], timeperiod=14),
        "EMA":                   talib.EMA(data["close"], timeperiod=14),
        "RSI":                   talib.RSI(data["close"], timeperiod=14),
        "MACD":                  talib.MACD(data["close"])[0],
        "MACD_Signal":           talib.MACD(data["close"])[1],
        "Bollinger_Upper":       talib.BBANDS(data["close"])[0],
        "Bollinger_Middle":      talib.BBANDS(data["close"])[1],
        "Bollinger_Lower":       talib.BBANDS(data["close"])[2],
        "ATR":                   talib.ATR(data["high"], data["low"], data["close"], timeperiod=14),
        "ADX":                   talib.ADX(data["high"], data["low"], data["close"], timeperiod=14),
        "Stochastic_K":          talib.STOCH(data["high"], data["low"], data["close"])[0],
        "Stochastic_D":          talib.STOCH(data["high"], data["low"], data["close"])[1],
        "Parabolic_SAR":         talib.SAR(data["high"], data["low"], acceleration=0.02, maximum=0.2),
        "Chaikin_Oscillator":    talib.ADOSC(data["high"], data["low"], data["close"], data["volume"]),
        "Williams_R":            talib.WILLR(data["high"], data["low"], data["close"], timeperiod=14),
        "Ultimate_Oscillator":   talib.ULTOSC(data["high"], data["low"], data["close"]),
        "MFI":                   talib.MFI(data["high"], data["low"], data["close"], data["volume"], timeperiod=14),
        "CCI":                   talib.CCI(data["high"], data["low"], data["close"], timeperiod=14),
        "ROC":                   talib.ROC(data["close"], timeperiod=14),
        "OBV":                   talib.OBV(data["close"], data["volume"]),
        "PPO":                   talib.PPO(data["close"]),
        "LinReg_Slope":          talib.LINEARREG_SLOPE(data["close"], timeperiod=14),
        "TSF":                   talib.TSF(data["close"], timeperiod=14),
        "VWAP":                  talib.WMA((data["high"] + data["low"] + data["close"]) / 3, timeperiod=14),
        "PROC":                  talib.ROCP(data["close"], timeperiod=14),
    }

    for name, values in indicators.items():
        data[name] = values

    data["log_returns"] = np.log(data["close"] / data["close"].shift())
    data["dir"] = np.where(data["log_returns"] > 0, 1, -1)
    data.dropna(inplace=True)
    data.drop(columns="log_returns", inplace=True)
    return data


def train_model(X_train, y_train, params: dict = None) -> RandomForestClassifier:
    if params is None:
        params = {
            "max_depth": 6,
            "max_features": None,
            "max_leaf_nodes": 6,
            "n_estimators": 250,
            "random_state": 42,
        }
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> float:
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model accuracy = {accuracy:.3f}")
    return round(accuracy, 3)


def optimise_parameters(X_train, y_train, model: RandomForestClassifier):
    param_grid = {
        "n_estimators":  [50, 100, 150, 200, 250],
        "max_features":  ["sqrt", "log2", None],
        "max_depth":     [3, 6, 9],
        "max_leaf_nodes":[3, 6, 9],
    }
    grid_search = GridSearchCV(model, param_grid=param_grid)
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_


def rfc_indicator(model, data: pd.DataFrame) -> pd.DataFrame:
    """Append RFC direction predictions to a raw OANDA DataFrame."""
    data_copy = data.copy()
    data_prepared = prepare_data(data_copy).iloc[:, 6:-1]
    data["RFC_indicator"] = model.predict(data_prepared)
    return data


def main(instrument: str, start: str, end: str):
    api = tpqoa.tpqoa(OANDA_CONFIG)
    data = api.get_history(
        instrument=instrument, start=start, end=end, granularity="H1", price="B"
    )
    data = prepare_data(data)

    X = data.iloc[:, 6:-1]
    y = data.iloc[:, -1]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)

    best_model = optimise_parameters(X_train, y_train, model)
    evaluate_model(best_model, X_test, y_test)

    joblib.dump(best_model, "rf_model.pkl")
    joblib.dump(sc, "scaler.pkl")
    return best_model, sc


if __name__ == "__main__":
    # Train on EUR/USD hourly data
    model, scaler = main("EUR_USD", "2020-07-01", "2020-07-31")
