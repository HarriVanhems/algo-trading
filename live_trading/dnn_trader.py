#!/usr/bin/env python3
"""
Live DNN trading bot for OANDA forex.

Streams real-time tick data, resamples to a user-specified bar length,
computes technical indicators, and routes orders via the OANDA v20 API.
Supports stop-loss, take-profit, and trailing stop-loss at the order level.

Usage:
    from tensorflow.keras.models import load_model
    model = load_model("weights-best.keras")
    trader = DNNTrader("oanda.cfg", "EUR_USD", "1min", model=model, units=10000,
                       sl_perc=0.01, tp_perc=0.01)
    trader.start_trading(days=5)
"""

import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import talib
import tpqoa
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model


FEATURES = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA", "EMA", "RSI", "LinReg_Slope",
    "MACD", "MACD_Signal",
    "Bollinger_Upper", "Bollinger_Middle", "Bollinger_Lower",
]


class DNNTrader(tpqoa.tpqoa):
    def __init__(
        self,
        conf_file: str,
        instrument: str,
        bar_length: str,
        model,
        units: int,
        sl_perc: float = None,
        tsl_perc: float = None,
        tp_perc: float = None,
    ):
        super().__init__(conf_file)
        self.instrument = instrument
        self.bar_length = pd.to_timedelta(bar_length)
        self.tick_data = pd.DataFrame()
        self.raw_data = None
        self.data = None
        self.last_bar = None
        self.units = units
        self.position = 0
        self.profits = []

        self.model = model
        self.sl_perc = sl_perc
        self.tsl_perc = tsl_perc
        self.tp_perc = tp_perc

    # ── Data ingestion ───────────────────────────────────────────────────────

    def get_most_recent(self, days: int = 5):
        while True:
            time.sleep(2)
            now = datetime.utcnow().replace(microsecond=0)
            past = now - timedelta(days=days)
            df = (
                self.get_history(
                    instrument=self.instrument,
                    start=past,
                    end=now,
                    granularity="S5",
                    price="M",
                    localize=False,
                )
                .c.dropna()
                .to_frame()
            )
            df.rename(columns={"c": self.instrument}, inplace=True)
            df = df.resample(self.bar_length, label="right").last().dropna().iloc[:-1]
            self.raw_data = df.copy()
            self.last_bar = self.raw_data.index[-1]
            if (
                pd.to_datetime(datetime.utcnow()).tz_localize("UTC") - self.last_bar
                < self.bar_length
            ):
                self.start_time = pd.to_datetime(datetime.utcnow()).tz_localize("UTC")
                break

    def on_success(self, time, bid, ask):
        print(self.ticks, end=" ", flush=True)
        recent_tick = pd.to_datetime(time)
        df = pd.DataFrame({self.instrument: (ask + bid) / 2}, index=[recent_tick])
        self.tick_data = pd.concat([self.tick_data, df])
        if recent_tick - self.last_bar > self.bar_length:
            self.resample_and_join()
            self.define_strategy()
            self.execute_trades()

    def resample_and_join(self):
        self.raw_data = pd.concat(
            [
                self.raw_data,
                self.tick_data.resample(self.bar_length, label="right")
                .last()
                .ffill()
                .iloc[:-1],
            ]
        )
        self.tick_data = self.tick_data.iloc[-1:]
        self.last_bar = self.raw_data.index[-1]

    # ── Strategy ─────────────────────────────────────────────────────────────

    def define_strategy(self):
        df = pd.concat([self.raw_data.copy(), self.tick_data])
        df = self.prepare_data(df)
        df = self.scale_data(df)
        df["proba"] = self.model.predict(df[FEATURES])
        df = df.loc[self.start_time:].copy()
        df["position"] = np.where(df.proba < 0.47, -1, np.nan)
        df["position"] = np.where(df.proba > 0.53, 1, df.position)
        df["position"] = df.position.ffill().fillna(0)
        self.data = df.copy()

    def prepare_data(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.rename(
            columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "volume": "Volume"}
        )
        data["SMA"] = talib.SMA(data["Close"], timeperiod=14)
        data["EMA"] = talib.EMA(data["Close"], timeperiod=14)
        data["RSI"] = talib.RSI(data["Close"], timeperiod=14)
        data["LinReg_Slope"] = talib.LINEARREG_SLOPE(data["Close"], timeperiod=14)
        data["MACD"], data["MACD_Signal"], _ = talib.MACD(data["Close"])
        data["Bollinger_Upper"], data["Bollinger_Middle"], data["Bollinger_Lower"] = talib.BBANDS(
            data["Close"]
        )
        data.dropna(inplace=True)
        return data

    def scale_data(self, data: pd.DataFrame) -> pd.DataFrame:
        test_size = 200
        scaler = MinMaxScaler()

        def joint_scale(cols):
            max_ = data.iloc[:-test_size][cols].max().max()
            min_ = data.iloc[:-test_size][cols].min().min()
            data[cols] = (data[cols] - min_) / (max_ - min_)

        joint_scale(["Open", "High", "Low", "Close"])
        joint_scale(["Bollinger_Upper", "Bollinger_Middle", "Bollinger_Lower"])
        joint_scale(["MACD", "MACD_Signal"])

        for col in ["Volume", "SMA", "EMA", "RSI", "LinReg_Slope"]:
            data[[col]] = scaler.fit_transform(data[[col]])

        return data

    # ── Execution ─────────────────────────────────────────────────────────────

    def execute_trades(self):
        current_price = self.data[self.instrument].iloc[-1]
        sl_dist = round(current_price * self.sl_perc, 4) if self.sl_perc else None
        tsl_dist = round(current_price * self.tsl_perc, 4) if self.tsl_perc else None

        if self.tp_perc:
            pos = self.data["position"].iloc[-1]
            tp_price = (
                round(current_price * (1 + self.tp_perc), 4)
                if pos == 1
                else round(current_price * (1 - self.tp_perc), 4)
                if pos == -1
                else None
            )
        else:
            tp_price = None

        current_position = self.data["position"].iloc[-1]

        if current_position == 1:
            if self.position == 0:
                order = self.create_order(
                    self.instrument, self.units, suppress=True, ret=True,
                    stop_loss=sl_dist, take_profit=tp_price,
                )
                self.report_trade(order, "GOING LONG")
            elif self.position == -1:
                order = self.create_order(
                    self.instrument, self.units * 2, suppress=True, ret=True,
                    stop_loss=sl_dist, take_profit=tp_price,
                )
                self.report_trade(order, "GOING LONG")
            self.position = 1

        elif current_position == -1:
            if self.position == 0:
                order = self.create_order(
                    self.instrument, -self.units, suppress=True, ret=True,
                    stop_loss=sl_dist, take_profit=tp_price,
                )
                self.report_trade(order, "GOING SHORT")
            elif self.position == 1:
                order = self.create_order(
                    self.instrument, -self.units * 2, suppress=True, ret=True,
                    stop_loss=sl_dist, take_profit=tp_price,
                )
                self.report_trade(order, "GOING SHORT")
            self.position = -1

        elif current_position == 0:
            if self.position == -1:
                order = self.create_order(self.instrument, self.units, suppress=True, ret=True)
                self.report_trade(order, "GOING NEUTRAL")
            elif self.position == 1:
                order = self.create_order(self.instrument, -self.units, suppress=True, ret=True)
                self.report_trade(order, "GOING NEUTRAL")
            self.position = 0

    def report_trade(self, order: dict, action: str):
        t, units, price = order["time"], order["units"], order["price"]
        pl = float(order["pl"])
        self.profits.append(pl)
        cumpl = sum(self.profits)
        print("\n" + "-" * 100)
        print(f"{t} | {action}")
        print(f"{t} | units = {units} | price = {price} | P&L = {pl} | Cum P&L = {cumpl}")
        print("-" * 100 + "\n")

    def terminate_session(self, cause: str):
        self.stop_stream = True
        if self.position != 0:
            close_order = self.create_order(
                self.instrument,
                units=-self.position * self.units,
                suppress=True,
                ret=True,
            )
            self.report_trade(close_order, "GOING NEUTRAL")
            self.position = 0
        print(cause)

    def check_positions(self):
        exp_position = self.position * self.units
        try:
            positions = self.get_positions()
            actual_position = sum(
                round(float(p["long"]["units"]) + float(p["short"]["units"]), 0)
                for p in positions
                if p["instrument"] == self.instrument
            )
        except Exception:
            actual_position = exp_position

        if actual_position != exp_position:
            self.position = actual_position / self.units
            try:
                for action in self.get_transactions(self.order_id):
                    if action["type"] == "ORDER_FILL":
                        self.report_trade(action, "GOING NEUTRAL")
            except Exception:
                pass
            finally:
                self.terminate_session("SL/TP Event!")
        elif self.position != self.data["position"].iloc[-1]:
            self.execute_trades()

    # ── Session control ───────────────────────────────────────────────────────

    def start_trading(self, days: int, max_attempts: int = 5, wait: int = 20, wait_increase: int = 0):
        attempt = 0
        success = False
        while True:
            try:
                self.get_most_recent(days)
                self.stream_data(self.instrument)
            except Exception as e:
                print(e, end=" | ")
            else:
                success = True
                break
            finally:
                attempt += 1
                print(f"Attempt: {attempt}")
                if not success:
                    if attempt >= max_attempts:
                        print("Max attempts reached!")
                        try:
                            time.sleep(wait)
                            self.terminate_session("Unexpected Session Stop (too many errors).")
                        except Exception as e:
                            print(e)
                        finally:
                            break
                    else:
                        time.sleep(wait)
                        wait += wait_increase
                        self.tick_data = pd.DataFrame()


if __name__ == "__main__":
    model = load_model("weights-best.keras")
    trader = DNNTrader(
        "oanda.cfg", "EUR_USD", "1min",
        model=model, units=10_000,
        sl_perc=0.01, tp_perc=0.01,
    )
    trader.start_trading(days=5, max_attempts=3, wait=20)
