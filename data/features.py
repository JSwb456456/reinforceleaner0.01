"""

Technical indicator feature engineering.

"""

import pandas as pd

import numpy as np

import ta

import config





class FeatureEngineer:

    """Calculates all technical features from OHLCV data."""



    def compute(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()



        # ─── Trend ──────────────────────────────────────

        df["ema_9"] = ta.trend.ema_indicator(df["close"], window=9)

        df["ema_21"] = ta.trend.ema_indicator(df["close"], window=21)



        macd = ta.trend.MACD(df["close"])

        df["macd"] = macd.macd()

        df["macd_signal"] = macd.macd_signal()



        # ─── Momentum ───────────────────────────────────

        df["rsi_14"] = ta.momentum.rsi(df["close"], window=14)



        # ─── Volatility ─────────────────────────────────

        bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)

        df["bb_upper"] = bb.bollinger_hband()

        df["bb_lower"] = bb.bollinger_lband()

        df["atr_14"] = ta.volatility.average_true_range(

            df["high"], df["low"], df["close"], window=14

        )



        # ─── Volume ─────────────────────────────────────

        df["obv"] = ta.volume.on_balance_volume(df["close"], df["volume"])

        df["vwap"] = (df["volume"] * (df["high"] + df["low"] + df["close"]) / 3).cumsum() / df["volume"].cumsum()



        # ─── Returns & Volatility ───────────────────────

        df["returns_1"] = df["close"].pct_change(1)

        df["returns_3"] = df["close"].pct_change(3)

        df["returns_5"] = df["close"].pct_change(5)

        df["volatility_10"] = df["returns_1"].rolling(10).std()



        # ─── Price position within range ────────────────

        rolling_high = df["high"].rolling(20).max()

        rolling_low = df["low"].rolling(20).min()

        df["price_position"] = (df["close"] - rolling_low) / (rolling_high - rolling_low + 1e-8)



        # ─── Normalize ──────────────────────────────────

        df.dropna(inplace=True)

        df = self._normalize(df)



        return df



    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:

        """Z-score normalize feature columns."""

        for col in config.FEATURE_COLUMNS:

            if col in df.columns:

                mean = df[col].mean()

                std = df[col].std()

                if std > 0:

                    df[col] = (df[col] - mean) / std

                else:

                    df[col] = 0.0

        return df



    def get_state(self, df: pd.DataFrame, idx: int, lookback: int = None) -> np.ndarray:

        """

        Extract a flattened state vector from the dataframe at position idx.

        Shape: (lookback * num_features,)

        """

        lookback = lookback or config.LOOKBACK_BARS



        if idx < lookback:

            raise ValueError(f"idx ({idx}) must be >= lookback ({lookback})")



        window = df.iloc[idx - lookback: idx]

        state = window[config.FEATURE_COLUMNS].values.flatten().astype(np.float32)

        return state





# Singleton

feature_engineer = FeatureEngineer()
