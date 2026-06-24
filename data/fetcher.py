"""

Fetches BTC OHLCV data from exchange via ccxt.

"""

import ccxt

import pandas as pd

import numpy as np

import time

import config





class BTCDataFetcher:

    def __init__(self):

        exchange_class = getattr(ccxt, config.EXCHANGE)

        self.exchange = exchange_class({

            "enableRateLimit": True,

            "options": {"defaultType": "spot"}

        })



    def fetch_historical(self, limit: int = None) -> pd.DataFrame:

        """Fetch historical OHLCV candles."""

        limit = limit or config.FETCH_LIMIT

        print(f"[DATA] Fetching {limit} bars of {config.SYMBOL} {config.TIMEFRAME}...")



        ohlcv = self.exchange.fetch_ohlcv(

            config.SYMBOL,

            timeframe=config.TIMEFRAME,

            limit=limit

        )



        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])

        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

        df.set_index("timestamp", inplace=True)

        df = df.astype(float)



        print(f"[DATA] Fetched {len(df)} candles from {df.index[0]} to {df.index[-1]}")

        return df



    def fetch_latest(self, n: int = 200) -> pd.DataFrame:

        """Fetch most recent n candles for live prediction."""

        ohlcv = self.exchange.fetch_ohlcv(

            config.SYMBOL,

            timeframe=config.TIMEFRAME,

            limit=n

        )

        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])

        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

        df.set_index("timestamp", inplace=True)

        df = df.astype(float)

        return df



    def get_current_price(self) -> float:

        """Get the current BTC price."""

        ticker = self.exchange.fetch_ticker(config.SYMBOL)

        return ticker["last"]





# Singleton

fetcher = BTCDataFetcher()
