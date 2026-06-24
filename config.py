"""

Global configuration for the BTC RL Prediction Market.

"""

import os

from dotenv import load_dotenv



load_dotenv()



# ─── Data ───────────────────────────────────────────────

EXCHANGE = "binance"

SYMBOL = "BTC/USDT"

TIMEFRAME = "5m"

LOOKBACK_BARS = 100          # how many candles the agent "sees"

FETCH_LIMIT = 1000           # historical bars for training



# ─── Features ──────────────────────────────────────────

FEATURE_COLUMNS = [

    "open", "high", "low", "close", "volume",

    "rsi_14", "ema_9", "ema_21", "macd", "macd_signal",

    "bb_upper", "bb_lower", "atr_14",

    "obv", "vwap",

    "returns_1", "returns_3", "returns_5",

    "volatility_10", "price_position"

]



# ─── RL Environment ────────────────────────────────────

PREDICTION_HORIZON = 1       # predict next candle (5 min)

UP_THRESHOLD = 0.0           # 0 = any positive move counts as UP



# ─── Agent (DQN) ───────────────────────────────────────

STATE_DIM = len(FEATURE_COLUMNS) * LOOKBACK_BARS

ACTION_DIM = 2                # 0 = DOWN, 1 = UP

HIDDEN_DIM = 256

LEARNING_RATE = 1e-4

GAMMA = 0.99

EPSILON_START = 1.0

EPSILON_END = 0.05

EPSILON_DECAY = 0.9995

BATCH_SIZE = 64

REPLAY_BUFFER_SIZE = 50_000

TARGET_UPDATE_FREQ = 500

NUM_EPISODES = 500

MIN_REPLAY_SIZE = 1000



# ─── Market ────────────────────────────────────────────

INITIAL_LIQUIDITY = 1000.0

MARKET_FEE = 0.02            # 2% fee



# ─── Server ────────────────────────────────────────────

HOST = "0.0.0.0"

PORT = 5000

SECRET_KEY = os.getenv("SECRET_KEY", "supersecretkey123")



# ─── Paths ──────────────────────────────────────────────

MODEL_SAVE_PATH = "saved_models/dqn_btc.pt"
