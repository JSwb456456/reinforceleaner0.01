"""

Custom Gymnasium environment for 5-min BTC UP/DOWN prediction.

"""

import gymnasium as gym

from gymnasium import spaces

import numpy as np

import pandas as pd

import config

from data.features import feature_engineer





class BTCPredictionEnv(gym.Env):

    """

    RL Environment:

    - State: lookback window of technical features (flattened)

    - Action: 0 = predict DOWN, 1 = predict UP

    - Reward: +1 if correct, -1 if wrong, shaped by magnitude

    """

    metadata = {"render_modes": ["human"]}



    def __init__(self, df: pd.DataFrame, mode: str = "train"):

        super().__init__()

        self.raw_df = df.copy()

        self.df = feature_engineer.compute(df)

        self.mode = mode



        # Split train/val

        split = int(len(self.df) * 0.8)

        if mode == "train":

            self.df = self.df.iloc[:split].reset_index(drop=True)

        else:

            self.df = self.df.iloc[split:].reset_index(drop=True)



        self.lookback = config.LOOKBACK_BARS

        self.n_features = len(config.FEATURE_COLUMNS)



        # Spaces

        self.observation_space = spaces.Box(

            low=-np.inf, high=np.inf,

            shape=(self.lookback * self.n_features,),

            dtype=np.float32

        )

        self.action_space = spaces.Discrete(config.ACTION_DIM)



        # Internal state

        self.current_idx = self.lookback

        self.total_reward = 0.0

        self.correct_predictions = 0

        self.total_predictions = 0



    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_idx = self.lookback

        self.total_reward = 0.0

        self.correct_predictions = 0

        self.total_predictions = 0



        state = feature_engineer.get_state(self.df, self.current_idx, self.lookback)

        return state, {}



    def step(self, action: int):

        """

        Execute one prediction step.

        action: 0=DOWN, 1=UP

        """

        # Get actual price movement

        current_close = self.df.iloc[self.current_idx]["close"]

        next_idx = self.current_idx + config.PREDICTION_HORIZON



        if next_idx >= len(self.df):

            state = feature_engineer.get_state(self.df, self.current_idx, self.lookback)

            return state, 0.0, True, False, self._get_info()



        next_close = self.df.iloc[next_idx]["close"]

        price_change = (next_close - current_close) / (abs(current_close) + 1e-8)

        actual_direction = 1 if price_change > config.UP_THRESHOLD else 0



        # ─── Reward Shaping ─────────────────────────────

        correct = (action == actual_direction)

        magnitude = abs(price_change) * 100  # scale up



        if correct:

            reward = 1.0 + magnitude  # bonus for bigger correct moves

            self.correct_predictions += 1

        else:

            reward = -1.0 - magnitude  # penalty for bigger wrong moves



        # Confidence bonus: consecutive correct predictions

        self.total_predictions += 1

        self.total_reward += reward



        # Advance

        self.current_idx += 1

        terminated = (self.current_idx + config.PREDICTION_HORIZON >= len(self.df))

        truncated = False



        if not terminated:

            next_state = feature_engineer.get_state(self.df, self.current_idx, self.lookback)

        else:

            next_state = feature_engineer.get_state(

                self.df, min(self.current_idx, len(self.df) - 1), self.lookback

            )



        return next_state, reward, terminated, truncated, self._get_info()



    def _get_info(self):

        accuracy = (

            self.correct_predictions / self.total_predictions

            if self.total_predictions > 0 else 0.0

        )

        return {

            "accuracy": accuracy,

            "total_reward": self.total_reward,

            "correct": self.correct_predictions,

            "total": self.total_predictions,

            "current_idx": self.current_idx

        }



    def get_accuracy(self) -> float:

        if self.total_predictions == 0:

            return 0.0

        return self.correct_predictions / self.total_predictions
