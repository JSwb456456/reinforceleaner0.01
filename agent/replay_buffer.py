"""

Experience Replay Buffer for DQN.

"""

import numpy as np

from collections import deque

import random

import config





class ReplayBuffer:

    def __init__(self, capacity: int = None):

        self.capacity = capacity or config.REPLAY_BUFFER_SIZE

        self.buffer = deque(maxlen=self.capacity)



    def push(self, state, action, reward, next_state, done):

        self.buffer.append((state, action, reward, next_state, done))



    def sample(self, batch_size: int = None):

        batch_size = batch_size or config.BATCH_SIZE

        batch = random.sample(self.buffer, batch_size)



        states = np.array([b[0] for b in batch], dtype=np.float32)

        actions = np.array([b[1] for b in batch], dtype=np.int64)

        rewards = np.array([b[2] for b in batch], dtype=np.float32)

        next_states = np.array([b[3] for b in batch], dtype=np.float32)

        dones = np.array([b[4] for b in batch], dtype=np.float32)



        return states, actions, rewards, next_states, dones



    def __len__(self):

        return len(self.buffer)
