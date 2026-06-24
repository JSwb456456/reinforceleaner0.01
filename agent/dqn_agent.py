"""

Double DQN Agent with Dueling architecture for BTC prediction.

"""

import torch

import torch.nn as nn

import torch.optim as optim

import numpy as np

import os

import config

from agent.replay_buffer import ReplayBuffer





class DuelingDQN(nn.Module):

    """Dueling DQN architecture — separates value and advantage streams."""



    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):

        super().__init__()



        self.feature = nn.Sequential(

            nn.Linear(state_dim, hidden_dim),

            nn.LayerNorm(hidden_dim),

            nn.ReLU(),

            nn.Dropout(0.1),

            nn.Linear(hidden_dim, hidden_dim),

            nn.LayerNorm(hidden_dim),

            nn.ReLU(),

            nn.Dropout(0.1),

            nn.Linear(hidden_dim, hidden_dim // 2),

            nn.ReLU(),

        )



        # Value stream

        self.value_stream = nn.Sequential(

            nn.Linear(hidden_dim // 2, hidden_dim // 4),

            nn.ReLU(),

            nn.Linear(hidden_dim // 4, 1)

        )



        # Advantage stream

        self.advantage_stream = nn.Sequential(

            nn.Linear(hidden_dim // 2, hidden_dim // 4),

            nn.ReLU(),

            nn.Linear(hidden_dim // 4, action_dim)

        )



    def forward(self, x):

        features = self.feature(x)

        value = self.value_stream(features)

        advantage = self.advantage_stream(features)

        # Q = V + (A - mean(A))

        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)

        return q_values





class DQNAgent:

    """Double DQN Agent with epsilon-greedy exploration."""



    def __init__(self):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[AGENT] Using device: {self.device}")



        self.state_dim = config.STATE_DIM

        self.action_dim = config.ACTION_DIM



        # Networks

        self.policy_net = DuelingDQN(

            self.state_dim, self.action_dim, config.HIDDEN_DIM

        ).to(self.device)



        self.target_net = DuelingDQN(

            self.state_dim, self.action_dim, config.HIDDEN_DIM

        ).to(self.device)



        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.target_net.eval()



        # Optimizer

        self.optimizer = optim.Adam(

            self.policy_net.parameters(), lr=config.LEARNING_RATE

        )

        self.scheduler = optim.lr_scheduler.StepLR(

            self.optimizer, step_size=100, gamma=0.95

        )



        # Replay buffer

        self.replay_buffer = ReplayBuffer()



        # Exploration

        self.epsilon = config.EPSILON_START

        self.steps_done = 0



        # Loss

        self.loss_fn = nn.SmoothL1Loss()  # Huber loss



    def select_action(self, state: np.ndarray, training: bool = True) -> int:

        """Epsilon-greedy action selection."""

        if training and np.random.random() < self.epsilon:

            return np.random.randint(self.action_dim)



        with torch.no_grad():

            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            q_values = self.policy_net(state_tensor)

            return q_values.argmax(dim=1).item()



    def get_prediction_probs(self, state: np.ndarray) -> dict:

        """Get softmax probabilities for UP/DOWN (used for market odds)."""

        with torch.no_grad():

            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            q_values = self.policy_net(state_tensor)

            probs = torch.softmax(q_values, dim=1).cpu().numpy()[0]



        return {

            "DOWN": float(probs[0]),

            "UP": float(probs[1]),

            "prediction": "UP" if probs[1] > probs[0] else "DOWN",

            "confidence": float(max(probs))

        }



    def train_step(self) -> float:

        """Single training step from replay buffer."""

        if len(self.replay_buffer) < config.MIN_REPLAY_SIZE:

            return 0.0



        states, actions, rewards, next_states, dones = self.replay_buffer.sample()



        states = torch.FloatTensor(states).to(self.device)

        actions = torch.LongTensor(actions).to(self.device)

        rewards = torch.FloatTensor(rewards).to(self.device)

        next_states = torch.FloatTensor(next_states).to(self.device)

        dones = torch.FloatTensor(dones).to(self.device)



        # Current Q values

        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)



        # Double DQN: use policy net to select action, target net to evaluate

        with torch.no_grad():

            next_actions = self.policy_net(next_states).argmax(dim=1)

            next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)

            target_q = rewards + config.GAMMA * next_q * (1 - dones)



        loss = self.loss_fn(current_q, target_q)



        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)

        self.optimizer.step()



        # Update epsilon

        self.epsilon = max(

            config.EPSILON_END,

            self.epsilon * config.EPSILON_DECAY

        )

        self.steps_done += 1



        # Update target network

        if self.steps_done % config.TARGET_UPDATE_FREQ == 0:

            self.target_net.load_state_dict(self.policy_net.state_dict())

            print(f"[AGENT] Target network updated at step {self.steps_done}")



        return loss.item()



    def store_transition(self, state, action, reward, next_state, done):

        self.replay_buffer.push(state, action, reward, next_state, done)



    def save(self, path: str = None):

        path = path or config.MODEL_SAVE_PATH

        os.makedirs(os.path.dirname(path), exist_ok=True)

        torch.save({

            "policy_net": self.policy_net.state_dict(),

            "target_net": self.target_net.state_dict(),

            "optimizer": self.optimizer.state_dict(),

            "epsilon": self.epsilon,

            "steps_done": self.steps_done

        }, path)

        print(f"[AGENT] Model saved to {path}")



    def load(self, path: str = None):

        path = path or config.MODEL_SAVE_PATH

        if not os.path.exists(path):

            print(f"[AGENT] No model found at {path}")

            return False



        checkpoint = torch.load(path, map_location=self.device)

        self.policy_net.load_state_dict(checkpoint["policy_net"])

        self.target_net.load_state_dict(checkpoint["target_net"])

        self.optimizer.load_state_dict(checkpoint["optimizer"])

        self.epsilon = checkpoint["epsilon"]

        self.steps_done = checkpoint["steps_done"]

        print(f"[AGENT] Model loaded from {path} (steps: {self.steps_done}, eps: {self.epsilon:.4f})")

        return True
