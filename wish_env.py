import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import defaultdict
class WishEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    MAX_PITY      = 48    
    SOFT_CAP_PITY = 46    
    HARD_PITY     = 47   
    REWARD_LEGENDARY = 200
    REWARD_COMMON = -1

    def __init__(self, render_mode=None):
        super().__init__()
        self.observation_space = spaces.Discrete(self.MAX_PITY)   
        self.action_space = spaces.Discrete(1)                     
        self.render_mode = render_mode
        self.pity_counter = 0

    def _prob(self, pity: int) -> float:
        if pity >= self.HARD_PITY:
            return 1.0
        return float(np.clip(0.43 * (pity / self.SOFT_CAP_PITY) ** 2, 0.0, 1.0))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.pity_counter = 0
        return self.pity_counter, {}

    def step(self, action):
        prob = self._prob(self.pity_counter)
        got_legendary = bool(self.np_random.random() < prob)

        if got_legendary:
            reward = self.REWARD_LEGENDARY
            terminated = True
            obs = 0
        else:
            reward = self.REWARD_COMMON
            terminated = False
            self.pity_counter = min(self.pity_counter + 1, self.MAX_PITY - 1)
            obs = self.pity_counter

        info = {"legendary": got_legendary, "pull_number": self.pity_counter + 1}

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, False, info

    def render(self):
        print(
            f"pity={self.pity_counter:3d}  "
        )