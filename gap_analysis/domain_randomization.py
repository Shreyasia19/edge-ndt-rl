import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class DomainRandomizedTwinWrapper(gym.Wrapper):
    """Perturbs twin state transitions and reward estimates during RL training
    to prevent policy overfitting to surrogate model errors."""

    def __init__(self, env, load_noise=0.15, bw_scale_range=(0.75, 1.25), churn_jitter=0.05):
        super().__init__(env)
        self.load_noise = load_noise
        self.bw_scale_range = bw_scale_range
        self.churn_jitter = churn_jitter
        self.ep_bw_scale = 1.0
        self.ep_load_bias = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.ep_bw_scale = self.np_random.uniform(*self.bw_scale_range)
        self.ep_load_bias = self.np_random.uniform(-self.load_noise, self.load_noise)
        return self._perturb_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = self._perturb_obs(obs)
        reward = reward / max(self.ep_bw_scale, 0.25)
        return obs, float(reward), terminated, truncated, info

    def _perturb_obs(self, obs):
        obs = obs.copy()
        # 56-dim state: [0:8] loads, [8:16] queues, [16:24] online, [24:52] links, [52:56] task
        if obs.shape[0] >= 52:
            obs[0:8] = np.clip(obs[0:8] + self.ep_load_bias + self.np_random.normal(0, 0.03, 8), 0.0, 1.0)
            obs[24:52] = np.clip(obs[24:52] * self.ep_bw_scale, 0.01, 1.0)
            if self.churn_jitter > 0:
                flip_mask = self.np_random.random(8) < self.churn_jitter
                obs[16:24] = np.where(flip_mask, 1.0 - obs[16:24], obs[16:24])
        return obs


def train_dr_ppo(make_twin_env_fn, total_timesteps=200_000, seed=42, save_path="models/ppo_dr"):
    vec_env = DummyVecEnv(
        [lambda i=i: DomainRandomizedTwinWrapper(make_twin_env_fn(seed=seed + i)) for i in range(4)]
    )
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        gamma=0.9,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,
        batch_size=64,
        seed=seed,
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps)
    model.save(save_path)
    return model
