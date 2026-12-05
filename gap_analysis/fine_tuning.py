import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.vec_env import DummyVecEnv


def evaluate_policy(model, env, n_episodes=30):
    acts, slas = [], []
    node_counts = np.zeros(env.action_space.n, dtype=int)

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            node_counts[int(action)] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            if "completion_time" in info:
                acts.append(info["completion_time"])
            if "sla_violated" in info:
                slas.append(float(info["sla_violated"]))
            done = terminated or truncated

    mean_act = float(np.mean(acts)) if acts else 0.0
    ci_95 = float(1.96 * np.std(acts, ddof=1) / np.sqrt(len(acts))) if len(acts) > 1 else 0.0
    return {
        "mean_act": mean_act,
        "ci_95": ci_95,
        "sla_rate": float(np.mean(slas)) if slas else 0.0,
        "node_distribution": (node_counts / max(node_counts.sum(), 1)).tolist(),
    }


def fine_tune_on_real(
    pretrained_path,
    make_real_env_fn,
    budget_steps=500,
    seed=42,
    save_path="models/ppo_dr_ft",
):
    real_env = DummyVecEnv([lambda: make_real_env_fn(seed=seed)])
    model = PPO.load(pretrained_path, env=real_env)
    model.learning_rate = 5e-5
    model.n_steps = 128
    model.batch_size = 32
    model.rollout_buffer = RolloutBuffer(
        model.n_steps,
        model.observation_space,
        model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=real_env.num_envs,
    )
    model.learn(total_timesteps=budget_steps, reset_num_timesteps=False)
    model.save(save_path)
    return model
