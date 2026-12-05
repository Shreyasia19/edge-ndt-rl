import os
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class ScalableEdgeEnvV2(gym.Env):
    """Calibrated v2 edge environment supporting arbitrary node counts (4, 8, 20)."""

    def __init__(self, num_nodes=8, volatility="normal", tasks_per_episode=20, dr=False, seed=42):
        super().__init__()
        self.num_nodes = num_nodes
        self.volatility = volatility
        self.tasks_per_episode = tasks_per_episode
        self.dr = dr
        self.rng = np.random.default_rng(seed)

        # Heterogeneous capacities (34.65-64.17 Mcps) & bandwidths (5.19-16.11 Mbps)
        self.base_caps = self.rng.uniform(34.65, 64.17, size=num_nodes).astype(np.float32)
        self.base_bws = self.rng.uniform(5.19, 16.11, size=num_nodes).astype(np.float32)
        if volatility == "low_bandwidth":
            self.base_bws *= 0.3

        # Obs: [queues(N), online(N), src_one_hot(N), cpu_norm, data_norm]
        self.action_space = spaces.Discrete(num_nodes)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(3 * num_nodes + 2,), dtype=np.float32)
        self.reset(seed=seed)

    def _obs(self):
        src_oh = np.zeros(self.num_nodes, dtype=np.float32)
        src_oh[self.source_node] = 1.0
        q_norm = np.clip(self.queues / 100.0, 0.0, 1.0)
        return np.concatenate([
            q_norm,
            self.online.astype(np.float32),
            src_oh,
            np.array([self.cpu / 1000.0, self.data / 1000.0], dtype=np.float32),
        ])

    def _sample_task(self):
        self.source_node = int(self.rng.integers(0, self.num_nodes))
        self.cpu = float(self.rng.uniform(100.0, 900.0))
        self.data = float(self.rng.uniform(100.0, 900.0))

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.step_idx = 0
        self.queues = np.zeros(self.num_nodes, dtype=np.float32)
        self.online = np.ones(self.num_nodes, dtype=np.float32)
        self.bw_scale = float(self.rng.uniform(0.75, 1.25)) if self.dr else 1.0
        self._sample_task()
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        fail_p = 0.10 if self.volatility == "high_churn" else 0.02
        self.online = (self.rng.random(self.num_nodes) > fail_p).astype(np.float32)
        if self.online.sum() == 0:
            self.online[0] = 1.0

        cap = self.base_caps[action]
        bw = self.base_bws[action] * self.bw_scale
        compute_time = (self.cpu / cap) * 12.0
        tx_time = 0.0 if action == self.source_node else (self.data / max(bw, 0.5)) * 2.5
        queue_wait = float(self.queues[action])
        offline_pen = 60.0 if self.online[action] < 0.5 else 0.0
        ct = compute_time + tx_time + queue_wait + offline_pen

        self.queues = np.maximum(0.0, self.queues * 0.65)
        self.queues[action] += compute_time * 0.85

        baseline_ct = (self.cpu / float(np.mean(self.base_caps))) * 12.0 + (
            (self.data / float(np.mean(self.base_bws))) * 1.25
        )
        sla_violated = ct > (baseline_ct * 1.45)
        reward = -(ct / 100.0) - (1.5 if sla_violated else 0.0)

        self.step_idx += 1
        done = self.step_idx >= self.tasks_per_episode
        self._sample_task()
        return self._obs(), float(reward), done, False, {"completion_time": ct, "sla_violated": sla_violated}


def eval_policy(env, model=None, heuristic=None, episodes=30):
    acts, slas = [], []
    counts = np.zeros(env.num_nodes, dtype=int)
    rr = 0
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)
            elif heuristic == "RoundRobin":
                action = rr % env.num_nodes
                rr += 1
            else:
                action = int(np.argmin(env.queues))
            counts[action] += 1
            obs, _, done, _, info = env.step(action)
            acts.append(info["completion_time"])
            slas.append(float(info["sla_violated"]))
    dist = counts / max(counts.sum(), 1)
    return {
        "mean_act": float(np.mean(acts)),
        "ci_95": float(1.96 * np.std(acts, ddof=1) / np.sqrt(len(acts))),
        "sla_rate": float(np.mean(slas)),
        "active_nodes": int(np.sum(dist >= 0.02)),
        "top_node_share": float(np.max(dist)),
    }


def main():
    os.makedirs("results_v2", exist_ok=True)
    rows = []
    for n in [4, 8, 20]:
        print(f"\n=== Scalability: {n} Nodes (normal) ===")
        eval_env = ScalableEdgeEnvV2(num_nodes=n, volatility="normal", dr=False, seed=200 + n)
        for h in ["RoundRobin", "Greedy"]:
            res = eval_policy(eval_env, heuristic=h)
            rows.append({"num_nodes": n, "method": h, **res})
            print(f"  {h:12s} | ACT: {res['mean_act']:.1f} ± {res['ci_95']:.1f} | SLA: {res['sla_rate']*100:.1f}% | Active: {res['active_nodes']}/{n}")

        for dr_flag, name in [(False, "PPO_v2"), (True, "PPO_v2_DR")]:
            vec = DummyVecEnv([lambda i=i: ScalableEdgeEnvV2(num_nodes=n, dr=dr_flag, seed=42 + i) for i in range(4)])
            model = PPO("MlpPolicy", vec, learning_rate=3e-4, ent_coef=0.02, seed=42, verbose=0)
            model.learn(total_timesteps=60_000)
            res = eval_policy(eval_env, model=model)
            rows.append({"num_nodes": n, "method": name, **res})
            print(f"  {name:12s} | ACT: {res['mean_act']:.1f} ± {res['ci_95']:.1f} | SLA: {res['sla_rate']*100:.1f}% | Active: {res['active_nodes']}/{n} | TopShare: {res['top_node_share']*100:.1f}%")

    pd.DataFrame(rows).to_csv("results_v2/v2_scalability.csv", index=False)
    print("\nSaved results to results_v2/v2_scalability.csv")


if __name__ == "__main__":
    main()
