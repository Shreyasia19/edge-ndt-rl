import os
import json
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_agent.env_v2 import EdgeComputingEnvV2
from gap_analysis.domain_randomization import train_dr_ppo
from gap_analysis.fine_tuning import evaluate_policy, fine_tune_on_real


def run_calibration(n_samples=500):
    env = EdgeComputingEnvV2(twin_mode=False, volatility="normal", seed=42)
    ratios, local_opt = [], []
    obs, _ = env.reset()
    for _ in range(n_samples):
        cpu = float(env.np_random.uniform(100.0, 900.0))
        dat = float(env.np_random.uniform(100.0, 900.0))
        times = [env._estimate_task_times(i, cpu, dat, True) for i in range(env.num_nodes)]
        best_node = int(np.argmin([t[3] for t in times]))
        local_opt.append(best_node == env.source_node)
        # Non-local compute/tx ratio
        remote = [t for i, t in enumerate(times) if i != env.source_node]
        comp_mean = np.mean([t[0] for t in remote])
        tx_mean = np.mean([t[1] for t in remote])
        ratios.append(comp_mean / max(tx_mean, 1e-6))
        obs, _, term, trunc, _ = env.step(best_node)
        if term or trunc:
            obs, _ = env.reset()

    mean_ratio = float(np.mean(ratios))
    local_share = float(np.mean(local_opt)) * 100.0
    print(f"[Calibration] Compute/Tx Ratio: {mean_ratio:.3f} (target: 0.2 - 5.0)")
    print(f"[Calibration] Local-Optimal Share: {local_share:.1f}% (target: 10% - 90%)")
    ok = (0.2 <= mean_ratio <= 5.0) and (10.0 <= local_share <= 90.0)
    print(f"[Calibration] Status: {'PASS' if ok else 'NEEDS TUNING'}")


def eval_heuristic(policy_name, env, n_episodes=30):
    acts, slas = [], []
    node_counts = np.zeros(env.num_nodes, dtype=int)
    rr = 0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            if policy_name == "RoundRobin":
                action = rr % env.num_nodes
                rr += 1
            else:  # Greedy (min queue)
                action = int(np.argmin(env.node_queues))
            node_counts[action] += 1
            obs, _, term, trunc, info = env.step(action)
            acts.append(info["completion_time"])
            slas.append(float(info["sla_violated"]))
            done = term or trunc
    mean_act = float(np.mean(acts))
    ci_95 = float(1.96 * np.std(acts, ddof=1) / np.sqrt(len(acts)))
    return {
        "mean_act": mean_act,
        "ci_95": ci_95,
        "sla_rate": float(np.mean(slas)),
        "active_nodes": int(np.sum(node_counts > 0)),
        "node_distribution": (node_counts / max(node_counts.sum(), 1)).tolist(),
    }


def main():
    if os.environ.get("CALIBRATE_ONLY") == "1":
        run_calibration()
        return

    os.makedirs("models", exist_ok=True)
    os.makedirs("results_v2", exist_ok=True)

    seeds = int(os.environ.get("SEEDS", "3"))
    eval_eps = int(os.environ.get("EVAL_EPISODES", "30"))
    timesteps = int(os.environ.get("TIMESTEPS", "50000"))
    conditions = ["normal", "high_churn", "low_bandwidth"]
    rows = []

    for cond in conditions:
        print(f"\n=== Condition: {cond} ===")
        real_env = EdgeComputingEnvV2(twin_mode=False, volatility=cond, seed=100)
        twin_env = EdgeComputingEnvV2(twin_mode=True, volatility=cond, seed=100)

        for h in ["RoundRobin", "Greedy"]:
            res = eval_heuristic(h, real_env, n_episodes=eval_eps)
            rows.append({"condition": cond, "method": h, "env": "real", **res})
            print(f"  {h:12s} | ACT: {res['mean_act']:.1f} ± {res['ci_95']:.1f} | SLA: {res['sla_rate']*100:.1f}% | Nodes: {res['active_nodes']}")

        for s in range(seeds):
            seed = 42 + s
            make_twin = lambda seed=seed, c=cond: EdgeComputingEnvV2(twin_mode=True, volatility=c, seed=seed)
            make_real = lambda seed=seed, c=cond: EdgeComputingEnvV2(twin_mode=False, volatility=c, seed=seed)

            # 1. Vanilla PPO in Twin
            vec_env = DummyVecEnv([lambda i=i: make_twin(seed=seed + i) for i in range(4)])
            ppo = PPO("MlpPolicy", vec_env, learning_rate=3e-4, ent_coef=0.02, seed=seed, verbose=0)
            ppo.learn(total_timesteps=timesteps)
            r_twin = evaluate_policy(ppo, twin_env, n_episodes=eval_eps)
            r_real = evaluate_policy(ppo, real_env, n_episodes=eval_eps)
            gap = (r_twin["mean_act"] - r_real["mean_act"]) / max(r_real["mean_act"], 1e-6) * 100.0
            rows.append({"condition": cond, "method": "PPO_v2", "seed": seed, "env": "real", "gap_pct": gap, **r_real})

            # 2. PPO + Domain Randomization
            dr_path = f"models/ppo_dr_{cond}_s{seed}"
            ppo_dr = train_dr_ppo(make_twin, total_timesteps=timesteps, seed=seed, save_path=dr_path)
            dr_twin = evaluate_policy(ppo_dr, twin_env, n_episodes=eval_eps)
            dr_real = evaluate_policy(ppo_dr, real_env, n_episodes=eval_eps)
            dr_gap = (dr_twin["mean_act"] - dr_real["mean_act"]) / max(dr_real["mean_act"], 1e-6) * 100.0
            rows.append({"condition": cond, "method": "PPO_v2_DR", "seed": seed, "env": "real", "gap_pct": dr_gap, **dr_real})

            # 3. PPO + DR + 500-step Real Fine-Tuning
            ft_path = f"models/ppo_dr_ft_{cond}_s{seed}"
            ppo_ft = fine_tune_on_real(dr_path, make_real, budget_steps=500, seed=seed, save_path=ft_path)
            ft_real = evaluate_policy(ppo_ft, real_env, n_episodes=eval_eps)
            ft_gap = (dr_twin["mean_act"] - ft_real["mean_act"]) / max(ft_real["mean_act"], 1e-6) * 100.0
            rows.append({"condition": cond, "method": "PPO_v2_DR_FT", "seed": seed, "env": "real", "gap_pct": ft_gap, **ft_real})

            active_ft = sum(1 for p in ft_real["node_distribution"] if p > 0.02)
            print(f"  Seed {seed} | PPO: {r_real['mean_act']:.1f} (gap {gap:+.1f}%) | DR: {dr_real['mean_act']:.1f} (gap {dr_gap:+.1f}%) | DR+FT: {ft_real['mean_act']:.1f} (nodes>=2%: {active_ft})")

    df = pd.DataFrame(rows)
    df.to_csv("results_v2/v2_comparison.csv", index=False)
    print("\nSaved results to results_v2/v2_comparison.csv")


if __name__ == "__main__":
    main()
