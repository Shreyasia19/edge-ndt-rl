import gymnasium as gym
import numpy as np
from gymnasium import spaces
from rl_agent.env import EdgeComputingEnv


class EdgeComputingEnvV2(gym.Wrapper):
    """
    v2 Environment Wrapper over EdgeComputingEnv:
    1. Adds source-node locality (one-hot appended to obs; local execution = 0 tx delay).
    2. Calibrates compute vs transmission ratio into [0.2, 5.0] so Node 3 is not unconditionally dominant.
    3. Adds queue congestion backpressure so overloading one node degrades completion time.
    4. Rescales SLA deadlines to a realistic multiple of median task completion time.
    """

    def __init__(
        self,
        twin_mode: bool = True,
        volatility: str = "normal",
        tasks_per_episode: int = 20,
        num_nodes: int = 8,
        compute_scale: float = 12.0,
        tx_scale: float = 0.0025,
        queue_decay: float = 0.65,
        deadline_multiplier: float = 1.45,
        lambda_sla: float = 1.5,
        seed: int = 42,
        **kwargs,
    ):
        base_env = EdgeComputingEnv(
            twin_mode=twin_mode,
            volatility=volatility,
            tasks_per_episode=tasks_per_episode,
            num_nodes=num_nodes,
            seed=seed, model_path="digital_twin/saved_models/twin_best.pt",
            **kwargs,
        )
        super().__init__(base_env)
        self.num_nodes = num_nodes
        self.compute_scale = compute_scale
        self.tx_scale = tx_scale
        self.queue_decay = queue_decay
        self.deadline_multiplier = deadline_multiplier
        self.lambda_sla = lambda_sla

        # Node capacities (Mcps) & bandwidths (Mbps) matching Table 5.3 ranges
        self.node_caps = np.array([44.0, 52.0, 38.0, 64.17, 41.0, 57.0, 34.65, 48.0], dtype=np.float32)[:num_nodes]
        self.node_bws = np.array([9.5, 12.0, 6.5, 16.11, 8.0, 11.0, 5.19, 10.0], dtype=np.float32)[:num_nodes]
        if volatility == "low_bandwidth":
            self.node_bws = self.node_bws * 0.3

        base_dim = self.env.observation_space.shape[0]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(base_dim + num_nodes,),
            dtype=np.float32,
        )
        self.source_node = 0
        self.node_queues = np.zeros(num_nodes, dtype=np.float32)

    def _augment_obs(self, obs):
        src_oh = np.zeros(self.num_nodes, dtype=np.float32)
        src_oh[self.source_node] = 1.0
        # Inject normalized queue state into slots [8:16] if present
        obs = np.asarray(obs, dtype=np.float32).copy()
        if obs.shape[0] >= 16:
            obs[8:8 + self.num_nodes] = np.clip(self.node_queues / 100.0, 0.0, 1.0)
        return np.concatenate([obs, src_oh]).astype(np.float32)

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.node_queues = np.zeros(self.num_nodes, dtype=np.float32)
        self.source_node = int(self.np_random.integers(0, self.num_nodes))
        return self._augment_obs(obs), info

    def _estimate_task_times(self, action, cpu_demand, data_size, is_online):
        cap = self.node_caps[action]
        bw = self.node_bws[action]
        compute_time = (cpu_demand / cap) * self.compute_scale
        # Zero transmission delay if executed locally on source node
        tx_time = 0.0 if action == self.source_node else (data_size / max(bw, 0.5)) * self.tx_scale * 1000.0
        queue_wait = float(self.node_queues[action])
        offline_pen = 60.0 if not is_online else 0.0
        total = compute_time + tx_time + queue_wait + offline_pen
        return compute_time, tx_time, queue_wait, total

    def step(self, action: int):
        action = int(action)
        obs, _, terminated, truncated, info = self.env.step(action)

        # Extract task CPU/data from info or fallback to realistic Alibaba trace ranges
        cpu_demand = float(info.get("cpu_demand", self.np_random.uniform(100.0, 900.0)))
        data_size = float(info.get("data_size", self.np_random.uniform(100.0, 900.0)))
        is_online = bool(obs[16 + action] > 0.5) if len(obs) >= 24 else True

        compute_time, tx_time, queue_wait, completion_time = self._estimate_task_times(
            action, cpu_demand, data_size, is_online
        )

        # Update queue backpressure across all nodes
        self.node_queues = np.maximum(0.0, self.node_queues * self.queue_decay)
        self.node_queues[action] += compute_time * 0.85

        # Rescaled SLA deadline based on median expected execution
        baseline_ct = (cpu_demand / float(np.mean(self.node_caps))) * self.compute_scale + (
            (data_size / float(np.mean(self.node_bws))) * self.tx_scale * 500.0
        )
        sla_deadline = baseline_ct * self.deadline_multiplier
        sla_violated = completion_time > sla_deadline

        reward = -(completion_time / 100.0) - (self.lambda_sla if sla_violated else 0.0)

        info.update({
            "completion_time": completion_time,
            "compute_time": compute_time,
            "tx_time": tx_time,
            "queue_wait": queue_wait,
            "sla_violated": sla_violated,
            "source_node": self.source_node,
            "is_local": action == self.source_node,
        })

        self.source_node = int(self.np_random.integers(0, self.num_nodes))
        return self._augment_obs(obs), float(reward), terminated, truncated, info
