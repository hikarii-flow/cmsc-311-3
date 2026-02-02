import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import time

SEED = 42
EPISODES = 600  # Training episodes
BATCH_SIZE = 128  # Mini-batch drawn each step
GAMMA = 0.99  # Discount factor (weight on future rewards)
EPSILON_START = 1.0  # Exploration rate at episode 0 (fully random)
EPSILON_END = 0.01  # Floor exploration rate
EPSILON_DECAY = 0.995  # Multiplicative decay applied per episode
LEARNING_RATE = 1e-3  # Adam step size
REPLAY_BUFFER_SIZE = 10_000  # Max transitions stored in the ring buffer
TARGET_UPDATE_FREQ = 10  # Hard-copy policy → target every N episodes
HIDDEN_SIZES = [128, 128]  # Two hidden layers
SOLVE_THRESHOLD = 195  # Gymnasium "solved" = 100-ep average ≥ 195


# ─────────────────────────────────────────────────────────────────────────────
# SEEDING — lock every RNG for reproducibility
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIENCE REPLAY BUFFER
# Randomly sampling past transitions decorrelates successive gradient updates,
# which is critical for stable training with function-approximator Q-learning.
# ─────────────────────────────────────────────────────────────────────────────
class ReplayBuffer:
    """Fixed-capacity ring buffer storing (s, a, r, s', done) tuples."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action: int, reward: float, next_state, done: float) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """Return a random mini-batch as PyTorch tensors ready for the device."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ─────────────────────────────────────────────────────────────────────────────
# DQN NEURAL NETWORK
# Maps a 4-d observation to 2 Q-values (one per action).
# ReLU activations give the non-linearity needed to approximate the
# non-linear Q-function over the continuous state space.
# ─────────────────────────────────────────────────────────────────────────────
class DQN(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list):
        super().__init__()
        layers: list = []
        prev = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        # Output layer has NO activation — Q-values are unbounded reals
        layers.append(nn.Linear(prev, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# DQN AGENT
# Bundles the policy network, target network, buffer, and training logic.
#
# Design rationale (inline with source material):
#   - Epsilon-greedy balances exploration with exploitation
#     (source.txt Ch 2 L6; Sutton & Barto, 2018).
#   - A frozen target network computes Bellman targets; hard-copying
#     policy → target every TARGET_UPDATE_FREQ episodes prevents the
#     "moving target" instability (Mnih et al., 2015).
#   - Huber (smooth-L1) loss is more robust to large early-training
#     Q-value errors than MSE.
# ─────────────────────────────────────────────────────────────────────────────
class DQNAgent:
    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden_sizes,
        lr,
        gamma,
        buffer_size,
        batch_size,
        target_update_freq,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.action_dim = action_dim

        # Policy (online) network — trained every step
        self.policy_net = DQN(obs_dim, action_dim, hidden_sizes).to(self.device)
        # Target network — frozen copy, updated periodically
        self.target_net = DQN(obs_dim, action_dim, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size)

    # action selection
    def select_action(self, state, epsilon: float) -> int:
        """Epsilon-greedy: random with prob ε, else pick the highest Q-value."""
        if random.random() < epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            q = self.policy_net(torch.FloatTensor(state).unsqueeze(0).to(self.device))
            return q.argmax(dim=1).item()

    # store one transition
    def store(self, state, action, reward, next_state, done) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)

    # one gradient step
    def learn(self):
        """
        Sample a mini-batch, compute the Bellman target with the target network,
        and backpropagate through the policy network only.
        Returns the scalar loss (or None if the buffer is still filling).
        """
        if len(self.replay_buffer) < self.batch_size:
            return None  # not enough data yet

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        # Move tensors to the active device
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Q(s, a) for the actions that were actually taken
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Bellman target:  r + γ · max_a' Q_target(s', a')
        # Terminal states contribute zero future reward (multiplied by 0)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1)[0]
            target_q = rewards + (1.0 - dones) * self.gamma * next_q

        # Huber loss — less sensitive to outlier Q-errors than MSE
        loss = nn.functional.smooth_l1_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    # hard-copy policy weights into the target network
    def update_target(self) -> None:
        self.target_net.load_state_dict(self.policy_net.state_dict())


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train():
    set_seed(SEED)
    env = gym.make("CartPole-v1")

    obs_dim = env.observation_space.shape[0]  # 4
    action_dim = env.action_space.n  # 2

    agent = DQNAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_sizes=HIDDEN_SIZES,
        lr=LEARNING_RATE,
        gamma=GAMMA,
        buffer_size=REPLAY_BUFFER_SIZE,
        batch_size=BATCH_SIZE,
        target_update_freq=TARGET_UPDATE_FREQ,
    )

    epsilon = EPSILON_START
    rewards_history = []
    losses_history = []
    solved_at = None
    t0 = time.time()

    print("=" * 62)
    print("   CartPole DQN Agent — Training")
    print("=" * 62)
    print(f"   Device   : {agent.device}")
    print(f"   Episodes : {EPISODES}  |  Batch size : {BATCH_SIZE}")
    print(
        f"   γ = {GAMMA}  |  ε : {EPSILON_START} → {EPSILON_END}"
        f"  (decay {EPSILON_DECAY})"
    )
    print("=" * 62)

    for ep in range(EPISODES):
        state, _ = env.reset(seed=SEED + ep)
        total_reward = 0.0
        ep_losses = []
        done = False

        # interact with environment until episode ends
        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Only 'terminated' (pole fell / cart off-screen) zeros future Q;
            # 'truncated' (500-step limit) does NOT — the episode could have
            # continued, so we preserve the future-reward term.
            agent.store(state, action, reward, next_state, float(terminated))

            loss = agent.learn()
            if loss is not None:
                ep_losses.append(loss)

            state = next_state
            total_reward += reward

        # end-of-episode bookkeeping
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        if (ep + 1) % TARGET_UPDATE_FREQ == 0:
            agent.update_target()

        rewards_history.append(total_reward)
        avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        losses_history.append(avg_loss)

        # Rolling average & solve check
        if len(rewards_history) >= 100:
            roll_avg = float(np.mean(rewards_history[-100:]))
            if roll_avg >= SOLVE_THRESHOLD and solved_at is None:
                solved_at = ep + 1
                print(
                    f"\n   ✓ SOLVED at episode {solved_at}  "
                    f"(100-ep avg = {roll_avg:.1f})\n"
                )
        else:
            roll_avg = float(np.mean(rewards_history))

        # Print every 50 episodes
        if (ep + 1) % 50 == 0:
            print(
                f"   Ep {ep+1:>4d} | Reward {total_reward:>6.0f} | "
                f"Avg100 {roll_avg:>6.1f} | ε {epsilon:.4f} | "
                f"Loss {avg_loss:.4f}"
            )

    elapsed = time.time() - t0
    print("=" * 62)
    print(f"   Training complete in {elapsed:.1f} s")
    if solved_at:
        print(f"   Environment solved at episode {solved_at}")
    print("=" * 62)
    env.close()

    # visualise & persist
    plot_results(rewards_history, losses_history)

    path = "cartpole_dqn.pth"
    torch.save(agent.policy_net.state_dict(), path)
    print(f"\n   Model saved → '{path}'")

    return agent


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────────────────────
def plot_results(rewards: list, losses: list) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CartPole DQN — Training Metrics", fontsize=14, fontweight="bold")

    # Left panel: episode rewards
    ax = axes[0]
    ax.plot(rewards, alpha=0.25, color="steelblue", label="Episode reward")
    if len(rewards) >= 100:
        roll = np.convolve(rewards, np.ones(100) / 100, mode="valid")
        ax.plot(
            range(99, len(rewards)),
            roll,
            color="darkorange",
            linewidth=2.2,
            label="100-ep avg",
        )
    ax.axhline(
        SOLVE_THRESHOLD,
        color="green",
        linestyle="--",
        label=f"Solve threshold ({SOLVE_THRESHOLD})",
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Episode Rewards")
    ax.legend()
    ax.grid(alpha=0.3)

    # Right panel: training loss
    ax = axes[1]
    ax.plot(losses, alpha=0.25, color="coral", label="Episode avg loss")
    if len(losses) >= 50:
        roll_l = np.convolve(losses, np.ones(50) / 50, mode="valid")
        ax.plot(
            range(49, len(losses)),
            roll_l,
            color="darkred",
            linewidth=2.2,
            label="50-ep avg",
        )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Huber Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_metrics.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("   Plot saved → 'training_metrics.png'")


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION — greedy policy, zero exploration noise
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(agent: DQNAgent, n_episodes: int = 10) -> list:
    env = gym.make("CartPole-v1")
    scores = []
    print(f"\n   Evaluating greedy policy over {n_episodes} episodes …")
    for i in range(n_episodes):
        state, _ = env.reset()
        total = 0.0
        done = False
        while not done:
            # ε = 0 → always pick the action with the highest Q-value
            action = agent.select_action(state, epsilon=0.0)
            state, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += r
        scores.append(total)
        print(f"     Episode {i+1:>2d} : reward = {total:.0f}")
    env.close()
    print(f"   Mean = {np.mean(scores):.1f}  |  Std = {np.std(scores):.1f}")
    return scores


if __name__ == "__main__":
    agent = train()
    evaluate(agent)
