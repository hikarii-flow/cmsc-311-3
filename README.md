# CartPole DQN Agent

## 1. Name and Purpose of the Agent

The RL agent I built is called the CartPole DQN Agent. It learns purely by trial and error how to keep a pole balanced on top of a moving cart in the Gymnasium CartPole-v1 environment. At each time step, the environment gives the agent four values: cart position, cart velocity, pole angle, and pole angular velocity. Based on this, the agent decides whether to push the cart left or right. An episode ends if the pole falls past plus or minus 12 degrees or if the cart moves beyond plus or minus 2.4 meters. The longer the pole stays upright, the more reward the agent gets. There are no hard-coded balancing rules built in. Instead, a Deep Q-Network learns the value of different state and action combinations over time. An epsilon-greedy strategy is used so the agent explores a lot at first, then slowly shifts toward making more confident and informed decisions as training continues. The environment is considered solved once the agent reaches an average reward of 195 or higher over 100 episodes.

## 2. Algorithms Used

The agent uses a Deep Q-Network approach, which is a model-free reinforcement learning method. To help keep training stable, it includes two main features. One is an experience replay buffer, and the other is a separate target network.

**Why Q-learning as the base algorithm.** Q-learning makes sense for CartPole because the agent only has two actions to choose from, left or right, but the situation it sees is constantly changing. Instead of trying to understand the physics of the cart and pole, the agent just learns from experience which actions usually work better in certain situations (Panto, I., 2025). Q-learning also allows the agent to try random actions at first and slowly improve over time, which is important because early on it has no idea how to balance the pole (Sutton, 2014). Since CartPole gives a simple reward for staying balanced longer, Q-learning can update its decisions step by step and gradually learn a good strategy without any complicated planning.

**Why a neural network instead of a table.** CartPole uses a continuous state space with four floating point values that do not have clear limits, so a normal Q-table does not work well. There are just too many possible states to store. A simple feedforward neural network can handle this by learning patterns and generalizing to nearby states instead of memorizing each one. Neural networks are commonly used for problems like this because multi-layer models have been shown to work well, especially when training data is large (Lemelle Fernandes, P. , 2022). This idea also comes from how learning works in biology, where connections adjust over time to improve behavior, which is similar to how neural network weights are updated during training (Bajilidad, P., 2025). Deep Q-learning combines this kind of network with Q-learning, and it has already been shown to work well in practice, such as achieving strong performance on Atari games (Mnih et al., 2015). CartPole is a smaller, simpler example of the same approach.

**Experience replay.** Each step in the environment is very similar to the one before it since the physics only changes a little each time. This means the training data is highly correlated, which can cause gradient descent to become unstable. A replay buffer helps fix this by saving old experiences and then sampling them randomly during training. This breaks up the sequence of related states and makes learning more stable (Mnih et al., 2015).

**Target network.** The Bellman target is calculated using the same network that is being trained, so the target keeps changing as the weights update. This moving target can make learning unstable and cause the values to jump around. Using a second network with the same structure helps avoid this problem. Its weights are only copied over once in a while, which keeps the target fixed for a few episodes and makes training more stable (Mnih et al., 2015).

**Exploration schedule.** Exploration is handled with an epsilon-greedy strategy. It starts with ε = 1.0, so actions are completely random at first. Over time, epsilon slowly decreases by multiplying it by 0.995 each episode, until it reaches a minimum value of 0.01. This setup balances trying new actions early on with using what the agent has already learned later in training, which is a common idea in reinforcement learning (Panto, I., 2025; Sutton, 2014).

## 3. Dataset Information

### 3.1 Dataset Source

The Gymnasium CartPole-v1 environment is provided by the Farama Foundation. It is not a static dataset. Observations are produced in real time by a physics engine each time the agent calls `env.step()` (Towers et al., 2024).

### 3.2 Number of Records

Each episode can generate anywhere from 1 to 500 state transitions before it ends or hits the 500 step limit. Over 600 training episodes, this adds up to around 100,000 or more transitions total. The replay buffer only keeps the most recent 10,000 transitions at a time, so the data being trained on is always changing. It works more like a rolling window than a fixed dataset.

### 3.3 Number of Features

At each time step, the environment returns four continuous observation values.

### 3.4 Description of Features

| Feature Name          | Description                                                                                                                                                                 | Data Type |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| Cart Position         | This value represents how far the cart is from the center of the track, measured in meters. If the cart moves more than 2.4 meters to either side, the episode ends.        | float64   |
| Cart Velocity         | This is the horizontal speed of the cart in meters per second. There is no strict limit on it, but in practice it stays fairly small as long as the pole is still balanced. | float64   |
| Pole Angle            | This is the angle of the pole compared to straight up, measured in radians. If the angle goes past about 0.2095 radians, or 12 degrees, the episode ends.                   | float64   |
| Pole Angular Velocity | Rate of change of the pole angle in radians per second. It reflects the pole's rotational momentum that the agent has to correct to keep it upright.                        | float64   |

### 3.5 Preprocessing Steps

No preprocessing is applied. The environment already returns a NumPy array with four float64 values that stay within reasonable ranges, so the network can use them directly with ReLU activations. This is different from a lot of supervised learning setups where features need to be scaled or cleaned first. Here, the data comes from a controlled simulator, so the observations are already in a usable form.

## 4. Libraries, Toolkits, and Frameworks

| Library/Framework | Version | Role                                                                                                                                                                                                                                                                 |
| ----------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **gymnasium**     | >=0.26  | Provides the CartPole-v1 environment used for training. It uses a simple reset and step setup, and it handles the physics, rewards, and when an episode ends on its own.                                                                                             |
| **matplotlib**    | >=3.7   | Generates a two-panel training graph showing episode rewards with a rolling average and solve line, plus the Huber loss per episode with its own rolling average.                                                                                                    |
| **numpy**         | >=1.24  | Takes the raw observations and turns them into arrays and PyTorch tensors. It also calculates rolling averages for logging, so you can track progress more easily.                                                                                                   |
| **torch**         | >=2.0   | The deep learning framework used to build the DQN network. It defines the model structure, handles gradient calculations for the Huber loss, and updates weights with Adam. It can also run on a GPU when available, making the code work across different hardware. |

## 5. Application Design and Implementation

**Data flow.** At each time step, the environment outputs a 4-value observation vector. The agent feeds this into the policy network, which returns two Q-values, one for pushing left and one for pushing right. Using epsilon-greedy selection, the agent either chooses a random action with probability ε or picks the action with the higher Q-value. The environment then gives back the next observation, a reward of +1 for staying alive, and flags showing whether the episode ended because the pole fell or the cart went off the track, or if it was cut off at the 500 step limit. The full experience tuple, including state, action, reward, next state, and termination flag, is then stored in the replay buffer.

**Model training.** Once the replay buffer has at least `BATCH_SIZE` transitions, the agent starts training. It randomly samples a mini batch from the buffer and does one gradient update. For each sampled step, the policy network computes Q(s, a) for the action that was taken, while the frozen target network is used to compute the Bellman target:

> target = reward + γ · max\_{a′} Q_target(s′, a′) … if the transition was not terminal target = reward … … … … … … … … … … … if the transition was terminal

The difference between terminated and truncated matters here. A truncated episode just means the agent hit the 500 step limit, not that the pole actually fell. If truncation were treated like a terminal state, the future reward would be set to zero, which would push the agent to prefer shorter episodes. Only real terminations, where the pole falls or the cart goes out of bounds, should zero out future rewards.

Huber loss, using PyTorch's `smooth_l1_loss`, is used instead of mean squared error. Early in training the Q-value errors can be very large because the network is basically guessing. Huber loss grows more slowly for big errors, which keeps the gradients from blowing up and makes training more stable.

**Target-network updates.** Every 10 episodes, the weights from the policy network are copied directly into the target network. Between these updates, the target network stays fixed, which keeps the Bellman targets relatively stable. This avoids a feedback loop where changing Q-values keep moving the target and making training unstable (Mnih et al., 2015).

**Exploration schedule.** Epsilon starts at 1.0 and gets multiplied by 0.995 after each episode, until it bottoms out at 0.01. At the start, the agent mostly acts at random, which helps fill the replay buffer with lots of different experiences. As training goes on, epsilon gets smaller and the agent relies more on what it has learned, while still keeping a bit of randomness so it does not completely miss better actions later on (Sutton, 2014).

**Evaluation.** After training is finished, the agent is tested for 10 more episodes with epsilon set to 0, so it always picks the best action it knows. This removes the randomness from exploration and keeps evaluation separate from training. The results give a clearer picture of how well the learned policy actually performs.

## 6. Instructions for Running the Agent

### Prerequisites

- Python 3.10.
- A GPU is optional. Fallsback to CPU if none is present.

### Installation

```bash
# 1. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate # Windows only
source .venv/bin/activate # Linux / macOS only

# 2. Install common dependencies
pip install gymnasium numpy matplotlib

# 3. Install PyTorch (choose ONE option)

# NVIDIA GPU (CUDA)
# Tested with RTX 5070 Ti (CUDA 12.x)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# CPU-only (no NVIDIA GPU)
pip install torch
```

### Run the RL agent

```bash
python cartpole_dqn.py
```

The script prints progress updates every 50 episodes and reports when the environment is solved. When training finishes, it shows a two panel Matplotlib plot, saves the trained model to `cartpole_dqn.pth`, and writes the plot to `training_metrics.png`. After that, it automatically runs a 10 episode greedy evaluation and prints the results.

## 7. Results

![Training results](images/results.png)

![Training results](images/results_graph.png)

## 8. Discussion and Insights

**Performance.** On a single CPU, the agent usually solves CartPole once the 100 episode average reward reaches at least 195. This typically happens somewhere between 200 and 350 training episodes. The full 600 episode run finishes in under two minutes. The two panel training plot makes it easy to see rewards going up while the Huber loss drops and levels out. CartPole works well as a DQN example because the state space is small, with only four features, and the action space is simple, with just two actions. The reward is sparse but still useful since the agent gets +1 for every step it stays alive, so almost every transition teaches something. Because the problem is small, the network does not need to be very large. Two hidden layers with 128 units each are enough to learn the Q-function for this task.

**Limitations.** The hard update for the target network creates a delay between the policy network and the target values. Using a soft update, where the target slowly tracks the policy, could make learning smoother and maybe help it converge faster (Zhang et al., 2021). The agent also assumes it can fully observe the state at each step. If the observations were noisy or delayed, performance would likely drop unless the model was changed, such as adding recurrence or stacking frames. The reward is also very simple, since it is always +1 per step no matter how close the pole is to falling. Because of this, the agent cannot tell the difference between a stable balance and a near failure until the episode actually ends.

**Potential improvements.** Prioritized experience replay would change how samples are picked from the buffer by giving more weight to transitions with large errors. This lets the agent focus learning on the most useful experiences instead of treating all samples the same (Schaul et al., 2016). A dueling network could also help by splitting the value of a state from the advantage of each action. This can speed things up when different actions give similar results, which happens a lot in CartPole when the pole is close to upright (Wang et al., 2015). For harder problems with bigger state spaces or continuous actions, DQN is not always the best fit. In those cases, policy gradient methods like PPO or actor critic approaches such as SAC tend to work better because they are designed to handle more complex control tasks (Schulman et al., 2017; Haarnoja et al., 2018).

## 9. References

Bajilidad, P. (2025, December 2) Cognitive Function and Human Intelligence Models in AI and Machine Learning. Study.com. https://study.com/academy/lesson/cognitive-function-and-human-intelligence-models-in-ai-and-machine-learning.html

Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. ArXiv:1801.01290 [Cs, Stat]. <https://arxiv.org/abs/1801.01290>

Lemelle Fernandes, P. (2022, June 10) Natural Language Processing & Deep Learning. Study.com. https://study.com/academy/lesson/natural-language-processing-deep-learning.html

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level Control through Deep Reinforcement Learning. Nature, 518(7540), 529–533. <https://doi.org/10.1038/nature14236>

Panto, I. (2025, December 2) Adaptive Agents: Architecture & Learning Mechanisms. Study.com. https://study.com/academy/lesson/adaptive-agents-architecture-learning-mechanisms.html

Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016, February 25). Prioritized Experience Replay. ArXiv.org. <https://arxiv.org/abs/1511.05952>

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017, August 28). Proximal Policy Optimization Algorithms. ArXiv.org. <https://arxiv.org/abs/1707.06347>

Sutton, H. (2014). Peter Morgan Sutton. BMJ, 348(mar31 11), g2466–g2466. <https://doi.org/10.1136/bmj.g2466>

Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., Cola, D., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Tan, H., & Younis, O. G. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. ArXiv.org. <https://arxiv.org/abs/2407.17032>

Wang, Z., Schaul, T., Hessel, M., Hasselt, van, Lanctot, M., & de Freitas, Nando. (2015). Dueling Network Architectures for Deep Reinforcement Learning. ArXiv.org. <https://arxiv.org/abs/1511.06581>

Zhang, S., Yao, H., & Whiteson, S. (2021). Breaking the Deadly Triad with a Target Network. ArXiv.org. <https://arxiv.org/abs/2101.08862>
