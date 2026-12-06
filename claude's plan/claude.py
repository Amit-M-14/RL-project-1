"""
Starter RL project: Q-learning on Gymnasium's Taxi-v3.

Install:  pip install gymnasium numpy matplotlib
Run:      python taxi_q_learning.py

The agent is a taxi on a 5x5 grid. It must drive to the passenger, pick them
up, drive to the destination, and drop them off.
Rewards: -1 per step, +20 for a correct drop-off, -10 for an illegal pickup/drop-off.
"""
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

# ---------- 1. Environment ----------
env = gym.make("Taxi-v3")
n_states = env.observation_space.n    # 500 discrete states
n_actions = env.action_space.n        # 6 actions (4 moves, pickup, dropoff)

# ---------- 2. Hyperparameters ----------
alpha = 0.1          # learning rate: how fast new info overwrites old
gamma = 0.99         # discount: how much future reward matters
epsilon = 1.0        # exploration rate: start fully random...
epsilon_min = 0.05   # ...and decay to mostly greedy
epsilon_decay = 0.9995
episodes = 10_000

# ---------- 3. Q-table: expected return for each (state, action) ----------
Q = np.zeros((n_states, n_actions))
rewards_log = []

# ---------- 4. Training loop ----------
for ep in range(episodes):
    state, _ = env.reset()
    done, total_reward = False, 0

    while not done:
        # epsilon-greedy: explore randomly, otherwise exploit the best known action
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state])

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Q-learning update (the heart of the algorithm):
        # Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
        best_next = 0 if terminated else np.max(Q[next_state])
        Q[state, action] += alpha * (reward + gamma * best_next - Q[state, action])

        state = next_state
        total_reward += reward

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    rewards_log.append(total_reward)

    if (ep + 1) % 1000 == 0:
        print(f"Episode {ep+1:>5} | avg reward (last 1000): {np.mean(rewards_log[-1000:]):7.2f} | epsilon: {epsilon:.3f}")

# ---------- 5. Evaluate the learned (greedy) policy ----------
def evaluate(n_episodes=100):
    eval_env = gym.make("Taxi-v3")
    totals = []
    for _ in range(n_episodes):
        s, _ = eval_env.reset()
        done, total = False, 0
        while not done:
            a = np.argmax(Q[s])
            s, r, term, trunc, _ = eval_env.step(a)
            done = term or trunc
            total += r
        totals.append(total)
    return np.mean(totals)

print(f"\nGreedy policy, average reward over 100 episodes: {evaluate():.2f}")

# ---------- 6. Learning curve ----------
window = 200
smooth = np.convolve(rewards_log, np.ones(window) / window, mode="valid")
plt.plot(smooth)
plt.xlabel("Episode")
plt.ylabel(f"Reward (moving avg, window={window})")
plt.title("Q-learning on Taxi-v3")
plt.savefig("learning_curve.png", dpi=150)
print("Saved learning_curve.png")

# ---------- 7. Watch the trained agent (optional) ----------
# demo = gym.make("Taxi-v3", render_mode="human")
# s, _ = demo.reset()
# done = False
# while not done:
#     s, r, term, trunc, _ = demo.step(np.argmax(Q[s]))
#     done = term or trunc