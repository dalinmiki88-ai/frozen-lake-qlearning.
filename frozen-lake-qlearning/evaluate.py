"""
evaluate.py
===========
Policy extraction (Part D) and evaluation of the trained agent (Part E).

Running this file as a script loads the Q-table saved by train.py, prints the
learned policy in grid form, and evaluates the greedy policy over at least 100
episodes, reporting success rate, average reward, failures and successes.

Author: Michael Fosu
Course: DSCD 614 - Reinforcement Learning (University of Ghana)
"""

import json
import os

import numpy as np

from environment import FrozenLakeEnv
from agent import QLearningAgent

RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# Part D: policy extraction and display
# ---------------------------------------------------------------------------
def extract_policy(agent):
    """Return the greedy action for every state (the learned deterministic policy)."""
    return agent.get_policy()


def render_policy(env, agent):
    """
    Render the learned policy as an arrow grid.

    Non-terminal tiles (S, F) show the recommended action (arrow); Holes show
    'H' and the Goal shows 'G'.
    """
    policy = extract_policy(agent)
    lines = []
    for r in range(env.n_rows):
        symbols = []
        for c in range(env.n_cols):
            s = env.to_state(r, c)
            tile = env.desc[r, c]
            if tile == "H":
                symbols.append("H")
            elif tile == "G":
                symbols.append("G")
            else:  # 'S' or 'F' -> non-terminal, show the action
                symbols.append(env.ARROWS[int(policy[s])])
        lines.append("  ".join(symbols))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Part E: evaluation
# ---------------------------------------------------------------------------
def evaluate(env, agent, n_episodes=100, max_steps=200, greedy=True):
    """
    Run the (greedy) policy for ``n_episodes`` episodes and collect metrics.

    Returns
    -------
    dict with keys:
        success_rate (%), avg_reward, failures, successes, n_episodes,
        avg_steps_success (mean steps on successful runs).
    """
    successes = 0
    episode_rewards = []
    success_steps = []
    policy = agent.get_policy()  # deterministic greedy policy = argmax_a Q(s,a)

    for _ in range(n_episodes):
        state = env.reset()
        ep_reward = 0.0
        t = 0
        for t in range(max_steps):
            action = int(policy[state]) if greedy else agent.select_action(state)
            state, reward, done, info = env.step(action)
            ep_reward += reward
            if done:
                if info["tile"] == "G":
                    successes += 1
                    success_steps.append(t + 1)
                break
        episode_rewards.append(ep_reward)

    return {
        "n_episodes": n_episodes,
        "success_rate": 100.0 * successes / n_episodes,
        "avg_reward": float(np.mean(episode_rewards)),
        "successes": successes,
        "failures": n_episodes - successes,
        "avg_steps_success": float(np.mean(success_steps)) if success_steps else None,
    }


def trace_greedy_path(env, agent, max_steps=200):
    """Return the sequence of states visited by the greedy policy from the start."""
    policy = agent.get_policy()
    state = env.reset()
    path = [state]
    for _ in range(max_steps):
        action = int(policy[state])
        state, _, done, _ = env.step(action)
        path.append(state)
        if done:
            break
    return path


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    q_path = os.path.join(RESULTS_DIR, "q_table.npy")
    if not os.path.exists(q_path):
        raise FileNotFoundError(
            f"{q_path} not found. Run `python train.py` first.")

    env = FrozenLakeEnv(seed=0)
    agent = QLearningAgent(env.n_states, env.n_actions)
    agent.load(q_path)

    # --- Part D: learned policy -----------------------------------------
    print("=" * 44)
    print("LEARNED POLICY (Part D)")
    print("=" * 44)
    print(render_policy(env, agent))

    path = trace_greedy_path(env, agent)
    print("\nGreedy path from start (state indices):")
    print("  " + " -> ".join(str(s) for s in path))
    print(f"  Path length: {len(path) - 1} steps "
          f"(optimal safe path = 14 steps)")

    # --- Part E: evaluation ---------------------------------------------
    print("\n" + "=" * 44)
    print("EVALUATION (Part E) - 100 greedy episodes")
    print("=" * 44)
    metrics = evaluate(env, agent, n_episodes=100)
    print(f"  Success Rate : {metrics['success_rate']:.1f}%")
    print(f"  Average Reward : {metrics['avg_reward']:.3f}")
    print(f"  Successful Runs : {metrics['successes']}")
    print(f"  Failures : {metrics['failures']}")
    if metrics["avg_steps_success"] is not None:
        print(f"  Avg steps (successful runs): "
              f"{metrics['avg_steps_success']:.1f}")

    # Persist results.
    out = {
        "policy_grid": render_policy(env, agent),
        "greedy_path": [int(s) for s in path],
        "evaluation": metrics,
    }
    with open(os.path.join(RESULTS_DIR, "evaluation.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "policy.txt"), "w") as f:
        f.write(render_policy(env, agent) + "\n")
    print(f"\nResults written to ./{RESULTS_DIR}/evaluation.json and policy.txt")

    return metrics


if __name__ == "__main__":
    main()
