"""
agent.py
========
A tabular Q-Learning agent implemented from scratch.

The agent maintains a Q-table of shape (n_states, n_actions) and learns by
applying the off-policy temporal-difference update:

    Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

Exploration uses an epsilon-greedy policy. Epsilon can be held constant
(pure epsilon-greedy) or annealed over episodes (decaying epsilon-greedy),
which lets us compare the two strategies (Bonus Option C).

Author: Michael Fosu
Course: DSCD 614 - Reinforcement Learning (University of Ghana)
"""

import numpy as np


class QLearningAgent:
    """Tabular Q-Learning agent with an epsilon-greedy behaviour policy."""

    def __init__(
        self,
        n_states,
        n_actions,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.9997,
        decay_epsilon=True,
        optimistic_init=0.0,
        seed=None,
    ):
        """
        Parameters
        ----------
        n_states, n_actions : int
            Size of the discrete state and action spaces.
        alpha : float
            Learning rate (step size) in (0, 1].
        gamma : float
            Discount factor in [0, 1).
        epsilon : float
            Initial exploration rate.
        epsilon_min : float
            Lower bound on epsilon when decaying.
        epsilon_decay : float
            Multiplicative decay applied to epsilon once per episode.
        decay_epsilon : bool
            If False, epsilon is held constant (pure epsilon-greedy).
        optimistic_init : float
            Initial value for every Q(s,a). A small positive value encourages
            systematic early exploration; 0.0 reproduces the standard setup.
        seed : int or None
            Seed for the action-selection RNG (reproducibility).
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_start = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.decay_epsilon = decay_epsilon

        self.rng = np.random.default_rng(seed)
        self.Q = np.full((n_states, n_actions), float(optimistic_init), dtype=np.float64)

    # ----- Policy ---------------------------------------------------------
    def select_action(self, state, greedy=False):
        """
        Choose an action with an epsilon-greedy rule.

        When greedy=True (evaluation), the exploration term is disabled and the
        agent always exploits. Ties among the best actions are broken at random
        so that an all-zero Q-row does not bias the agent toward action 0.
        """
        if (not greedy) and (self.rng.random() < self.epsilon):
            return int(self.rng.integers(self.n_actions))
        q_row = self.Q[state]
        best_actions = np.flatnonzero(q_row == q_row.max())
        return int(self.rng.choice(best_actions))

    # ----- Learning -------------------------------------------------------
    def update(self, state, action, reward, next_state, done):
        """
        Apply the Q-Learning update and return the TD error.

        For a terminal transition there is no bootstrapped future value, so
        max_a' Q(s', a') is treated as 0.
        """
        best_next = 0.0 if done else float(self.Q[next_state].max())
        td_target = reward + self.gamma * best_next
        td_error = td_target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error
        return td_error

    def decay(self):
        """Anneal epsilon by one step (no-op for pure epsilon-greedy)."""
        if self.decay_epsilon:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ----- Inspection -----------------------------------------------------
    def get_policy(self):
        """Return the greedy action for every state as an integer array."""
        return np.argmax(self.Q, axis=1)

    def state_values(self):
        """Return V(s) = max_a Q(s, a) for every state."""
        return np.max(self.Q, axis=1)

    def save(self, path):
        """Persist the Q-table to a .npy file."""
        np.save(path, self.Q)

    def load(self, path):
        """Load a Q-table from a .npy file."""
        self.Q = np.load(path)
