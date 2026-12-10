import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from common.gridworld import GridWorld
from collections import defaultdict
from common.utils import greedy_probs

class QAgent:
    def __init__(self):
        self.gamma = 0.9
        self.alpha = 1.0
        self.epsilon = 0.1
        self.action_size = 4
        self.b = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3:0.25})
        self.pi = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3:0.25})
        self.Q = defaultdict(lambda: 0)
        
    def get_action(self, state):
        action_probs = self.b[state]
        actions = list(action_probs.keys())
        probs = list(action_probs.values())

        return np.random.choice(actions, p=probs).item()
    
    def update(self, state, action, next_state, reward, done):
        # if done:
        #     max_next_q = 0
        # else:
        #     next_qs = [self.Q[next_state, a] for a in range(self.action_size)]
        #     max_next_q = max(next_qs)

        next_qs = [self.Q[next_state, a] for a in range(self.action_size)]
        max_next_q = max(next_qs)
        
        target = reward + self.gamma * max_next_q
        answer = self.Q[state, action] + (target - self.Q[state, action]) * self.alpha
        print(f"answer: {answer} = {self.Q[state, action]} + {self.alpha} * ({reward} + {self.gamma} * {max_next_q} - {self.Q[state, action]})")
        self.Q[state, action] += (target - self.Q[state, action]) * self.alpha
        
        self.pi[state] = greedy_probs(self.Q, state, 1, self.action_size)
        self.b[state] = greedy_probs(self.Q, state, self.epsilon, self.action_size)
    
env = GridWorld()
agent = QAgent()
episodes = 1000

for episode in range(episodes):
    state = env.reset()

    while True:
        action = agent.get_action(state)
        next_state, reward, done = env.step(action)
        agent.update(state, action, next_state, reward, done)

        if done:
            break
    
        state = next_state
    
    if episode in [0, 1, 2] or (episode + 1) % (episodes / 10) == 0:
        print(f"{episode + 1}回目")
        env.render_Q(agent.Q)