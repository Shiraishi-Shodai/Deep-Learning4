if "__file__" in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from common.gridworld import GridWorld
from collections import defaultdict
import numpy as np

class RandomAgent:
    def __init__(self):
        self.gamma = 0.9
        self.action_size = 4
        
        random_actions = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
        self.pi = defaultdict(lambda :random_actions)
        self.V = defaultdict(lambda : 0)
        self.cnts = defaultdict(lambda: 0)
        self.memory = []

    def get_action(self, state):
        action_probs = self.pi[state]
        actions = list(action_probs.keys())
        probs = list(action_probs.values())
        return np.random.choice(actions, p=probs)
    
    def add(self, state, action, reward):
        data = (state, action, reward)
        self.memory.append(data)

    def reset(self):
        self.memory.clear()
        
    def eval(self):
        G = 0
        for data in reversed(self.memory):
            state, action, reward = data
            G = self.gamma * G + reward
            self.cnts[state] += 1
            self.V[state] += (G - self.V[state]) / self.cnts[state]

env = GridWorld()
agent = RandomAgent()

episodes = 1000
for episode in range(episodes):
    state = env.reset()
    agent.reset()
    
    while True:
        action = agent.get_action(state)
        next_state, reward, done = env.step(action)
        agent.add(state, action, reward)

        if done:
            agent.eval()
            break
        
        state = next_state

env.render_V(agent.V, filename="monte_carlo_policy_eval.png")
# memory = []
# data1 = ((0, 0), 0, 1)
# data2 = ((0, 1), 3, 2)
# data3 = ((0, 0), 0, 5)
# data4 = ((0, 1), 3, 10)
# memory.append(data1)
# memory.append(data2)
# memory.append(data3)
# memory.append(data4)

# G = 0
# V = defaultdict(lambda: 0)
# cnts = defaultdict(lambda: 0)

# for data in reversed(memory):
#     state, action, reward = data
#     cnts[state] += 1
#     G = 0.9 * G + reward
#     V[state] += (G - V[state]) / cnts[state]
    
# print(G)
# print(V)
# print(cnts)