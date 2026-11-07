import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from common.gridworld import GridWorld
from collections import defaultdict
import numpy as np

class RandomMcAgent:
    def __init__(self, gamma):
        self.gamma = gamma
        self.memory = []
        self.V = defaultdict(lambda: 0)
        self.pi = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25})
        self.cnts = defaultdict(lambda: 0)
    
    def get_action(self, state):
        action_probs = list(self.pi[state].values())
        actions = list(self.pi[state].keys())
        action = np.random.choice(actions, p=action_probs)
        return action
    
    def add(self, state, action, reward):
        data = (state, action, reward)
        self.memory.append(data)

    def reset(self):
        self.memory.clear()
    
    def eval(self):
        G = 0
        for data in reversed(self.memory):
            state, action, reward = data
            G = reward + gamma * G
            self.cnts[state] += 1
            self.V[state] += (G - self.V[state]) / self.cnts[state]


if __name__ == "__main__":
    episodes = 1000
    gamma = 0.9
    
    env = GridWorld()
    agent = RandomMcAgent(gamma)
    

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
    
    env.render_V(agent.V)