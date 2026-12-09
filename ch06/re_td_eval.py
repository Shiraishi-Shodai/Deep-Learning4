import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
# from common.utils import greedy_probs
import numpy as np
from collections import defaultdict
from common.gridworld import GridWorld

class TDAgent:
    def __init__(self):
        self.gamma = 0.9
        self.alpha = 0.01
        self.epsilon = 0.1
        random_probs = {0: 0.25, 1: 0.25, 2:0.25, 3:0.25}
        self.pi = defaultdict(lambda: random_probs)
        self.V = defaultdict(lambda: 0)
        
    def get_action(self, state):
        action_probs = self.pi[state]
        actions = list(action_probs.keys())
        probs = list(action_probs.values())
        return np.random.choice(actions, p=probs)
    
    def eval(self, state, reward, next_state, done):
        # ゴールにおける価値関数は常に0
        next_V = 0 if done else self.V[next_state]
        target = reward + self.gamma * next_V
        self.V[state] += (target - self.V[state]) * self.alpha

def main():
    env = GridWorld()
    agent = TDAgent()
    episodes = 1000
    
    for episode in range(episodes):
        state = env.reset()
        while True:
            action = agent.get_action(state)
            next_state, reward, done = env.step(action)
            agent.eval(state, reward, next_state, done)

            if done:
                break
        
            state = next_state
    
    env.render_V(agent.V)
    
if __name__ == "__main__":
    main()