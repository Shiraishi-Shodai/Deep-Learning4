from collections import defaultdict
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from common.gridworld import GridWorld
import numpy as np

def greedy_probs(Q, state, epsilon=0, action_size=4):
    qs = [Q[state, action] for action in range(action_size)]
    max_action = np.argmax(qs)

    base_probs = epsilon / action_size
    action_probs = {action: base_probs for action in range(action_size)}
    action_probs[max_action] += (1 - epsilon)
    return action_probs

class McRandomAgent:
    def __init__(self):
        self.gamma = 0.9
        self.pi = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25})
        self.Q = defaultdict(lambda : 0)
        self.memory = []
        # self.cnts = defaultdict(lambda: 0)
        self.alpha = 0.5
        self.epsilon = 0.1

    def get_action(self, state):
        actions = list(self.pi[state].keys())
        action_probs = list(self.pi[state].values())
        action = np.random.choice(actions, p=action_probs)
        return action

    def add(self, state, action, reward):
        data = (state, action, reward)
        self.memory.append(data)
    
    def reset(self):
        self.memory.clear()
    
    def update(self):
        G = 0
        for data in reversed(self.memory):
            state, action, reward = data
            action_key = (state, action)
            G = reward + self.gamma * G
            # self.cnts[action_key] += 1
            # self.Q[action_key] += (G - self.Q[action_key]) / self.cnts[action_key]
            self.Q[action_key] += (G - self.Q[action_key]) * self.alpha
            self.pi[state] = greedy_probs(self.Q, state, self.epsilon)
        
if __name__ == "__main__":
    env = GridWorld()
    agent = McRandomAgent()
    episodes = 10000

    for episode in range(episodes):
        state = env.reset()
        agent.reset()
        
        while True:
            action = agent.get_action(state)
            next_state, reward, done = env.step(action)
            agent.add(state, action, reward)
            if done:
                agent.update()
                break

            state = next_state
    
    env.render_Q(agent.Q)
            