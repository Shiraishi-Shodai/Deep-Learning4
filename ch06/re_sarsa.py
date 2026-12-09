import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
# from common.utils import greedy_probs
import numpy as np
from collections import defaultdict, deque
from common.gridworld import GridWorld
from tqdm import tqdm

def argmax(xs):
    max_value = max(xs)
    max_key = 0
    
    for i, x in enumerate(xs):
        if max_value == x:
            max_key = i
            
    return max_key
    
def greedy_probs(Q, state, epsilon, actions_size):
    qs = [Q[state, action] for action in range(actions_size)]
    base_prob = epsilon / actions_size
    pi = {action : base_prob for action in range(actions_size)}
    max_key = argmax(qs)
    pi[max_key] += 1 - epsilon
    return pi

class SarsaAgent:
    def __init__(self):
        self.gamma = 0.9
        self.alpha = 0.8
        self.action_size = 4
        self.epsilon = 0.1
        self.memory = deque(maxlen=2)
        random_probs = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
        self.pi = defaultdict(lambda: random_probs)
        self.Q = defaultdict(lambda: 0)
    
    def get_action(self, state):
        action_probs = self.pi[state]
        actions = list(action_probs.keys())
        probs = list(action_probs.values())
        return np.random.choice(actions, p=probs).item()
    
    def reset(self):
        self.memory.clear()
    
    def update(self, state, action, reward, done):
        self.memory.append((state, action, reward, done))
        if len(self.memory) < 2:
            return
        
        state, action, reward, done = self.memory[0]
        next_state, next_action, _, _ = self.memory[1]
        
        next_q = 0 if done else self.Q[next_state, next_action]
        target = reward + self.gamma * next_q
        print(f"==== state: {state} =======")
        print(f"Q(s,a)      : {self.Q[state, action]}")
        print(f"next_q      : {next_q}")
        self.Q[state, action] += (target - self.Q[state, action]) * self.alpha
        self.pi[state] = greedy_probs(self.Q, state, self.epsilon, self.action_size)
        print(f"Q'(s,a)      : {self.Q[state, action]}")
        print(f"state       : {state}")
        print(f"action      : {action}")
        print(f"next_state  : {next_state}")
        print(f"next_action : {next_action}")
        print(f"reward      : {reward}")
        print(f"done        : {done}")
    
env = GridWorld()
agent = SarsaAgent()
episodes = 10000

for episode in tqdm(range(episodes),
                    desc="学習中"):
    state = env.reset()
    agent.reset()
    while True:
        action = agent.get_action(state)
        next_state, reward, done = env.step(action)
        agent.update(state, action, reward, done)

        if done:
            agent.update(next_state, None, None, None)            
            break
        
        state = next_state
    
    if episode in [0, 1, 2, 3, 4, 10, 20, 30, 40] or (episode + 1) % (episodes / 10) == 0:
        env.render_Q(agent.Q)
        
env.render_Q(agent.Q)

for k, v in agent.Q.items():
    print(k, v)