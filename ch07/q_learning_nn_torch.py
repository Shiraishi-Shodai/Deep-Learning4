import os, sys; sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # for importing the parent dirs
import matplotlib.pyplot as plt
import numpy as np
from common.gridworld import GridWorld
import torch
from torch import nn as nn
from torch.optim import Adam
from torch import functional as F
from tqdm import tqdm

def one_hot(state, device):
    HEIGHT, WIDTH = 3, 4
    vec = torch.zeros(
        HEIGHT * WIDTH,
        dtype=torch.float32,
        device=device
    )

    y, x = state
    idx = WIDTH * y + x
    vec[idx] = 1.0

    return vec.reshape(1, -1)

class QNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, out_dim):
        super().__init__()
        self.l1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.l2 = nn.Linear(hidden_dim, out_dim)
        
    def forward(self, x):
        x = self.relu1(self.l1(x))
        x = self.l2(x)
        return x
    
class QLearningAgent:
    def __init__(self, qnet_dims, device):
        self.gamma = 0.9
        self.lr = 0.03
        self.epsilon = 0.1
        self.action_size = 4
        self.device = device
        
        input_dim, hidden_dim, out_dim = qnet_dims
        self.qnet = QNet(*qnet_dims).to(device=self.device)
        self.optimizer = Adam(lr=0.01, params=self.qnet.parameters())
        self.loss_fn = nn.MSELoss()

    def get_action(self, state_vec):
        if torch.randn((1, )).item() < self.epsilon:
            return torch.randint(0, self.action_size, (1, )).item()

        with torch.no_grad():
            qs = self.qnet(state_vec)
            return qs.argmax().item()
        
    def update(self, state, action, reward, next_state, done):
        done = int(done)
        
        with torch.no_grad():
            next_qs = self.qnet(next_state)
            next_q = next_qs.max(dim=1).values
        
        target = reward + (1 - done) * self.gamma * next_q
        qs = self.qnet(state)
        q = qs[:, action]
        
        loss = self.loss_fn(target, q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.detach().item()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
env = GridWorld()
agent = QLearningAgent((12, 100, 4), device)

episodes = 1000
loss_history = []

for episode in tqdm(range(episodes),
                    desc="episodes!"):
    state = env.reset()
    state = one_hot(state, device)
    total_loss, cnt = 0, 0
    done = False
    
    while not done:
        action = agent.get_action(state)
        next_state, reward, done = env.step(action)
        next_state = one_hot(next_state, device)
        
        loss = agent.update(state, action, reward, next_state, done)
        total_loss += loss
        cnt += 1
        state = next_state
    
    average_loss = total_loss / cnt
    loss_history.append(average_loss)

plt.xlabel('episode')
plt.ylabel('loss')
plt.plot(range(len(loss_history)), loss_history)
plt.show()

# visualize
agent.qnet.eval()
Q = {}

with torch.no_grad():
    for state in env.states():
        state_vec = one_hot(state, device)
        for action in env.action_space:
            q = agent.qnet(state_vec)[:, action]
            Q[state, action] = float(q)
            print(float(q))
env.render_Q(Q)