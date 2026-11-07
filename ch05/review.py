import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from common.gridworld import GridWorld
from collections import defaultdict
    
def eval_onestop(pi, V, env, gamma=0.9):
    for state in env.states():
        if state == env.goal_state:
            V[state] = 0
            continue
        
        action_probs = pi[state]
        new_V = 0
        for action in env.actions():
            next_state = env.next_state(state, action)
            reward = env.reward(state, action, next_state)
            new_V += action_probs[action] * (reward + gamma * V[next_state])
        
        V[state] = new_V
    
    return V

def policy_eval(pi, V, env, gamma, threshold=0.001):
    
    while True:
        old_V = V.copy()
        V = eval_onestop(pi, V, env, gamma)
        delta = 0
        max_delta = 0
        for state in env.states():
            delta = abs(V[state] - old_V[state])
            if max_delta < delta:
                max_delta = delta
            
        if max_delta < threshold:
            break
    
    return V
            
def argmax(d):
    max_key = 0
    max_value = max(d.values())
    
    for key in d.keys():
        if max_value == d[key]:
            max_key = key

    return max_key
            
def greedy_policy(V, env, gamma):
    
    pi = {}
    for state in env.states():
        
        action_values = defaultdict(lambda : 0)
        for action in env.actions():
            next_state = env.next_state(state, action)
            reward = env.reward(state, action, next_state)
            action_values[action] = reward + gamma * V[next_state]

        action_probs = {0: 0, 1: 0, 2: 0, 3:0}
        max_key = argmax(action_values)
        action_probs[max_key] = 1.0
        pi[state] = action_probs.copy()
        
    return pi

def policy_iter(env, gamma, threshold=0.001, is_render=True):
    V = defaultdict(lambda : 0)
    pi = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3:0.25})
    
    while True:
        old_pi = pi.copy()
        V = policy_eval(pi, V, env, gamma)
        pi = greedy_policy(V, env, gamma)

        if is_render:
            env.render_V(V, pi)
            
        if old_pi == pi:
            break
    
    return V
    
def value_iter_onestep(V, env, gamma):
    for state in env.states():
        max_value = {0: 0, 1: 0, 2: 0, 3: 0}
        
        if state == env.goal_state:
            V[state] = 0
            continue
        
        for action in env.actions():
            next_state = env.next_state(state, action)
            reward = env.reward(state, action, next_state)
            max_value[action] = reward + gamma * V[next_state]
        
        V[state] = max(max_value.values())
    
    return V

def value_iter(V, env, gamma, threshold=0.001):
    while True:
        old_V = V.copy()
        V = value_iter_onestep(V, env, gamma)
        max_update_amount = 0
        for state in env.states():
            update_amount = abs(V[state] - old_V[state])
            if max_update_amount < update_amount:
                max_update_amount = update_amount
            
        if max_update_amount < threshold:
            break
    return V

if __name__ == "__main__":
    # ch04
    
    # 反復価値関数
    V = defaultdict(lambda : 0)
    pi = defaultdict(lambda: {0: 0.25, 1: 0.25, 2: 0.25, 3:0.25})
    env = GridWorld()
    gamma = 0.9
    V = policy_eval(pi, V, env, gamma)
    env.render_V(V, filename="dynamic_policy_eval.png")
    
    # 方策反復法
    # env = GridWorld()
    # gamma = 0.9
    # pi = policy_iter(env, gamma)
    # print(pi)
    
    # 価値反復法
    # V = defaultdict(lambda : 0)
    # env = GridWorld()
    # gamma = 0.9
    # value_iter(V, env, gamma)
    # env.render_V(V)