from collections import defaultdict

def calculate_value(action_prob, reward, gamma, next_value, turn_changed):
    """
    状態価値を計算する。
    | ケース | 即時報酬 | 割引率 | 次の状態の価値 | 手番交代 |
    |---    |---:     |---:   |---:         |---       |
    | ①     | 0       | 1.0   | -1.0        | `True` |
    | ②     | 0       | 1.0   | 0.6         | `False` |
    Parameters
    ----------
    action_prob : float
        方策πに従うある行動を取る確率
    reward : float
        即時報酬
    gamma : float
        割引率
    next_value : float
        次の状態の価値
    turn_changed : bool
        手番が交代したかどうか
        True の場合、次の状態の価値の符号を反転する。
        False の場合、符号を反転しない。
    """
    # TODO: ここを実装する
    sign = -1 if turn_changed else 1
    value = action_prob * (reward + gamma * sign * next_value)
    
    return value