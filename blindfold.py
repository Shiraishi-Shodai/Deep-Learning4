from collections import deque

memory = deque(maxlen=2)
memory.append(10)
memory.append(20)
memory.append(30)
memory.append(40)
memory.append(50)

# memory.popleft()
# memory.popleft()
print(memory, type(memory))