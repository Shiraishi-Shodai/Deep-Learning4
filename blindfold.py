import torch

a = torch.arange(10).reshape(2, -1)
print(a.max(dim=1).values)