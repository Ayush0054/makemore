import torch

x = torch.empty(3, 4)
# print(type(x))
# print(x)

g = torch.Generator().manual_seed(214789783647)
p = torch.rand(3, generator=g)
p = p / p.sum()
print(p)

tt = torch.multinomial(p, num_samples=100, replacement=True, generator=g)
print(tt.sort())