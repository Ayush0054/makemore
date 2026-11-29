import torch

g = torch.Generator().manual_seed(2147483647)
p = torch.rand(3,generator=g)
p = p / p.sum()
print(p)

ix = torch.multinomial(p, num_samples=100, replacement=True, generator=g)

print(ix)