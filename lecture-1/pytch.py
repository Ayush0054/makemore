import torch

# x = torch.empty(3, 4)
# print(type(x))
# print(x)

g = torch.Generator().manual_seed(214789783647)
p = torch.rand(3, generator=g)
p = p / p.sum()
# print(p)

tt = torch.multinomial(p, num_samples=100, replacement=True, generator=g)
# print(tt.sort())

# z = torch.rand(2,3,2) 
# print(z)
x = torch.tensor([[[1, 2, 3],
                  [4, 5, 6],
                  [7,8,9]],
                  [[11, 12, 13],
                  [14, 15, 16],
                  [17,18,19]]])
print(x.shape)
# Unbind along dimension 0 (default)
rows = torch.unbind(x, dim=2)
cat = torch.cat(rows,1)
print(rows)
print(cat)