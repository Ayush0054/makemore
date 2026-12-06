import torch
import torch.nn.functional as F
words = open('neural-network-from-scratch/Makemore/names.txt', 'r').read().splitlines()

chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
g = torch.Generator().manual_seed(2147483647)

xs, ys = [], []

for w in words[:1]:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    xs.append(ix1)
    ys.append(ix2)
    
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
W = torch.randn((27,27), generator=g, requires_grad=True)


for k in range(1):
  xenc = F.one_hot(xs, num_classes=27).float()
  
  
  # expontiate : below 0 becomes less then 1 and above 0 becomes more than 1
  logits =  xenc @ W # log counts
  print(logits)
  counts = logits.exp() # equivalent to N matrix
  print(counts)
  probs = counts / counts.sum(1, keepdim=True) #probabilities for next characater
  print(probs)
  # last two lines are called softmax
  loss = -probs[torch.arange(num),ys].log().mean()
  print(loss.item())

  W.grad = None
  loss.backward()

  W.data += -50 * W.grad





# # sampling

# for i in range(10):
  
#   out = []
#   ix = 0
#   while True:
    
#     # ----------
#     # BEFORE:
#     #p = P[ix]
#     # ----------
#     # NOW:
#     xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
#     logits = xenc @ W # predict log-counts
#     counts = logits.exp() # counts, equivalent to N
#     p = counts / counts.sum(1, keepdims=True) # probabilities for next character
#     # ----------
    
#     ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
#     out.append(itos[ix])
#     if ix == 0:
#       break
#   print(''.join(out))
