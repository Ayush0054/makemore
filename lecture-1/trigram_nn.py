import torch
import torch.nn.functional as F
words = open('neural-network-from-scratch/Makemore/names.txt', 'r').read().splitlines()

chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
g = torch.Generator().manual_seed(2147483647)

xs, ys = [], []

for w in words:
  chs = ['.','.'] + list(w) + ['.']
  for ch1, ch2,ch3 in zip(chs, chs[1:],chs[2:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    ix3 = stoi[ch3]
    xs.append(ix1*27+ix2)
    ys.append(ix3)
    
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
W = torch.zeros((729,27), requires_grad=True)
xenc = F.one_hot(xs, num_classes=729).float()

for k in range(1200):
  
  # expontiate : below 0 becomes less then 1 and above 0 becomes more than 1
#   logits =  xenc @ W # log counts
  logits = W[xs] 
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

  W.data += -100 * W.grad


# sampling

for i in range(10):
  out = []
  ix1, ix2 = 0, 0                     # start: ('.', '.')
  while True:
    logits = W[ix1 * 27 + ix2]
    counts = logits.exp()
    p = counts / counts.sum()
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    out.append(itos[ix])
    if ix == 0:
      break
    ix1, ix2 = ix2, ix                # shift the pair
  print(''.join(out))

