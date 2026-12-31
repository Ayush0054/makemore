# train a trigram language model, i.e. take two characters as an input to predict the 3rd one. Feel free to use either counting or a neural net. Evaluate the loss; Did it improve over a bigram model?


import torch

words = open('neural-network-from-scratch/Makemore/names.txt', 'r').read().splitlines()

N = torch.zeros((27*27, 27), dtype=torch.int32)
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
# print(itos)

for w in words:
  chs = ['.','.'] + list(w) + ['.']
  for ch1, ch2,ch3 in zip(chs, chs[1:],chs[2:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    ix3 = stoi[ch3]
    N[ix1 * 27 + ix2, ix3] += 1
    # print(ix1,ix2,ix3, N[ix1 * 27 + ix2, ix3])

# import matplotlib.pyplot as plt

# first = 'a'
# start = stoi[first] * 27
# S = N[start:start + 27]          # 27 rows: 'a.', 'aa', 'ab', ... 'az'

# plt.figure(figsize=(16, 16))
# plt.imshow(S, cmap='Blues')
# for r in range(27):
#     for k in range(27):
#         chstr = first + itos[r] + itos[k]
#         plt.text(k, r, chstr, ha="center", va="bottom", color='gray')
#         plt.text(k, r, S[r, k].item(), ha="center", va="top", color='gray')
# plt.axis('off')
# plt.savefig(f'/Users/ayushjha/Desktop/lab/ml/neural-network-from-scratch/Makemore/lecture-1/trigram-{first}.png', bbox_inches='tight', dpi=150)

P = (N+1).float()
P /= P.sum(1, keepdims=True)

g = torch.Generator().manual_seed(2147483647)

for i in range(10):
  
  out = []
  ix1, ix2 = 0, 0    
  while True:
    # print(P)
    p = P[ix1 * 27 + ix2]  
    # print(p,p.shape, ix1,ix2)
    p= p/p.sum()
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    out.append(itos[ix])
    ix1, ix2 = ix2, ix 
    if ix == 0:
      out.remove(".") # remove the dot to make it beautiful
      break
  print(''.join(out))


# log_likelihood = 0.0
# n = 0

# # for w in words:
# for w in words:
#   chs = ['.','.'] + list(w) + ['.']
#   for ch1, ch2,ch3 in zip(chs, chs[1:],chs[2:]):
#     ix1 = stoi[ch1]
#     ix2 = stoi[ch2]
#     ix3 = stoi[ch3]
#     prob = P[ix1* 27 + ix2, ix3]
#     logprob = torch.log(prob)
#     log_likelihood += logprob
#     n += 1
#     print(f'{ch1}{ch2}
# 
# {ch3}: {prob:.4f} {logprob:.4f}')

# print(f'{log_likelihood=}')
# nll = -log_likelihood
# print(f'{nll=}')
# print(f'{nll/n}')
