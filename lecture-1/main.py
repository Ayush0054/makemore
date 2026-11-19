import torch

words = open('neural-network-from-scratch/Makemore/names.txt', 'r').read().splitlines()

# N = torch.zeros((28, 28), dtype=torch.int32)
# chars = sorted(list(set(''.join(words))))
# stoi = {s:i for i,s in enumerate(chars)}
# stoi['<S>'] = 26
# stoi['<E>']= 27
# itos = {i:s for s,i in stoi.items()}
# print(itos)

# for w in words:
#   chs = ['<S>'] + list(w) + ['<E>']
#   for ch1, ch2 in zip(chs, chs[1:]):
#     ix1 = stoi[ch1]
#     ix2 = stoi[ch2]
#     N[ix1, ix2] += 1


# import matplotlib.pyplot as plt

# plt.figure(figsize=(16,16))
# plt.imshow(N, cmap='Blues')
# for i in range(28):
#     for j in range(28):
#         chstr = itos[i] + itos[j]
#         plt.text(j, i, chstr, ha="center", va="bottom", color='gray')
#         plt.text(j, i, N[i, j].item(), ha="center", va="top", color='gray')
# plt.axis('off')
# plt.savefig('/Users/ayushjha/Desktop/lab/ml/neural-network-from-scratch/Makemore/lecture-1/bigram.png', bbox_inches='tight', dpi=150)

# now as you know  end char can never be first char of a bigram and start char can never be second char of bigram also start and end char together means there is no word

# updating our 2d arrray to make it more simple

N = torch.zeros((27, 27), dtype=torch.int32)
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
print(itos)

for w in words:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    ix1 = stoi[ch1]
    ix2 = stoi[ch2]
    N[ix1, ix2] += 1


import matplotlib.pyplot as plt

plt.figure(figsize=(16,16))
plt.imshow(N, cmap='Blues')
for i in range(27):
    for j in range(27):
        chstr = itos[i] + itos[j]
        plt.text(j, i, chstr, ha="center", va="bottom", color='gray')
        plt.text(j, i, N[i, j].item(), ha="center", va="top", color='gray')
plt.axis('off')
plt.savefig('/Users/ayushjha/Desktop/lab/ml/neural-network-from-scratch/Makemore/lecture-1/bigram-updated.png', bbox_inches='tight', dpi=150)

#learn probability distribution

