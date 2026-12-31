import torch
import torch.nn.functional as F
words = open('neural-network-from-scratch/Makemore/names.txt', 'r').read().splitlines()

chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}


block_size = 3 # context length: how many characters do we take to predict the next one?

def build_dataset(words):  
  xs, ys = [], []
  for w in words:

    #print(w)
    context = [0] * block_size
    for ch in w + '.':
      ix = stoi[ch]
      xs.append(context)
      ys.append(ix)
      #print(''.join(itos[i] for i in context), '--->', itos[ix])
      context = context[1:] + [ix] # crop and append

  X = torch.tensor(xs)
  Y = torch.tensor(ys)
  print(X.shape, Y.shape)
  return X, Y

import random
random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])

# we gonna embed 27 characters in 30 dimensional space
C = torch.randn((27,10))
W1 = torch.randn((30,300))
B1 = torch.rand(300)
W2 = torch.randn((300, 27))
B2 = torch.randn(27)

parameters = [C,W1,B1 , W2, B2]

for p in parameters:
  p.requires_grad = True
lossi = []
stepi = []
# training loop with mini batch
for i in range(200000):
   
  # forward pass

  ix = torch.randint(0,Xtr.shape[0],(32,))
  emb = C[Xtr[ix]]
  h = torch.tanh(emb.view(-1,30) @ W1 + B1)
  logits = h @ W2 + B2 # (32, 27)
  loss = F.cross_entropy(logits,Ytr[ix])

  
  # backward pass
  for p in parameters:
    p.grad = None
  loss.backward()
  
  # update
  #lr = lrs[i]
  lr = 0.1 if i < 100000 else 0.01
  for p in parameters:
    p.data += -lr * p.grad

  stepi.append(i)
  lossi.append(loss.log10().item())
print(loss.item())
# Save the parameters after training.
torch.save([p.detach() for p in parameters], "mlp.pt")

# For sampling without retraining, disable the training block, loss print, and save above.
# C, W1, B1, W2, B2 = torch.load("mlp.pt", weights_only=True)



# run on full training set
emb = C[Xtr] # (32, 3, 2)
h = torch.tanh(emb.view(-1, 30) @ W1 + B1) # (32, 100)
logits = h @ W2 + B2 # (32, 27)
loss = F.cross_entropy(logits, Ytr)
print("------------------------")
print(loss.item())

# evaluate

emb = C[Xdev] # (32, 3, 2)
h = torch.tanh(emb.view(-1, 30) @ W1 + B1) # (32, 100)
logits = h @ W2 + B2 # (32, 27)
loss = F.cross_entropy(logits, Ydev)
print("------------------------")
print(loss.item())






# sample from the model
g = torch.Generator().manual_seed(2147483647 + 10)

for _ in range(20):
    
    out = []
    context = [0] * block_size # initialize with all ...
    while True:
      emb = C[torch.tensor([context])] # (1,block_size,d)
      h = torch.tanh(emb.view(1, -1) @ W1 + B1)
      logits = h @ W2 + B2
      probs = F.softmax(logits, dim=1)
      ix = torch.multinomial(probs, num_samples=1, generator=g).item()
      context = context[1:] + [ix]
      out.append(ix)
      if ix == 0:
        break
    
    print(''.join(itos[i] for i in out))

# import matplotlib.pyplot as plt
# from pathlib import Path

# plt.plot(stepi, lossi)
# plt.xlabel("Step")
# plt.ylabel("log10(loss)")
# plt.savefig(Path(__file__).with_name("training-loss.png"))
# plt.close()

# import matplotlib.pyplot as plt

# # Project all 30 embedding dimensions to 2D with PCA
# centered = C.detach() - C.detach().mean(dim=0)
# _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
# coords = centered @ Vh[:2].T

# plt.figure(figsize=(8, 8))
# plt.scatter(coords[:, 0].numpy(), coords[:, 1].numpy(), s=200)
# for i in range(C.shape[0]):
#   plt.text(coords[i, 0].item(), coords[i, 1].item(), itos[i], ha="center", va="center", color="white")
# plt.xlabel("PC1")
# plt.ylabel("PC2")
# plt.title("Character embeddings: PCA projection (random initialization)")
# plt.axis("equal")
# plt.grid(True, alpha=0.3)
# plt.savefig("/Users/ayushjha/Desktop/lab/ml/neural-network-from-scratch/Makemore/lecture-2/embeddings-pca.png", bbox_inches="tight", dpi=150)