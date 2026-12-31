# makemore

Character-level language models built from scratch, following Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) series.

Given a dataset of names (`names.txt`, ~32k names), the models learn to generate new, name-like strings.

## Plan

- [x] Bigram model (counting)
- [x] Bigram model (neural network)
- [x] Trigram model
- [x] MLP
- [ ] Activations, gradients and BatchNorm
- [ ] Backprop by hand
- [ ] WaveNet

## Lecture 1: bigram and trigram models

`lecture-1/`

- `main.py`: 27x27 bigram counts, sampling and smoothed negative log-likelihood.
- `nn_approach.py`: single-layer neural bigram model trained with gradient descent; samples names.
- `pytch.py`: PyTorch basics (tensors, generator, `multinomial`).
- `trigram.py`: count-based trigram model that samples from the previous two characters.
- `trigram_nn.py`: neural trigram model that predicts the next character from a pair of characters.
- `trigram.png`, `trigram-a.png`: trigram visualizations.
- `softmax.png`, `standard-normal-distribution.png`: illustrations.

## Lecture 2: MLP

`lecture-2/`

- `mlp.py`: character-level MLP using a 3-character context, 10-dimensional embeddings and 300 tanh hidden units to predict the next character.
- Builds train/dev/test splits, trains on minibatches, reports train and dev loss, and samples names.
- Saves detached parameters to `mlp.pt` in the working directory after training. A commented load line can be used for sampling without retraining after disabling the training block, loss print and save.
- `embeddings.png`, `embeddings-pca.png`, `embeddings-heatmap.png`: embedding visualizations.
- `training-loss.png`: training loss plot.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch matplotlib
```

`mlp.py` reads `neural-network-from-scratch/Makemore/names.txt` relative to the working directory. With the checkout named `neural-network-from-scratch`, run it from the checkout's parent directory:

```bash
python neural-network-from-scratch/Makemore/lecture-2/mlp.py
```

## Dataset

`names.txt` is from [karpathy/makemore](https://github.com/karpathy/makemore).
