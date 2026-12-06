# makemore

Character-level language models built from scratch, following Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) series.

Given a dataset of names (`names.txt`, ~32k names), the models learn to generate new, name-like strings.

## Plan

- [x] Bigram model (counting)
- [x] Bigram model (neural network)
- [ ] Trigram model (next)
- [ ] MLP
- [ ] Activations, gradients and BatchNorm
- [ ] Backprop by hand
- [ ] WaveNet

## Lecture 1: bigram model

`lecture-1/`

- `intro.py`: counting bigrams in a Python dict
- `main.py`: 27x27 count matrix, sampling names, negative log-likelihood loss with +1 smoothing (~2.454 on all names)
- `nn_approach.py`: same bigram model as a single-layer neural network (one-hot input @ `W`, softmax, gradient descent), which converges to the same loss (~2.46) and samples
- `pytch.py`: PyTorch basics (tensors, generator, `multinomial`)
- `bigram.png`, `bigram-updated.png`: count matrix heatmaps

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch matplotlib
```

## Dataset

`names.txt` is from [karpathy/makemore](https://github.com/karpathy/makemore).
