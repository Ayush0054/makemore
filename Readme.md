# makemore

Character-level language models built from scratch, following Andrej Karpathy's [makemore](https://github.com/karpathy/makemore) series.

Given a dataset of names (`names.txt`, ~32k names), the models learn to generate new, name-like strings.

## Plan

- [ ] Bigram model (counting)
- [ ] Bigram model (neural network)
- [ ] MLP
- [ ] Activations, gradients and BatchNorm
- [ ] Backprop by hand
- [ ] WaveNet

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch matplotlib
```

## Dataset

`names.txt` is from [karpathy/makemore](https://github.com/karpathy/makemore).
