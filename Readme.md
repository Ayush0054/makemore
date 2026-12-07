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

### Assignment

- [ ] **E01**: train a trigram language model, i.e. take two characters as an input to predict the 3rd one. Feel free to use either counting or a neural net. Evaluate the loss; Did it improve over a bigram model?
- [ ] **E02**: split up the dataset randomly into 80% train set, 10% dev set, 10% test set. Train the bigram and trigram models only on the training set. Evaluate them on dev and test splits. What can you see?
- [ ] **E03**: use the dev set to tune the strength of smoothing (or regularization) for the trigram model - i.e. try many possibilities and see which one works best based on the dev set loss. What patterns can you see in the train and dev set loss as you tune this strength? Take the best setting of the smoothing and evaluate on the test set once and at the end. How good of a loss do you achieve?
- [ ] **E04**: we saw that our 1-hot vectors merely select a row of W, so producing these vectors explicitly feels wasteful. Can you delete our use of F.one_hot in favor of simply indexing into rows of W?
- [ ] **E05**: look up and use F.cross_entropy instead. You should achieve the same result. Can you think of why we'd prefer to use F.cross_entropy instead?
- [ ] **E06**: meta-exercise! Think of a fun/interesting exercise and complete it.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch matplotlib
```

## Dataset

`names.txt` is from [karpathy/makemore](https://github.com/karpathy/makemore).
