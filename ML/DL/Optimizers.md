# Optimizers

A one-page guide to the seven optimizers, in the order the ideas were built.
Each one fixes a problem left behind by the one before it.

Symbols used everywhere below:

| Symbol | Meaning |
|---|---|
| `w` | the weights we are training |
| `g` | the gradient (slope) of the loss for `w` |
| `lr` | learning rate (step size) |
| `beta` | how much of the old memory we keep (0.9 is common) |
| `eps` | a tiny number (1e-8) so we never divide by zero |
| `t` | step number, starting at 1 |

## The map

```
Vanilla GD -> SGD -+-> Momentum ------------+
                   |                        +-> Adam -> AdamW
                   +-> AdaGrad -> RMSProp --+
```

Two branches: the top one fixes direction (memory), the bottom one fixes
step size (one learning rate per weight). Adam joins them.

---

## 1. Vanilla gradient descent

- Looks at every example in the training data before each step.
- Has no memory. Each step only knows the slope right now.
- Uses one learning rate for every weight.
- Problem left behind: one step is slow and costly on big data.

```
repeat for each epoch:
    g = gradient of loss using ALL the data
    w = w - lr * g
```

## 2. Stochastic gradient descent (SGD)

- Fixes: slow steps.
- On each step it picks a small random batch of examples and moves right away.
- Many cheap steps in place of one costly step.
- Problem left behind: the path is noisy. Each batch gives a slightly
  different slope, so the ball zig-zags.

```
repeat for each step:
    batch = pick a few random examples
    g = gradient of loss using only the batch
    w = w - lr * g
```

## 3. SGD with momentum

- Fixes: the zig-zag and the lack of memory.
- Keeps a running "speed" `v` that tracks past gradients.
- Gradients that flip sign cancel out. Gradients that keep pointing the same
  way add up, so that direction gets faster.
- Problem left behind: every weight still shares the same learning rate.

```
v = 0
repeat for each step:
    g = gradient on a random batch
    v = beta * v + g          # keep most of the old speed, add the new slope
    w = w - lr * v
```

## 4. AdaGrad

- Fixes: the single learning rate.
- Keeps a running sum `s` of each weight's squared gradients.
- A weight with a history of large gradients gets a large divisor, so its
  steps become small, and the other way round.
- Problem left behind: the sum only ever grows, since squared numbers are
  never negative. A growing divisor means a shrinking step. After enough
  training the steps are so tiny that learning stops, even if the model is
  not yet at a good answer.

```
s = 0
repeat for each step:
    g = gradient on a random batch
    s = s + g^2                           # sum that never forgets
    w = w - lr * g / (sqrt(s) + eps)
```

## 5. RMSProp

- Fixes: AdaGrad's shrinking steps.
- Swaps the ever-growing sum for a forgetful average, so old gradients fade.
- Still gives each weight its own step size, exactly like AdaGrad. The only
  change is how the history is stored.
- Problem left behind: no momentum, and no fix for the cold start.

```
s = 0
repeat for each step:
    g = gradient on a random batch
    s = beta * s + (1 - beta) * g^2       # forgetful average
    w = w - lr * g / (sqrt(s) + eps)
```

## 6. Adam

- Fixes: having to choose between momentum and adaptive step size.
- Keeps two memories for each weight:
  - first moment `m`: forgetful average of the gradient (the momentum idea)
  - second moment `s`: forgetful average of the squared gradient (the RMSProp idea)
- The step is the first moment divided by the square root of the second.
- Bias fix: both memories start at zero, so early on they are pulled toward
  zero and read too low. Dividing by `(1 - beta^t)` scales them back up.
  The fix fades away by itself as `t` grows.
- Problem left behind: weight decay does not behave properly inside it.

```
m = 0, s = 0, t = 0
beta1 = 0.9, beta2 = 0.999
repeat for each step:
    t = t + 1
    g = gradient on a random batch
    m = beta1 * m + (1 - beta1) * g       # direction memory
    s = beta2 * s + (1 - beta2) * g^2     # size memory
    m_hat = m / (1 - beta1^t)             # bias fix
    s_hat = s / (1 - beta2^t)             # bias fix
    w = w - lr * m_hat / (sqrt(s_hat) + eps)
```

## 7. AdamW

- Fixes: weight decay inside Adam.
- Weight decay means pulling every weight slightly toward zero on each step,
  to stop the model from relying on a few huge weights.
- Old way: add the decay to the gradient. Adam then divides it by
  `sqrt(s)`, so the pull becomes uneven across weights.
- AdamW keeps the decay out of the gradient. It does the normal Adam step
  first, then, as a separate step, shrinks each weight by a small fixed
  fraction.
- Every weight is pulled toward zero by the same fraction, whatever its
  gradient history. Learning rate and decay strength become easier to tune,
  because they no longer interfere with each other.

```
same as Adam, then one extra line:
    w = w - lr * m_hat / (sqrt(s_hat) + eps)   # normal Adam step
    w = w - lr * wd * w                        # decay, done separately
```

`wd` is the decay strength (0.01 is a common start). It is normally applied
to weights only, not to biases.

---

## Summary

| Optimizer | Problem it fixes | Key line |
|---|---|---|
| Vanilla GD | starting point | `w = w - lr * g` (all data) |
| SGD | slow, costly steps | same line, random batch |
| Momentum | zig-zag, no memory | `v = beta * v + g` |
| AdaGrad | one learning rate for all | `s = s + g^2` |
| RMSProp | AdaGrad's shrinking steps | `s = beta * s + (1 - beta) * g^2` |
| Adam | choosing one or the other | `m_hat / (sqrt(s_hat) + eps)` |
| AdamW | uneven weight decay | `w = w - lr * wd * w` |

## Which one to use

- AdamW: the usual default for modern networks.
- SGD with momentum: still a common choice for image models.
- Tune the learning rate first. It matters more than any other setting.
