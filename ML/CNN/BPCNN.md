# Backprop in a convolution layer

My notes on how the error travels backwards through a conv layer, written after building it from scratch in NumPy.

## 1. The example used in these notes

```
input image          kernel             output
(64, 3, 50, 50)  ->  (10, 3, 3, 3)  ->  (64, 10, 48, 48)
 N   C   H   W        F   C  kh kw       N   F   Ho  Wo
```

- 64 images, 3 channels, 50 x 50 pixels.
- 10 filters, each 3 channels deep and 3 x 3 in size.
- No padding, stride 1, so the output size is (50 - 3)/1 + 1 = 48.

Output size formula:

```
O = floor((N + 2P - K) / S) + 1
```

## 2. Forward pass in one line

For every image `b`, filter `f`, and output position `(h, w)`:

```
output[b, f, h, w] = sum(patch * kernel[f]) + bias[f]

patch = input[b, :, h:h+3, w:w+3]        shape (3, 3, 3): all channels, a 3x3 window
```

So one output value is made from one patch (27 input values) and one filter (27 weights).

## 3. What the backward pass receives and returns

It receives `error`, which has the same shape as the output: (64, 10, 48, 48). There is one error value for every output value.

It must return three things:

| Result | Shape | Same shape as | Used for |
|---|---|---|---|
| `dwk` | (10, 3, 3, 3) | kernel | updating the kernel |
| `dwb` | (10, 1) | bias | updating the bias |
| `dimg` | (64, 3, 50, 50) | input | passing the error to the layer before |

Rule: a gradient always has the same shape as the thing it belongs to.

## 4. Kernel gradient (`dwk`): error times patch

One output value is `sum(patch * kernel) + bias`. Its derivative with respect to the kernel is the **patch**. So:

```
contribution to dwk[f] = error[b, f, h, w] * patch
```

This is the same "error times input" as in a dense layer. Here the input is the patch.

The same filter was used at every position of every image: 48 x 48 positions x 64 images = 147,456 times. Each use is a separate path from that filter to the loss, so all the contributions are **added**:

```
dwk[f] = sum over all images b and all positions (h, w) of  error[b, f, h, w] * patch
```

Important: the result is one (3, 3, 3) block per filter, not one per image. The batch is summed away. That is why `dwk` is (10, 3, 3, 3).

```python
dwk[f] += patch * error[b, f, h, w]
```

## 5. Bias gradient (`dwb`): sum of the errors

The bias is just added to every output of its filter, so its derivative is 1. Its gradient is the sum of that filter's errors. No patches are involved.

```python
dwb[f] += error[b, f, h, w]

# or without loops
dwb = error.sum(axis=(0, 2, 3))
```

## 6. Error for the layer before (`dimg`): error times kernel

The derivative of one output value with respect to its patch is the **kernel**. So each error is multiplied by the kernel and handed back to the 27 input values of its patch:

```
contribution to the patch = error[b, f, h, w] * kernel[f]        a (3, 3, 3) block, not one number
```

```python
dimg[b, :, h:h+3, w:w+3] += kernel[f] * error[b, f, h, w]
```

### Why `+=`

One input pixel is used many times:

- It sits inside several overlapping patches (up to 9 for a 3 x 3 kernel with stride 1).
- All 10 filters looked at it.

Each use is a path to the loss, so the pixel collects blame from every one of them, added together.

How many patches each pixel is in, for a 3 x 3 input and a 2 x 2 kernel:

```
 1  2  1
 2  4  2
 1  2  1
```

A corner pixel is in 1 patch. The centre pixel is in all 4. With `=` in place of `+=`, each patch would overwrite the one before.

### Padding

If the forward pass padded the input, the backward pass must pad it the same way before cutting patches. Then `dimg` is built with the padded shape and the border is cropped off at the end, because the zeros in the border were never real inputs.

```python
if padding > 0:
    dimg = dimg[:, :, padding:-padding, padding:-padding]
```

In the example above there is no padding (50 -> 48), so nothing is cropped.

## 7. The two `+=` lines have different reasons

| Line | Why it adds |
|---|---|
| `dwk[f] += patch * error` | The same **kernel** was used at every position and on every image |
| `dimg[...] += kernel[f] * error` | The same **pixel** was used in several patches and by several filters |

Both are the rule "one thing used many times: add up all its contributions".

## 8. Why `dimg` is needed: the chain across two layers

```
result1 = kernel1 * input   + bias1
result2 = kernel2 * result1 + bias2
loss    = (actual - result2)^2
```

Gradient for the first kernel:

```
dL/dkernel1 = dL/dresult2  *  dresult2/dresult1  *  dresult1/dkernel1
                  error            kernel2               input
```

| Link | Where it is computed |
|---|---|
| `dL/dresult2` | The error the backward pass starts with (the slope of the loss, not the loss itself) |
| `dresult2/dresult1 = kernel2` | `dimg` of layer 2: error times kernel2 |
| `dresult1/dkernel1 = input` | `dwk` of layer 1: error times patch |

So `dimg` from layer 2 becomes the `error` given to layer 1. Without it, layer 1 could not learn.

If there is a ReLU between the layers, multiply by its mask on the way back: `error * (result1 > 0)`.

## 9. A small example by hand

```
X = [[1, 2, 0],        K = [[ 1, 0],        error = [[1, 2],
     [0, 1, 3],             [-1, 2]]                 [3, 4]]
     [2, 1, 0]]
```

Forward: output = `[[3, 7], [0, 0]]`.

Kernel gradient: each error times its patch, added.

```
dwk = 1*[[1,2],[0,1]] + 2*[[2,0],[1,3]] + 3*[[0,1],[2,1]] + 4*[[1,3],[1,0]]
    = [[ 9, 17],
       [12, 10]]
```

Bias gradient: `1 + 2 + 3 + 4 = 10`.

Error for the input: each error times K, added onto its patch.

```
dimg = [[ 1, 2, 0],
        [ 2, 4, 4],
        [-3, 2, 8]]
```

The centre value is `1*2 + 2*(-1) + 3*0 + 4*1 = 4`, four contributions from four patches.

These three results are my test case for any version of the function.

## 10. Loop version (the reference)

```python
def ConvBackwards(error, inp, kernal, bias, stride=1, padding=0):
    if padding > 0:
        inp = np.pad(inp, ((0,0),(0,0),(padding,padding),(padding,padding)))
    ebatch, echannels, eheight, ewidth = error.shape
    kfilters, kchannels, kheight, kwidth = kernal.shape
    dwk = np.zeros(kernal.shape); dwb = np.zeros(bias.shape)
    dimg = np.zeros(inp.shape)
    for b in range(ebatch):
        for f in range(kfilters):
            for h in range(eheight):
                for w in range(ewidth):
                    ih = h*stride; iw = w*stride
                    patch = inp[b, :, ih:ih+kheight, iw:iw+kwidth]
                    dwk[f] += patch * error[b, f, h, w]
                    dwb[f] += error[b, f, h, w]
                    dimg[b, :, ih:ih+kheight, iw:iw+kwidth] += kernal[f] * error[b, f, h, w]
    if padding > 0:
        dimg = dimg[:, :, padding:-padding, padding:-padding]
    return (dwk, dwb, dimg)
```

The loops run over the **error** shape, because there is one error per output position.

## 11. Fast version (no loops over pixels)

```python
from numpy.lib.stride_tricks import sliding_window_view

def RevConvolutionFast(inp, err, kernal, bias, padding=0, stride=1):
    if padding > 0:
        inp = np.pad(inp, ((0,0),(0,0),(padding,padding),(padding,padding)))
    ebatchsize, efilters, eheight, ewidth = err.shape
    kfilters, kchannels, kheight, kwidth = kernal.shape
    patches = sliding_window_view(inp, (kheight, kwidth), axis=(-2, -1))
    patches = patches[:, :, ::stride, ::stride, :, :]
    dwk = np.einsum("bchwij,bfhw->fcij", patches, err, optimize=True)
    dwb = err.sum(axis=(0, 2, 3)).reshape(bias.shape)
    contrib = np.einsum("bfhw,fcij->bchwij", err, kernal, optimize=True)
    dimg = np.zeros(inp.shape)
    for i in range(kheight):
        for j in range(kwidth):
            dimg[:, :, i:i+eheight*stride:stride, j:j+ewidth*stride:stride] += contrib[:, :, :, :, i, j]
    if padding > 0:
        dimg = dimg[:, :, padding:-padding, padding:-padding]
    return (dwk, dwb, dimg)
```

The einsum letters, one letter for one meaning:

| Letter | Meaning |
|---|---|
| b | image in the batch |
| c | input channel |
| f | filter |
| h, w | window position (output row and column) |
| i, j | position inside the kernel |

| Result | String | Summed away |
|---|---|---|
| Forward output | `"bchwij,fcij->bfhw"` | channel, kernel position |
| `dwk` | `"bchwij,bfhw->fcij"` | image, window position |
| `contrib` for `dimg` | `"bfhw,fcij->bchwij"` | filter |

I do not need to memorize these strings. I can rebuild them from the table of letters.

## 12. The neighbours of a conv layer

| Layer | Has weights? | Backward rule |
|---|---|---|
| ReLU | No | `error * (z > 0)` |
| Max pooling | No | The error goes to the position of the max in each window, 0 elsewhere |
| Flatten | No | Reshape the error back to the shape before flattening |

## 13. Backward order for a small CNN

```
image -> Convolve -> ReLU -> MaxPool -> flatten -> dense -> softmax

err2  = (out - y) / n                      softmax + cross-entropy
dw2   = err2.T @ flat                      dense weights
dflat = err2 @ w2                          back through the dense layer
dp1   = dflat.reshape(p1.shape)            back through flatten
da1   = MaxPoolBack(dp1, a1)               back through pooling
dz1   = da1 * (z1 > 0)                     back through ReLU
dwk, dwb, dimg = ConvBack(dz1, image, kernel)
```

## 14. Mistakes I made, to avoid next time

- Used `@` where the conv needs `*` (element by element, then sum).
- Read the patch shape before applying the stride slice.
- Used the same einsum letter for two different things (filters and channels, or window position and kernel position).
- Multiplied the bias gradient by the patches. It is only the sum of the errors.
- Used `:` with index arrays, which does not pair positions one to one.
- Forgot `return`.
- Started weights with `np.random.random`. Use `randn * sqrt(2 / (C * kh * kw))`.

## 15. How I check any version

1. The hand example in section 9.
2. Compare the fast version with the loop version on random inputs, with stride and padding switched on: `np.allclose` must be True for all three results.
3. Shapes: `dwk` like the kernel, `dwb` like the bias, `dimg` like the input.
