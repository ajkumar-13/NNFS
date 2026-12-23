# 16 - Coding backpropagation

> **TL;DR.** The gradient formulas of posts 13 to 15 are finished, and now they move into our classes. The dense layer needs three lines, ReLU needs two, and each `forward` needs one more that is easy to overlook. We then build a small network from the two classes and compare its gradients with a measurement. Most of the mistakes on the way raise no error, and the verdict of the test has to be read with care.

![A card with the forward and backward methods of Layer_Dense, for a batch of N samples, n inputs and m neurons. forward stores self.inputs, tagged as cached, and computes self.output; backward takes dvalues and computes self.dweights, self.dbiases and self.dinputs. Grey arrows run left to right: inputs of shape (N, n) in, output of shape (N, m) out. Purple arrows run right to left: dvalues of shape (N, m) in from the next layer, dinputs of shape (N, n) out to the previous layer as its dvalues. dweights, shape (n, m), and dbiases, shape (1, m), stay on the layer for the optimiser.](diagrams/01-dense-backward-class.svg)

*The whole class, apart from its constructor. Something was **cached** if `forward` kept it for `backward`.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **`Layer_Dense.backward` is three NumPy lines,** one each for `dweights`, `dbiases` and `dinputs`. Each result has the shape of the array it belongs to.
- **`forward` keeps the inputs,** because the weight gradient needs them. The layer holds only the latest ones.
- **The backward step of ReLU is a masked copy** of the upstream gradient, with 0 wherever the *input* was not positive.
- **Without `.copy()`, the caller's array is overwritten.** In a plain chain, all weight and bias gradients still come out right, and our gradient check does not notice.
- **The check passes** on seed 0, with relative errors of at most $1.2 \times 10^{-10}$. Without the mask, it fails on all ten seeds, with errors above 1.
- **A failed check is not always a bug.** On seed 2, correct code misses the pass mark, because one gradient is tiny.

**Have ten minutes?** Read [Section 2](#2-layer_dense-with-a-backward-method) for the class, and [Section 7](#7-make-it-run-a-gradient-check-on-the-classes) for the test.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 14 - Matrices in backpropagation](nn-014), [Post 15 - Gradients with respect to inputs](nn-015).
>
> **Safe to skip?** Yes, if you can write both `backward` methods from memory, say which array each `forward` must keep for them, and explain why the ReLU version starts from `dvalues.copy()`.
>
> **After reading, you will be able to:**
>
> - Implement Layer_Dense.backward(dvalues) in three NumPy lines and explain what each line computes.
> - Implement Activation_ReLU.backward(dvalues) as a masked copy of the upstream gradient.
> - Name what each layer caches in forward and say why its backward method needs it.

---

## 1. The question: what must a layer offer so that gradients can flow through it?

A workshop sews curtains. Each order comes on a slip with the width and the height of a window. The workshop has rules of its own: so much cloth per metre of width, so much per metre of height, and a bit extra for the hem. The curtain goes out, and the slip goes into the bin.

A week later, a message comes back: "Too much cloth." Which rule should change, and by how much? For a wide, low window, mostly the one for the width. For a narrow, tall one, mostly the other. But nobody remembers the window. So the workshop puts a nail in the wall, and from now on the latest slip hangs there until the answer has come.

The slip is the input of a layer, the rules are its weights, and the message is the upstream gradient. Our `Layer_Dense` of [post 04](nn-004) has no nail yet. So **what must a layer keep, and what must it hand on, so that gradients can flow through it?**

In code, the message is called `dvalues`. It is the gradient of the loss with respect to the layer's `output`, and has the same shape. From it, and from what the layer has kept, a new method named `backward` computes three arrays with the formulas of posts [14](nn-014) and [15](nn-015):

| Result | Formula | NumPy | Read by |
|---|:---:|---|---|
| `dweights` | $\mathbf{X}^{\top} \, (\partial L / \partial \mathbf{Z})$ | `np.dot(self.inputs.T, dvalues)` | the optimiser |
| `dbiases` | $\sum_{\text{rows}} \partial L / \partial \mathbf{Z}$ | `np.sum(dvalues, axis=0, keepdims=True)` | the optimiser |
| `dinputs` | $(\partial L / \partial \mathbf{Z}) \, \mathbf{W}^{\top}$ | `np.dot(dvalues, self.weights.T)` | the component before, as *its* `dvalues` |

The weight gradient pairs each input with the upstream value of each neuron, and adds over the batch. The bias gradient only adds, because a bias enters every sample with the factor 1. The input gradient sends each sample's upstream row back through the weights. None of these is a new value for a parameter: the optimiser of [post 22](nn-022) subtracts the first two, scaled by the learning rate.

This is a contract. A component with `forward`, `backward` and `dinputs` fits anywhere in a stack, and one with parameters also stores a gradient for each parameter array.

## 2. `Layer_Dense` with a backward method

```python
class Layer_Dense:

    def __init__(self, n_inputs, n_neurons):
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.inputs = inputs                                    # cached for backward
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)          # shape of weights
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)   # shape of biases
        self.dinputs = np.dot(dvalues, self.weights.T)          # shape of inputs
```

**The nail is the first line of `forward`.** Without it, the first line of `backward` has nothing to multiply, and Python stops with `AttributeError: 'Layer_Dense' object has no attribute 'inputs'`. You get the same message if you call `backward` before any `forward`.

> **Watch out.** `self.inputs = inputs` copies nothing. It gives a second name to an array that already exists, which costs next to nothing. But if somebody changes that array in place before `backward` runs, the slip on the nail changes too.

**Nothing accumulates.** Each of the three lines assigns a fresh array. The gradients of one batch never mix with those of the next, and there is nothing to reset.

> **Predict first.** A layer has run `forward`. Before its `backward`, a careless loop already updates `layer.weights`. The `dvalues` that arrive are correct. Which results no longer fit that forward pass?
>
> - **A.** `dweights`, because it is the gradient of the weights
> - **B.** `dinputs`, because it is made with the weights
> - **C.** All three, because the layer is a different one now

<details>
<summary>Check your prediction</summary>

**B.** Look at what each line reads. `dweights` needs the cached inputs and `dvalues`, and `dbiases` only `dvalues`. The third line alone reads `self.weights`, and finds the new ones. It then hands a wrong gradient to the layer before. So update only after the whole backward pass is done.

</details>

**The bias line keeps its row.** `keepdims=True` gives the sum the shape `(1, n_neurons)` of the biases ([post 05](nn-005)). Without it, the updated biases would be the same. But a gradient should have the shape of the array it updates, because then other slips are easy to see.

> **Tip.** After the first backward pass, compare `dbiases.shape` with `biases.shape`. If you forget the axis, one number moves every bias by the same amount. If you keep `keepdims=True` and sum over `axis=1`, you get one number per sample, and `biases - lr * dbiases` quietly turns one row of biases into one row per sample. The forward pass complains only later, and not for every batch size. [`what_can_go_wrong.py`](codebox) tries these variants.

### 2.1. The weight layout and where the transposes come from

The class stores one *column* of weights per neuron, shape $(n, m)$ for $n$ inputs and $m$ neurons. The transposes belong to this layout. For a batch of $N$ samples, the weight gradient has the shapes $(n, N) \cdot (N, m) \rightarrow (n, m)$, and the input gradient $(N, m) \cdot (m, n) \rightarrow (N, n)$. The first product adds over the samples, and the second over the neurons.

Posts [13](nn-013) and [14](nn-014) stored the transpose, one *row* per neuron ([post 14](nn-014), section 8).

## 3. A numerical check against posts 13 to 15

[`backward_classes.py`](codebox) runs the class on familiar numbers: the weights of post 13, now one column per neuron, and the batch of [post 14](nn-014), section 6.1. As there, every neuron gets an upstream value of 1 from the first sample, 2 from the second and 3 from the third. After both passes, the layer holds:

```text
dweights (4, 3)
[[ 0.5  0.5  0.5]
 [20.1 20.1 20.1]
 [10.9 10.9 10.9]
 [ 4.1  4.1  4.1]]
dbiases (1, 3)
[[6. 6. 6.]]
dinputs (3, 4)
[[1.5 1.8 2.1 2.4]
 [3.  3.6 4.2 4.8]
 [4.5 5.4 6.3 7.2]]
```

You can follow each by hand:

- **`dweights`:** the first inputs of the samples are 1, 2 and $-1.5$, so the first entry is $1 \cdot 1 + 2 \cdot 2 + (-1.5) \cdot 3 = 0.5$. Post 14 printed the same twelve numbers as rows, and here they stand in columns.
- **`dbiases`:** each entry is $1 + 2 + 3 = 6$.
- **`dinputs`:** the first entry adds the weights that leave input 1, $0.1 + 0.5 + 0.9 = 1.5$. The first row is the $[1.5, 1.8, 2.1, 2.4]$ of [post 15](nn-015), and the other rows are 2 and 3 times it, as their upstream rows are.

So the class is a faithful copy of the formulas, which posts 14 and 15 have measured. Still untested is how classes work together: the caches and the hand-off. For that we need a second class.

## 4. ReLU with a backward method

The slope of ReLU is 1 where its input was positive, and 0 elsewhere. At exactly 0 there is no slope, and this series takes 0 ([post 10](nn-010)). For one element with $a = \max(0, z)$:

$$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial a} \cdot \mathbb{1}[z > 0]$$

The **indicator** $\mathbb{1}[\cdot]$ is 1 if the condition holds and 0 otherwise. So the gradient passes unchanged, or it is replaced by 0.

```python
class Activation_ReLU:

    def forward(self, inputs):
        self.inputs = inputs                                    # cached for backward
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()                           # the caller's array stays intact
        self.dinputs[self.inputs <= 0] = 0                      # closed gates pass nothing back
```

ReLU has no weights and no biases, so `dinputs` is its only gradient. For the inputs $[1, -2, 3]$ and the upstream gradient $[5, 6, 7]$, it is $[5, 0, 7]$. The gate at $-2$ is closed, and the 6 that arrived there is dropped.

> **Find the mistake.** "ReLU cuts off everything below zero," says a colleague, "so its backward pass does the same to the gradient. I write `self.dinputs = np.maximum(0, dvalues)`, and then I need no cache." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The gate depends on the input, and not on the gradient.** In our example, all three upstream values are positive, so the colleague's line returns $[5, 6, 7]$ and lets the 6 through a closed gate. It also stops gradients that should pass. A negative one is ordinary: it says that the loss falls when this output grows. With $[-5, 6, 7]$, the right answer is $[-5, 0, 7]$, and the line gives $[0, 6, 7]$.

</details>

`dvalues` does not tell which inputs were positive, so ReLU needs a nail too. Its cached *output* would serve as well, because it is positive exactly where the input is. [Post 17](nn-017) meets activations whose slope is easiest to write from the output.

### 4.1. Why a copy and not an assignment

Why does `backward` begin with `.copy()`? Because the next line writes into the array:

![At the top, self.inputs reads 1, minus 2, 3, with the gate at minus 2 closed, and the caller hands in dvalues 5, 6, 7. Two panels run the two lines of backward. In the left panel, headed Without .copy(), dvalues and self.dinputs are two names for one array, which reads 5, 0, 7 after the masking line; its 0 is outlined in red, because the caller's 6 is now 0. In the right panel, headed With .copy(), they are two arrays: dvalues still reads 5, 6, 7, labelled unchanged, and self.dinputs reads 5, 0, 7, labelled masked.](diagrams/02-copy-not-alias.svg)

*Look at the array that the caller still holds after each version.*

`self.dinputs = dvalues` would only give the caller's array a second name, an **alias**. The mask would then write its zeros into it. The copy costs a little memory and keeps a promise: `backward` reads its argument and does not change it.

> **Predict first.** We leave out `.copy()` in a network of a dense layer, a ReLU and another dense layer. The ReLU then writes into the `dinputs` of the second layer. Which weight and bias gradients of the network come out wrong?
>
> - **A.** None, because the damage comes too late for them
> - **B.** Those of the first dense layer, because the damaged array flows back to it
> - **C.** Those of the second dense layer, because the damaged array is its own

<details>
<summary>Check your prediction</summary>

**A.** The first layer receives the masked array, which is what it should get. The second layer has already computed its weight and bias gradients when the ReLU runs, and they live in other arrays. Only `dense2.dinputs` is wrong, and nobody in this chain reads it again. The bug waits until somebody does. For example, when the outputs of two components are added, both receive the same `dvalues`, and one could mask the gradient of the other.

</details>

## 5. Caching: what each class stores

So each `forward` keeps what its `backward` will need:

| Class | Cached in `forward` | Why `backward` needs it |
|---|---|---|
| `Layer_Dense` | `self.inputs` | the weight gradient is $\mathbf{X}^{\top}$ times the upstream gradient |
| `Activation_ReLU` | `self.inputs` | the mask is 0 where the input was not positive |

The dense layer also needs its weights, but they are on the layer anyway.

> **Watch out.** The nail holds one slip. Suppose you score a validation batch of the same size between `forward` and `backward`. Every layer then caches the new batch, and the gradient pairs inputs with an upstream gradient that never belonged to them. The shape of `dweights` is right, and no error is raised.

## 6. The backward chain, previewed

Softmax and the loss have no `backward` yet, so we borrow a stand-in from posts 14 and 15. The outputs of each sample are added to $\hat{y}_i$ (the column `Y`), and $L$ is the mean of $\hat{y}_i^2$ over the $N$ samples. Its gradient with respect to the last output is $2 \hat{y}_i / N$ in every column of row $i$.

```python
dense1 = Layer_Dense(4, 3)
activation1 = Activation_ReLU()
dense2 = Layer_Dense(3, 2)

# Forward pass, left to right.
dense1.forward(X)
activation1.forward(dense1.output)
dense2.forward(activation1.output)

# A stand-in for the softmax and loss of posts 18 and 19: L = mean over the batch of
# (the sum of each sample's outputs) squared, the loss of posts 14 and 15.
Y = np.sum(dense2.output, axis=1, keepdims=True)                # (3, 1)
loss = np.mean(Y ** 2)
dloss = 2 * Y / len(X) * np.ones_like(dense2.output)            # (3, 2): dL/d(dense2.output)

# Backward pass, right to left: each dinputs is the next call's dvalues.
dense2.backward(dloss)
activation1.backward(dense2.dinputs)
dense1.backward(activation1.dinputs)
```

The same three objects are called in the opposite order, and each gets the `dinputs` of the one called before it. The array changes its width on the way: `dense2` receives `(3, 2)`, one column for each of its neurons, and returns `(3, 3)`, one column for each neuron of `dense1`. Two of the nine ReLU gates were closed, and `activation1.dinputs` has zeros in two places.

<details>
<summary>Show the script's output</summary>

```text
== Section 6: a Dense, ReLU, Dense chain, forward and then backward
loss 1.029e-07
array                 shape     gradient              shape
dense1.weights        (4, 3)    dense1.dweights       (4, 3)
dense1.biases         (1, 3)    dense1.dbiases        (1, 3)
dense2.weights        (3, 2)    dense2.dweights       (3, 2)
dense2.biases         (1, 2)    dense2.dbiases        (1, 2)
dloss                 (3, 2)    -> dense2.backward
dense2.dinputs        (3, 3)    -> activation1.backward
activation1.dinputs   (3, 3)    -> dense1.backward
dense1.dinputs        (3, 4)    the gradient at the data; nothing reads it
closed ReLU gates: 2 of 9; zeros in activation1.dinputs: 2
```

The loss is tiny because the weights start at a scale of 0.01 ([post 04](nn-004)).

</details>

## 7. Make it run: a gradient check on the classes

Now we test the two classes together. A **gradient check** compares each gradient with the central difference of [post 10](nn-010), which uses only the forward pass. [`gradient_check.py`](codebox) moves one number by $+h$ and by $-h$, measures the loss both times, and takes the slope:

```python
def numerical_gradient(loss_fn, array, h=1e-5):
    """Central difference on every entry of array, which is changed in place and restored."""
    grad = np.zeros_like(array)
    for index in np.ndindex(array.shape):
        saved = array[index]
        array[index] = saved + h
        plus = loss_fn()
        array[index] = saved - h
        minus = loss_fn()
        array[index] = saved
        grad[index] = (plus - minus) / (2 * h)
    return grad
```

`loss_fn` takes no arguments and runs the whole forward pass. So the function can check any array which that pass reads: weights, biases, or the data `X`.

For the comparison we take the **relative error** $|a - n| / \max(|a|, |n|)$ of each entry, with $a$ from `backward` and $n$ from the measurement. If both are exactly 0, it counts as 0. The check reports the largest value in each array, and as in post 14, the pass mark is $10^{-7}$.

The script builds the chain of Section 6 on five random samples, in float64. It draws all weights and biases from a standard normal distribution, so that the gradients are not all tiny. On seed 0, all five gradients pass, with errors of at most $1.2 \times 10^{-10}$.

No step crosses a corner of the ReLU, because the pre-activation closest to 0 is 0.091 in size.

### A check that should fail

Would the check notice a mistake? We break the ReLU on purpose, and return `dvalues.copy()` without the mask. All shapes are right, and no error is raised. But now `dense1.dweights`, `dense1.dbiases` and `dense1.dinputs` fail, with relative errors of 1.8, 1.0 and 1.3.

The two parameter gradients of `dense2` still pass, because they are finished before the ReLU is called. This narrows the search to what runs after them: the `dinputs` line of `dense2`, the ReLU, and `dense1` itself.

<details>
<summary>Show both checks on seed 0</summary>

```text
== Activation_ReLU as written, seed 0
loss 0.6880; closed ReLU gates 13 of 15; smallest |Z1| 0.091
dense2.dweights  (3, 2)  largest relative error 7.2e-12  pass
dense2.dbiases   (1, 2)  largest relative error 6.5e-12  pass
dense1.dweights  (4, 3)  largest relative error 4.0e-11  pass
dense1.dbiases   (1, 3)  largest relative error 2.4e-12  pass
dense1.dinputs   (5, 4)  largest relative error 1.2e-10  pass
loss evaluations for the numerical side: 86; backward calls: 3

== ReLU backward without the mask, seed 0
loss 0.6880; closed ReLU gates 13 of 15; smallest |Z1| 0.091
dense2.dweights  (3, 2)  largest relative error 7.2e-12  pass
dense2.dbiases   (1, 2)  largest relative error 6.5e-12  pass
dense1.dweights  (4, 3)  largest relative error 1.8e+00  FAIL
dense1.dbiases   (1, 3)  largest relative error 1.0e+00  FAIL
dense1.dinputs   (5, 4)  largest relative error 1.3e+00  FAIL
loss evaluations for the numerical side: 86; backward calls: 3
```

</details>

### More than one seed

One seed is one network, and seed 0 is a lopsided one. Thirteen of its 15 gates are closed, and an entry that is 0 on both sides agrees without testing any arithmetic. So the script repeats both checks for seeds 0 to 9.

> **Predict first.** On another network, `backward` is just as right, and the measurement is off by about $10^{-11}$ at every entry. The largest gradient is 2, and the smallest is 0.000005. What does the check report?
>
> - **A.** About $5 \times 10^{-12}$, a pass
> - **B.** About $10^{-11}$, a pass
> - **C.** About $2 \times 10^{-6}$, a fail

<details>
<summary>Check your prediction</summary>

**C.** The relative error divides the gap by the size of the gradient, and the check reports the worst entry. At the smallest gradient, that is $10^{-11} / 0.000005 = 2 \times 10^{-6}$, twenty times the pass mark. Answer A is the relative error at the largest gradient, and B is the absolute gap. The code is right all the same.

</details>

![A chart of the largest relative error over the five gradients, on a log scale from 10 to the minus 12 up to 10, for seeds 0 to 9. Red triangles, the ReLU backward without the mask, lie between 1.1 and 1.9 on every seed. Blue circles, the classes as written, lie in the shaded region below the pass line at 10 to the minus 7 on nine seeds, from 1.2 times 10 to the minus 10 upwards; seed 2 sits above it at 4.8 times 10 to the minus 6, at an entry of minus 2.58 times 10 to the minus 6 that is off by only 1.2 times 10 to the minus 11.](diagrams/03-gradient-check.svg)

*One network per seed, checked with the right ReLU and with the broken one.*

The broken ReLU fails on every seed, with errors from 1.1 to 1.9. The correct classes pass on nine seeds, and on seed 2 they miss the mark, at $4.8 \times 10^{-6}$. The measurement there is off by only $1.2 \times 10^{-11}$, as on other seeds that pass. But the gradient itself is tiny.

> **Tip.** When a check fails, look at the absolute gap and at the size of the gradient. An ordinary gap on an entry near zero points to rounding. An error near 1 on gradients of ordinary size points to a bug. [Post 21](nn-021) comes back to this for a whole network.

<details>
<summary>Show the table for all ten seeds</summary>

```text
seed   without the mask   as written   at an entry of     analytic value   absolute gap
   0            1.8e+00      1.2e-10   dense1.dinputs           1.67e-02        2.0e-12
   1            1.8e+00      5.3e-09   dense1.dinputs           7.26e-04        3.9e-12
   2            1.6e+00      4.8e-06   dense1.dinputs          -2.58e-06        1.2e-11
   3            1.7e+00      5.9e-10   dense1.dweights         -2.94e-01        1.7e-10
   4            1.7e+00      4.1e-08   dense1.dinputs          -1.58e-03        6.5e-11
   5            1.1e+00      1.8e-09   dense1.dinputs          -1.98e-02        3.5e-11
   6            1.1e+00      7.3e-09   dense1.dweights         -5.19e-03        3.8e-11
   7            1.4e+00      5.0e-10   dense1.dinputs          -4.37e-02        2.2e-11
   8            1.6e+00      1.2e-08   dense1.dinputs          -7.48e-03        9.2e-11
   9            1.9e+00      1.7e-09   dense1.dweights          4.36e-03        7.3e-12
```

The last three columns belong to the classes as written.

</details>

## Case file: the old maps in room three

The museum below is invented, and so are its numbers. The rules that you need come from this post.

Old maps suffer when the air is too dry or too damp. In room three, eight showcases have four sensors each. Their readings, each the distance above or below the wanted value, stand in one NumPy array of shape `(8, 4)`. The sensor program refreshes this array every few minutes, always in place. A small network, `dense1`, a ReLU and `dense2`, reads it and suggests how much water to add. A guard decides, often hours later. Only then does the program compute the loss and run the backward pass.

On a file of old recordings, the network learned. In room three, it does not. The team saved a copy of the readings at the start of one real training step, and compared the gradients of that step with central differences on the copy:

| Gradient | Largest relative error |
|---|:---:|
| `dense2.dweights` | $1.4 \times 10^{-11}$ |
| `dense2.dbiases` | $5.3 \times 10^{-11}$ |
| `dense1.dweights` | 1.9 |
| `dense1.dbiases` | $1.2 \times 10^{-9}$ |
| `dense1.dinputs` | $3.1 \times 10^{-9}$ |

> **Case question 1.** Which explanation fits the table?
>
> - **A.** What `dense1` had cached was changed after its `forward` call
> - **B.** Another batch went through the whole network before the backward pass
> - **C.** The mask of the ReLU is missing

<details>
<summary>Check your answer</summary>

**A.** Only one gradient is wrong, and its line is the only one in `dense1.backward` that reads the cached inputs. The cache is a second name for the sensor array, and the sensors have refreshed it in the meantime. With B, `dense2` would have a new cache as well, and `dense2.dweights` would fail too. With C, `dense1.dbiases` and `dense1.dinputs` would also be wrong, because they are made from what the ReLU returns.

</details>

> **Case question 2.** Which repair do you sign?
>
> - **A.** Call `dense1.forward` once more, just before the backward pass, so that its cache is fresh
> - **B.** Copy the readings at the start of each step, and give the network the copy
> - **C.** Write `self.dinputs = dvalues.copy()` in the ReLU

<details>
<summary>Check your answer</summary>

**B.** Nobody else writes into the copy, so the cache still holds what the layer saw. Answer A caches the *new* readings, while the upstream gradient belongs to the old ones. Answer C is good practice, but it protects the array that comes in from behind, and not the one from the front.

</details>

<details>
<summary>Close the case</summary>

You sign the copy, one small array per step, taken when no refresh is under way. The file of recordings could not show the bug, because nobody overwrote it. So the comparison stays, and runs in room three. Whether the suggestions get better, the next weeks will show.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Leaving `self.inputs = inputs` out of `forward`, or calling `backward` first. This one does raise an error.
2. Changing the cache before `backward` runs, with another `forward` or by writing into the input array.
3. Updating the weights before the backward pass is done.
4. Masking by the sign of the gradient instead of the sign of the input.
5. Leaving out `.copy()`. The gradient check does not catch it in a plain chain.
6. Reading a relative error without the size of the gradient beside it.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.5 (MIT Press, 2016). The general algorithm. [Section 11.5](https://www.deeplearningbook.org/contents/guidelines.html) compares a backward pass with finite differences.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020). The source of the class design and of the names `dvalues` and `dinputs`.

## What to read next

- **[Post 17 - Backpropagation through activation functions](nn-017):** the ReLU step in more detail, the same pattern for sigmoid and tanh, and why softmax does not fit it.
- **[Post 20 - Assembling full backpropagation](nn-020):** the chain of Section 6 with the real softmax and loss at its end.
