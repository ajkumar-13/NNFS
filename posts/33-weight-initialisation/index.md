# 33 - Weight initialisation

> **TL;DR.** Since [post 04](nn-004), our layers have started with weights of `0.01 * randn`, a cautious choice for shallow networks. In this post we send a signal through ten layers, and ask which starting scale brings it through in one piece, forwards and backwards. We derive Glorot's and He's answers, build both into `Layer_Dense`, and learn what the first losses of a run give away.

![A log-scale chart of the standard deviation of each layer's activations in ten 64-neuron ReLU layers on seed 0. At scale 0.01 it falls from 0.0036 at layer 1 to 1.3 times 10 to the minus 14 at layer 10, with Glorot from 0.062 to 0.0017, and with He it stays between 0.22 and 0.36. A table below gives the factor per layer on the mean square, mean over seeds 0 to 99: predicted 0.0032, 0.5 and 1, measured within 4 percent of each, forward and backward.](diagrams/01-activation-spread-by-depth.svg)

*The same random weights at three scales. The **mean square** is the mean of the squared values.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **A dense layer multiplies the mean square of its input by $n_\text{in} \cdot \text{Var}(W)$.** On the way back, the factor for the gradient is $n_\text{out} \cdot \text{Var}(W)$.
- **ReLU keeps half of the mean square.** He initialisation, $\text{Var}(W) = 2/n_\text{in}$, makes up for that. Glorot initialisation, $2/(n_\text{in} + n_\text{out})$, balances the two directions for activations such as tanh.
- **Depth turns a small error into a large one.** With the scale 0.01 and 64 neurons, each ReLU layer keeps 0.0032 of the mean square.
- **Too small looks like this:** the loss starts at $\ln C$ for $C$ classes and stays there, without an error.
- **Too large looks like this:** a finite first loss far above $\ln C$, and `nan` after the first plain gradient step.
- **On our network with one hidden layer, both new scales beat 0.01 on the training data,** on 19 and 20 of 20 seeds. He was not ahead of Glorot there.

**Have ten minutes?** Read [Section 4](#4-he-initialisation-relu-keeps-half-of-the-mean-square) for He's 2, and [Section 7](#7-symptoms-of-a-wrong-scale) for the symptoms.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 04 - The Dense layer class and spiral data](nn-004), [Post 06 - Activation functions: ReLU and Softmax](nn-006), [Post 16 - Coding backpropagation](nn-016).
>
> **Safe to skip?** Yes, if you can derive the weight variances $2/(n_\text{in} + n_\text{out})$ and $2/n_\text{in}$, and can tell a vanished forward pass from an exploded one by the first losses of a run.
>
> **After reading, you will be able to:**
>
> - Derive the variance-preservation argument behind Glorot and He initialisation.
> - Implement both in Layer_Dense through an init argument and say which one fits which activation.
> - Recognise the symptoms of bad initialisation: gradients near zero, a NaN loss in the first steps, a plateau from the start.

---

## 1. The question: why does a fixed scale work in a shallow network and fail in a deep one?

A village football club has lost the original of its membership form. So every January, the secretary copies last year's copy. The machine prints a little too pale: each copy keeps 80 percent of the darkness of the one before. After ten years, about a tenth of the darkness is left, because $0.8^{10} \approx 0.11$. The tennis club's machine prints too dark, and every speck of dust grows until nobody finds the line for the signature.

A deep network is such a chain. Each layer multiplies its input by its weights and hands on the result, and the gradient returns through the same weights. We want a machine that hands on the darkness it was given.

In [post 04](nn-004), a signal went through six layers of 64 neurons. At the scale 0.01 it shrank about 12 times per layer, and $1/\sqrt{64} = 0.125$ kept its size. Now we add ReLU, the way back, and training: **which weight scale lets signal and gradient keep their size through many layers, and how does a network behave when the scale is wrong?**

## 2. One linear layer: the factor $n_\text{in} \cdot \text{Var}(W)$

Take one neuron with $n_\text{in}$ inputs. The biases start at zero, so its pre-activation is a sum:

$$z_k = \sum_{j=1}^{n_\text{in}} w_{kj} \, x_j$$

Two assumptions hold for a layer that has just been created:

1. The weights are drawn independently from one distribution that is symmetric about 0. So their mean is 0, and their variance $\text{Var}(W)$ is simply the mean of their squares.
2. The weights are independent of the inputs $x_j$.

Hold the inputs fixed, and average over the draw of the weights. For the mean square of $z_k$, we multiply the sum by itself:

$$\mathbb{E}\left[ z_k^2 \right] = \sum_{j} \sum_{j'} \mathbb{E}\left[ w_{kj} \, w_{kj'} \right] x_j \, x_{j'} = \text{Var}(W) \sum_{j=1}^{n_\text{in}} x_j^2$$

The terms with $j \ne j'$ vanish, because two independent weights of mean 0 have $\mathbb{E}[w_{kj} w_{kj'}] = 0$. Each term with $j = j'$ leaves $\text{Var}(W) \, x_j^2$. Now write the sum as $n_\text{in}$ times $\overline{x^2}$, the mean square of the inputs:

$$\mathbb{E}\left[ z_k^2 \right] = n_\text{in} \cdot \text{Var}(W) \cdot \overline{x^2}$$

**One linear layer multiplies the mean square of its input by $n_\text{in} \cdot \text{Var}(W)$.** In a stack of equal layers, it is applied once per layer. Above 1, the signal grows exponentially with depth (**exploding activations**), and below 1 it fades (**vanishing activations**). For 64 inputs and the scale 0.01, the factor is $64 \cdot 0.01^2 = 0.0064$. Its root, 0.08, is the shrinkage of post 04. The factor is 1 for

$$\text{Var}(W) = \frac{1}{n_\text{in}}$$

This is a standard deviation of $1/\sqrt{n_\text{in}}$, the scale that LeCun, Bottou, Orr and Müller recommended in 1998.

> **Find the mistake.** "Then I need no random numbers," says a colleague. "With 64 inputs, I set every weight to $1/\sqrt{64} = 0.125$. The mean of the squared weights is $1/64$, just as the formula asks." What goes wrong?

<details>
<summary>Show the mistake</summary>

**The cross terms no longer vanish,** because equal weights are not independent draws around 0. If all 64 inputs are 1, the output is $64 \cdot 0.125 = 8$, and the mean square is 64 in place of 1. And all neurons of the layer compute the same thing, the symmetry of post 04.

</details>

## 3. Glorot initialisation: the backward pass has a factor too

`Layer_Dense.backward` sends the gradient back with `np.dot(dvalues, self.weights.T)` ([post 16](nn-016)). For one input, this is a sum over the $n_\text{out}$ neurons of the layer:

$$\frac{\partial L}{\partial x_j} = \sum_{k=1}^{n_\text{out}} w_{kj} \, \frac{\partial L}{\partial z_k}$$

This is the sum of Section 2 with $n_\text{out}$ terms. We need one more assumption:

3. The weights are independent of the gradient $\partial L / \partial z_k$ that arrives from above.

Then the same steps give a factor of $n_\text{out} \cdot \text{Var}(W)$ on the mean square of the gradient. This is only roughly true, because that gradient comes from a forward pass through these very weights.

So the signal wants a variance of $1/n_\text{in}$, and the gradient $1/n_\text{out}$. A layer with two different sizes cannot have both. Glorot and Bengio (2010) proposed a compromise, with the average of the two sizes:

$$\text{Var}(W) = \frac{2}{n_\text{in} + n_\text{out}}$$

This is **Glorot initialisation**, also called **Xavier initialisation** after the first name of its first author. The paper draws from a uniform distribution on $(-a, a)$, with $a = \sqrt{6/(n_\text{in} + n_\text{out})}$. Its variance is $a^2/3$, which is the value above. We draw from a normal distribution instead, because only the variance enters the derivation.

Tanh ([post 17](nn-017)) keeps 98 percent of the mean square of values with a standard deviation of 0.1, but only 39 percent at 1. So Glorot's factor of 1 fits a tanh layer while the values stay small. ReLU is different.

## 4. He initialisation: ReLU keeps half of the mean square

ReLU replaces every negative pre-activation by zero, $a_k = \max(0, z_k)$. The weights are symmetric about zero, so $z_k$ is too. The negative half is lost, and the positive half carries half of the total of $z_k^2$:

$$\mathbb{E}\left[ a_k^2 \right] = \frac{1}{2} \, \mathbb{E}\left[ z_k^2 \right]$$

![Left, the density of a zero-centred normal pre-activation z, its negative half shaded red and labelled set to 0, its positive half blue and labelled kept. Right, the ReLU output a: the same blue half, and a spike at a = 0 that holds half of the draws. A table gives the fraction of outputs at 0 as 1/2, measured 0.4995, the ratio of mean squares as 1/2, measured 0.5003, and the ratio of variances as 1/2 minus 1/(2π) = 0.3408, measured 0.3408.](diagrams/02-the-factor-of-two.svg)

*Half of the mean square survives. The variance falls further, to 0.34 for a normal $z$, because the outputs now have a positive mean.*

The next layer scales the mean square of what it receives, so the half is the number that counts. With the *variance* in its place, the rule of Section 2 is right only for inputs with mean 0, and the outputs of a ReLU do not have that ([`variance_factors.py`](codebox)).

<details>
<summary>Show how wrong the variance can be, and the script's output</summary>

For 64 inputs with a mean near 1, the factor of Section 2 is right within 0.2 percent for the mean square. For the variance, it is wrong by a factor of 14.

First the ReLU, on a million draws. Then one linear layer with 64 inputs, at the scale 0.01 (`small`), at Glorot's scale (`xavier`), and at the scale that we derive next (`he`).

```text
ReLU: fraction of zeros 0.4995
ReLU: mean square of a / mean square of z = 0.5003   (closed form 1/2)
ReLU: variance of a / variance of z       = 0.3408   (closed form 1/2 - 1/(2 pi) = 0.3408)
```

```text
input: mean 1.0008, mean square 1.0790, variance 0.0775
init     n_in * Var(W)   mean square of z / mean square of x   variance of z / variance of x
small    0.0064          0.0064                                0.0890
xavier   1.0000          0.9982                                13.9031
he       2.0000          1.9963                                27.8063
```

</details>

A dense layer followed by a ReLU multiplies the mean square by

$$\frac{n_\text{in} \cdot \text{Var}(W)}{2}$$

He, Zhang, Ren and Sun (2015) set this factor to 1:

$$\text{Var}(W) = \frac{2}{n_\text{in}}$$

This is **He initialisation**, also called **Kaiming initialisation**. The 2 is not tuned. It undoes the halving.

On the way back, ReLU sets the gradient to zero wherever its gate was closed, which is again half of the entries. One last assumption:

4. Whether a gate is open is independent of the gradient that arrives at it.

Then the backward factor of a dense layer with its ReLU is $n_\text{out} \cdot \text{Var}(W) / 2$. With He's variance, that is $n_\text{out}/n_\text{in}$.

> **Predict first.** Ten ReLU layers with He's weights have 64 and 256 neurons in turn: from 64 inputs to 256 neurons, back to 64, and so on, until the tenth layer ends with 64. A gradient travels back through all ten. By the derivation, which factor does its mean square pick up in total?
>
> - **A.** $4^{10}$, about a million
> - **B.** 1
> - **C.** $4^5$, about a thousand

<details>
<summary>Check your prediction</summary>

**B.** Five layers multiply by $256/64 = 4$, and five by $64/256 = 1/4$. Each layer's $n_\text{out}$ is the next one's $n_\text{in}$, so the sizes in the middle cancel, and the last over the first remains, whatever the depth. That is why He's formula needs no average of the two sizes.

</details>

So Glorot's scale belongs to tanh, and He's to ReLU. Equal ReLU layers with Glorot's scale keep only half of the mean square each, and with the fixed 0.01 and 64 inputs $64 \cdot 0.01^2 / 2 = 0.0032$.

## 5. Ten layers, measured forward and backward

[`ten_layers.py`](codebox) puts the four assumptions to the test. The spiral data goes through ten layers of 64 neurons, a ReLU after each, and an output layer, without training.

The chart at the top shows seed 0. With 0.01, the standard deviation of the activations falls by eleven orders of magnitude between layers 1 and 10, with Glorot by a factor of 36, and with He it stays between 0.22 and 0.36.

The derivation speaks of the average over all draws. On seed 0 alone, He's factors run from 0.66 to 1.39. The table in the figure averages over 100 seeds. **Forward, every mean lies within 4 percent of the prediction, and backward within 2 percent.** Assumptions 3 and 4 are not exact, and do little harm here.

For learning, a faded signal is worse than it looks. The gradient of a weight is a product of what arrives from below and what arrives from above. Near the input, the signal is strong and the gradient has faded. Near the output, it is the other way round. So with 0.01, the weight gradients are tiny in *every* layer.

<details>
<summary>Show the script's output</summary>

On seed 0, the typical size of the weight gradients with 0.01 is below $10^{-15}$ in every layer, against 0.002 to 0.016 with He.

The standard deviation of each layer's activations on seed 0. A positive factor on the weights changes the size of a pre-activation and not its sign, so the zeros are the same for all three.

```text
layer   small       xavier      he          fraction of zeros (the same for all three)
1       3.565e-03   6.205e-02   3.565e-01   0.508
2       1.705e-04   3.710e-02   3.014e-01   0.543
3       9.798e-06   2.665e-02   3.062e-01   0.522
4       4.836e-07   1.644e-02   2.672e-01   0.538
5       3.096e-08   1.316e-02   3.024e-01   0.414
6       1.674e-09   8.890e-03   2.889e-01   0.539
7       1.049e-10   6.963e-03   3.200e-01   0.419
8       5.888e-12   4.887e-03   3.176e-01   0.604
9       2.875e-13   2.983e-03   2.742e-01   0.490
10      1.337e-14   1.734e-03   2.254e-01   0.550
loss at initialisation: small 1.0986123, xavier 1.0986607, he 1.1187940   (ln 3 = 1.0986123)
```

The factor on the mean square, averaged over seeds 0 to 99. Layer 1 has only two inputs, so its factor is $2 \cdot \text{Var}(W)/2$.

```text
init     forward, layer 1      forward, layers 2 to 10        backward, dense layers 2 to 10
         predicted  measured   predicted  measured            predicted  measured
small    0.0001     0.0001006  0.0032     0.0031 to 0.0032    0.0032     0.0032 to 0.0032
xavier   0.0303     0.0305     0.5        0.4846 to 0.5077    0.5        0.4922 to 0.5024
he       1          1.006      1          0.9692 to 1.0153    1          0.9896 to 1.0091
```

With tanh in place of ReLU, Glorot's forward factor is 0.94 to 0.99 per layer. He's variance is twice too large there. Tanh flattens large values, so the signal's factor is only 1.02 to 1.10 per layer, but the gradient's is 1.16 to 1.83.

</details>

## 6. The `init` argument of `Layer_Dense`

The class of [post 30](nn-030) gets one new argument. Only the constructor changes:

```python
    def __init__(self, n_inputs, n_neurons, init="he",
                 weight_regularizer_l1=0.0, weight_regularizer_l2=0.0,
                 bias_regularizer_l1=0.0, bias_regularizer_l2=0.0):
        # Added in post 33: the standard deviation of the initial weights.
        if init == "he":
            scale = np.sqrt(2.0 / n_inputs)
        elif init == "xavier" or init == "glorot":
            scale = np.sqrt(2.0 / (n_inputs + n_neurons))
        elif init == "small":
            scale = 0.01                        # the fixed scale of posts 04 to 32
        else:
            raise ValueError(f"unknown init: {init!r}")

        self.weights = scale * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
```

The names are lower case: `init="He"` stops with `ValueError: unknown init: 'He'`.

> **Watch out.** The default is `"he"`. An old script that calls `Layer_Dense(2, 64)` now starts with weights 100 times as large, and gets other results without an error. The numbers of posts 04 to 32 belong to `init="small"`.

Of our four projects, only the [binary classifier on two moons](nn-p02) has this argument. The others keep the fixed 0.01.

## 7. Symptoms of a wrong scale

Now we train on the 300 spiral points, with hidden layers of 64 ReLU neurons and the full batch.

<details>
<summary>The exact setup</summary>

`nnfs.init()` is called once, which sets float32. Each run then calls `np.random.seed(s)` and `spiral_data(samples=100, classes=3)`, and draws the weights layer by layer. The loss is softmax with cross-entropy. Plain gradient descent has a learning rate of 1.0, and Adam has 0.02 with a decay of 1e-5.

</details>

### Too small

We give ten hidden layers the scale 0.01 ([`symptoms.py`](codebox)). The outputs are practically zero, so softmax gives each class a third, and the first loss is $\ln 3 = 1.0986$, or $\ln C$ for $C$ classes ([post 08](nn-008)).

> **Predict first.** On seed 0, the largest gradient of any weight is $2.3 \times 10^{-15}$. Typical weights are around 0.01, and float32 stores about seven significant digits. We make one step of plain gradient descent with a learning rate of 1.0. How many of the 37,184 weights change?
>
> - **A.** All of them
> - **B.** Only those of the last layer
> - **C.** None of them

<details>
<summary>Check your prediction</summary>

**C.** Near 0.01, neighbouring float32 numbers lie $9.3 \times 10^{-10}$ apart. A step of $10^{-15}$ is lost in the rounding. Near zero the numbers lie closer, but even at our smallest weight, their distance is more than ten times the largest step. And the last layer is no exception: the gradient there is healthy, but the signal from below has vanished.

</details>

After 200 updates, the loss is still 1.0986 on each of seeds 0 to 4, under Adam too. No error appears.

### Too large

With plain `randn` weights, a scale of 1.0, the factor per ReLU layer is $64/2 = 32$. The outputs of the ten-layer network reach tens of millions.

> **Predict first.** How large is the loss of the *first* forward pass?
>
> - **A.** Around 10
> - **B.** `nan`
> - **C.** Tens of millions

<details>
<summary>Check your prediction</summary>

**A.** It is 10.76 on seed 0, and between 10.38 and 11.19 on ten seeds. The softmax of [post 06](nn-006) subtracts the largest logit first, so it does not overflow, and gives one class everything. If that is the wrong class, the clip of post 08 limits the loss to $-\ln 10^{-7} = 16.118$. About two thirds of the points are wrong, and $16.118 \cdot 2/3 = 10.745$.

The `nan` comes one update later, on all ten seeds with plain gradient descent. Gradients in the millions push the weights into the millions, and the next forward pass overflows float32. Adam produced none.

</details>

<details>
<summary>Show the script's output for two seeds</summary>

```text
seed  loss, first pass  largest |output|  largest |dweights|  first NaN loss, SGD at 1.0  loss at epoch 3 and at epoch 200, Adam at 0.02
   0           10.7564           4.5e+07             2.9e+06  epoch 1                      10.6379  2.2565
   1           10.7027           6.7e+07             3.4e+06  epoch 1                      10.6917  0.5373
```

Epochs count from 0, so epoch 1 is the second loss. Over ten seeds, the loss under Adam was between 9.51 and 11.23 after three updates, and between 0.16 and 2.26 after 200.

</details>

### How deep is too deep?

With 0.01, each extra hidden layer divides the first gradient by about 18, the root of $1/0.0032$. A plain gradient step shrinks with it. Adam divides each gradient by its own typical size ([post 27](nn-027)), so the factor cancels, until the gradient falls below Adam's $\epsilon = 10^{-7}$.

![Two panels of bands of the loss at epoch 500, each band spanning five seeds with one tick per seed, 0.01 in grey and He in blue, with a dashed line at ln 3. Plain gradient descent: with one hidden layer both scales end between 1.02 and 1.07; with two and three He ends between 0.38 and 0.59 while 0.01 stays between 1.07 and 1.10. Adam: 0.01 trains at two and four hidden layers, leaves one run at ln 3 at five and three at six, and He ends below 0.1 at every depth. Two columns give the runs below a loss of 1.0 and the first epoch below 1.0.](diagrams/03-depth-and-optimiser.svg)

*Five seeds per row, 501 epochs.*

Under plain gradient descent, 0.01 is stuck at $\ln 3$ with three hidden layers. Under Adam, the first run is lost at five, where the first gradients are well below $\epsilon$. He gets every run going with two or more hidden layers.

<details>
<summary>Show the numbers behind the figure</summary>

Plain gradient descent, seeds 0 to 4:

| Hidden layers | Loss at epoch 500, 0.01 | Loss at epoch 500, He |
|:---:|:---:|:---:|
| 1 | 1.0431 to 1.0713 | 1.0237 to 1.0604 |
| 2 | 1.0745 to 1.0946 | 0.4205 to 0.5755 |
| 3 | 1.0986 on all five seeds | 0.3769 to 0.5887 |

With two hidden layers, He is below a loss of 1.0 after 77 to 133 epochs on every seed.

Adam, seeds 0 to 4:

| Hidden layers | Largest first gradient, 0.01 | Runs with 0.01 that never go below 1.0 | Loss at epoch 500, 0.01 | Loss at epoch 500, He |
|:---:|:---:|:---:|:---:|:---:|
| 2 | $2.5 \times 10^{-5}$ to $3.8 \times 10^{-5}$ | 0 of 5 | 0.1189 to 0.2032 | 0.0251 to 0.0704 |
| 4 | $8.0 \times 10^{-8}$ to $1.1 \times 10^{-7}$ | 0 of 5 | 0.0513 to 0.3098 | 0.0144 to 0.0525 |
| 5 | $4.3 \times 10^{-9}$ to $6.8 \times 10^{-9}$ | 1 of 5 | 0.0956 to 1.0986 | 0.0121 to 0.0470 |
| 6 | $2.3 \times 10^{-10}$ to $4.6 \times 10^{-10}$ | 3 of 5 | 0.1120 to 1.0986 | 0.0111 to 0.0978 |

The two seeds that escape at six hidden layers need 186 and 191 epochs to pass a loss of 1.0, against 15 to 27 for He. Under Adam with He, every run at every depth is below 1.0 within 37 epochs.

</details>

> **Good to know.** The [two-moons project](nn-p02) shows the difference on held-out points. With two hidden layers of 16 neurons under Adam, He got 197 to 200 of 200 right on seeds 0 to 9, and 0.01 at most 181.

### Reading the first losses

For $C$ classes of equal size:

| First losses | Largest gradient | Reading |
|---|---|---|
| $\ln C$, and no change | many orders below the weights | vanished: scale too small for the depth |
| about $16 \cdot (1 - 1/C)$, then `nan`, or a slow fall under Adam | many orders above the weights | exploded: scale too large |
| near $\ln C$, and lower after a few steps | within a few orders of the weights | healthy |

> **Tip.** Before any training, send one batch through the network, and print the standard deviation of each layer's activations. If it falls or rises steadily, repair the scale first.

## 8. What changes for the series' own network

Does the scale matter with a single hidden layer? [`spiral_wins.py`](codebox) repeats the run of [post 28](nn-028), with Adam and 10,001 epochs, and changes only `init`. On the 300 *training* points, both new scales beat 0.01: He on 19 of 20 seeds, and Glorot on all 20.

> **Predict first.** The network uses ReLU. Which of the two new scales has the higher accuracy on 300 new *test* points?
>
> - **A.** He, on most of the 20 seeds
> - **B.** Each of them, on about half of the seeds
> - **C.** Glorot, on most of the 20 seeds

<details>
<summary>Check your prediction</summary>

**C.** Glorot was ahead on 17 of 20 seeds, with a mean of 81.48 percent against 78.72. On the training points, the two were about level.

This does not contradict Section 5. He's advantage repeats with depth, and here nothing repeats. The two differ mainly in the first layer, with a standard deviation of 1 for He and $\sqrt{2/66} = 0.17$ for Glorot. We have not tested whether that decides the result.

</details>

<details>
<summary>Show the ranges and counts over 20 seeds</summary>

The counts say on how many seeds the first of a pair has the higher accuracy.

```text
range and mean over the 20 seeds, in percent
init     training accuracy         test accuracy
small    78.00 to 96.67 (88.97)    61.33 to 83.00 (76.65)
he       91.33 to 99.33 (97.13)    72.00 to 84.33 (78.72)
xavier   95.67 to 99.33 (97.45)    76.67 to 86.00 (81.48)
seeds on which the first has the higher accuracy than the second, of 20; in brackets, seeds on which the two are equal
pair               training   test
he over small      19 (0)     12 (1)
xavier over small  20 (0)     15 (0)
xavier over he     11 (1)     17 (0)
```

On seed 0, the scale 0.01 reaches 96.33 percent on the training points, and He 91.33.

</details>

> **Watch out.** Our usual seed 0 is the only one of the 20 on which 0.01 beats He on the training points. That seed alone would have misled us.

## 9. Normalisation and depth

After the first update, nothing keeps the factors near 1. Much deeper networks therefore add parts that act at every step: **normalisation layers** rescale the activations, and **skip connections** carry the signal around a block of layers. *Convolutional Neural Networks from Scratch* builds both.

## 10. Make it run: the scripts

| Script | What it shows |
|---|---|
| [`network.py`](codebox) | the classes, and the weights that each `init` gives |
| [`variance_factors.py`](codebox) | the factors of Sections 2 to 4 |
| [`ten_layers.py`](codebox) | the ten layers of Section 5, with ReLU and with tanh |
| [`symptoms.py`](codebox) | ten hidden layers at the scales 0.01 and 1.0 |
| [`depth_sgd.py`](codebox), [`depth_small.py`](codebox), [`depth_he.py`](codebox) | the runs of the depth figure |
| [`spiral_wins.py`](codebox) | the three scales on the network of post 28, for seed 0 |

The counts over 20 seeds in Section 8 come from a run of about seven minutes.

## Case file: the break in the voice

The school is invented. The numbers come from small experiments on made-up recordings.

In a yodel, the voice jumps from the chest to the head. A yodelling school wants a network that tells beginners whether their break was clean, late or missing. It gets 12 measurements per recording, scaled to a mean square of 1. Eight hidden layers of 64 ReLU neurons follow.

The loss hardly moves. The author of the code is on tour, and has left a note: "He initialisation, uniform draw, biases zero." You draw the weights 50 times, and average the mean square of the activations after each layer:

| After layer | 1 | 2 | 3 | 4 | ... | 8 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Mean square | 0.334 | 0.113 | 0.037 | 0.012 | ... | 0.00015 |

> **Case question 1.** Which mistake in the code fits this table?
>
> - **A.** The 2 is missing: the variance is $1/n_\text{in}$
> - **B.** The limits are wrong: the draw runs from $-\sqrt{2/n_\text{in}}$ to $\sqrt{2/n_\text{in}}$
> - **C.** The two sizes are swapped: the variance is $2/n_\text{out}$

<details>
<summary>Check your answer</summary>

**B.** Each layer keeps a third. A uniform draw with the limit $a$ has the variance $a^2/3$, here $2/(3 n_\text{in})$. That makes the dense layer's factor $2/3$, and the ReLU halves it. The right limit is $\sqrt{6/n_\text{in}}$. Mistake A would leave a half per layer. Mistake C would show in the first layer alone, as $12/64$, because the later ones have as many neurons as inputs.

</details>

You correct the line. The technician objects: "I tried both lines on a network with *one* hidden layer, ten seeds each. The old one gets 60.9 percent of new recordings right, and yours 61.7. So we can leave the big network as it is."

> **Case question 2.** What do you answer?
>
> - **A.** "We cannot tell yet, because this was another network"
> - **B.** "Yes, because 0.8 points are too few to matter"
> - **C.** "No, because my line is ahead by 0.8 points"

<details>
<summary>Check your answer</summary>

**A.** With one hidden layer, the wrong factor is applied once, and with eight, eight times. We ran the big network too, for 100 epochs of plain gradient descent at a rate of 0.1. With the old line, the loss was still above 1.04 on all ten seeds, close to $\ln 3$. With the new one, it was between 0.27 and 1.00.

</details>

<details>
<summary>Close the case</summary>

The new line goes in, and the table is printed before every training. Then comes a surprise: the repaired big network gets 58.4 percent of new recordings right on average, and the small one 61.7. A good start makes a deep network trainable, and not necessarily better. The school takes the small one.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Carrying the fixed 0.01 into a deeper network, where the loss stays at $\ln C$ without an error.
2. Using Glorot's scale for a deep stack of ReLU layers.
3. Expecting `nan` in the first loss of an exploded network.
4. Running an old script with the new default.
5. Comparing two scales on one seed, or at another depth than the one you need.

## Further reading

- Glorot, X. and Bengio, Y., *["Understanding the Difficulty of Training Deep Feedforward Neural Networks"](https://proceedings.mlr.press/v9/glorot10a.html)* (AISTATS, 2010).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/optimization.html)*, section 8.4 (MIT Press, 2016).
- He, K., Zhang, X., Ren, S., and Sun, J., *["Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"](https://arxiv.org/abs/1502.01852)* (ICCV, 2015).
- LeCun, Y., Bottou, L., Orr, G. B., and Müller, K.-R., *["Efficient BackProp"](https://doi.org/10.1007/3-540-49430-8_2)* (Neural Networks: Tricks of the Trade, 1998).

## What to read next

- **[Post 34 - Sigmoid and binary cross-entropy](nn-034):** the output layer and the loss for two classes.
- **[Post 27 - Adam](nn-027):** why dividing by the size of the gradient lets a small scale survive a few more layers.
