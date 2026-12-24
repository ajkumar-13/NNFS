# 34 - Sigmoid and binary cross-entropy

> **TL;DR.** Our classifiers have one output for each class. With two classes, a single probability would tell us both, so in this post we find the activation and the loss for such a single output, and see whether the shortcut of [post 19](nn-019) survives. On paper this takes a page, but in the computer, a prediction can be so right that the loss breaks.

![The combined class Activation_Sigmoid_Loss_BinaryCrossentropy between the last dense layer and the loss. Its forward card takes the logits, shape N by 1, stores self.output, tagged cached, clips it and returns the mean loss, a float. A purple arrow carries loss_activation.output down into the backward card as dvalues, which computes dvalues minus y_true over samples, y-hat minus y over N, and a purple arrow carries dinputs, N by 1, left to the dense layer. A note says the clip acts in forward only; on the worked batch of 4 samples the loss is 1.1157 and the gradient -0.0298, 0.0672, 0.1556, -0.2381.](diagrams/01-combined-class.svg)

*The class that we build. A **logit** is the raw score of the last layer, and $N$ is the number of samples.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **Two classes need one output.** The sigmoid $\sigma(z) = 1/(1 + e^{-z})$ turns one logit into the probability of class 1. Class 0 gets the rest.
- **It is softmax in disguise.** For two softmax logits, the probability of class 1 is $\sigma(z_2 - z_1)$. Loss and gradient agree too.
- **Binary cross-entropy charges by how sure the wrong answer was.** A 0.5 costs 0.693, and a wrong 0.99 costs 4.605.
- **The gradient at the logit is $(\hat{y} - y)/N$.** The slope of the sigmoid cancels, so a badly wrong output still gets a full correction.
- **Rounding is the real trouble.** Choose the form of the sigmoid by the sign of $z$, clip inside the loss, and use the combined gradient. The two separate backward steps can return `nan` or 0 where the correction should be largest.
- **On two moons, both heads did equally well.** They got the same number of test points right on nine of ten seeds.
- **If several labels can be true at once,** each gets its own sigmoid.

**Have ten minutes?** Read [Section 4](#4-the-combined-gradient) for the derivation, and [Section 6](#6-checking-the-gradient) for what rounding does to it.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 19 - Softmax derivatives and the combined backward pass](nn-019).
>
> **Safe to skip?** Yes, if you can derive the gradient of binary cross-entropy at the logit, write a sigmoid that does not overflow, and say how one sigmoid output and two softmax outputs are related.
>
> **After reading, you will be able to:**
>
> - Derive the gradient of the mean binary cross-entropy with respect to a logit, the sigmoid output minus the label over the batch size.
> - Implement a numerically stable Activation_Sigmoid and the combined class Activation_Sigmoid_Loss_BinaryCrossentropy.
> - Choose between sigmoid plus binary cross-entropy and softmax plus categorical cross-entropy for a binary problem.

---

## 1. The question: what replaces softmax when there are two classes?

At a village fête, two teams pull on a rope. A ribbon hangs from its middle, between two chalk lines one metre apart, and the judge looks at nothing else. If the ribbon is 30 centimetres from the left line, it is 70 from the right one, so one number is enough.

Nor does the judge ask how strong the teams are. Put one more aunt on each side, equally strong, and the ribbon does not notice. Only the difference moves it.

Our softmax head keeps an account of both teams, with two logits and two probabilities. Let's take a single output $\hat{y}$ instead, and read it as the probability of class 1. Class 0 gets $1 - \hat{y}$, and the label $y$ is 0 or 1. **Which activation and which loss belong to that single output, and does the shortcut of [post 19](nn-019) survive?**

After 16 hidden neurons, the last layer then has 17 parameters instead of 34. Do we lose anything?

## 2. The sigmoid

The **sigmoid** turns any number into one between 0 and 1:

$$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

- **Range.** The output rises with the logit $z$, and is 0.5 at $z = 0$. On paper, it never quite reaches 0 or 1.
- **Symmetry.** $\sigma(-z) = 1 - \sigma(z)$, so the probability of class 0 is the sigmoid of the negated logit.
- **Slope.** $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, from [post 17](nn-017), Section 3.1. It is 0.25 at $z = 0$ and falls towards 0 on both sides, where the sigmoid is **saturated**, or nearly flat.

<details>
<summary>Show the three properties in numbers</summary>

From [`binary_classes.py`](codebox):

```text
z                    [-5.0000 -2.0000  0.0000  2.0000  5.0000]
sigma(z)             [0.0067 0.1192 0.5000 0.8808 0.9933]
sigma(z) + sigma(-z) [1.0000 1.0000 1.0000 1.0000 1.0000]
slope                [0.0066 0.1050 0.2500 0.1050 0.0066]
```

</details>

### 2.1. The overflow trap

Post 17 wrote the forward pass in one line, `1.0 / (1.0 + np.exp(-z))`. For a very negative $z$, the exponential is huge. `np.exp` overflows to `inf` above 709.78 in float64, and above 88.72 in float32. This form gets away with it: 1 divided by infinity is 0, as it should be, and you pay with a warning.

The same function can be written $e^z / (1 + e^z)$, and this form is dangerous. At $z = 720$ it divides infinity by infinity and returns `nan`.

![A grid of three rows, the naive form 1/(1 + e to the minus z), the other form e to the z over (1 + e to the z) and the stable form, and seven columns, the logits -1,000, -720, -40, 0, 40, 720 and 1,000, holding the printed float64 values. The naive form returns 0 with an overflow warning at -1,000 and -720, marked by dashed outlines; the other form returns nan at 720 and 1,000, filled red; the stable row, filled green, returns 0, 2.032 times 10 to the minus 313, 4.248 times 10 to the minus 18, 0.5, 1, 1, 1 with no warning. Braces under the grid show the stable form using e to the z over (1 + e to the z) for z below 0 and 1/(1 + e to the minus z) from 0 on.](diagrams/02-three-sigmoids.svg)

*Each one-line form overflows on one side of 0. The stable form uses each of them on its safe side.*

<details>
<summary>Show the script's output</summary>

From [`sigmoid_overflow.py`](codebox). Between $z = -700$ and $700$, the naive and the stable form agree to $5.6 \times 10^{-17}$. If NumPy is told to raise an error on overflow, the naive form stops the program at $z = -720$. For whole numbers, only $-710$ to $-744$ give 0 in the one and a positive number in the other, of at most $4.5 \times 10^{-309}$.

```text
z              -1000        -720         -40           0          40         720        1000
naive              0           0   4.248e-18         0.5           1           1           1   warnings: ['overflow encountered in exp']
other              0  2.032e-313   4.248e-18         0.5           1         nan         nan   warnings: ['invalid value encountered in divide', 'overflow encountered in exp']
stable             0  2.032e-313   4.248e-18         0.5           1           1           1   warnings: none
```

```text
float64: np.exp overflows above 709.78, so the naive form warns for z below -709.78
float32: np.exp overflows above 88.72, so the naive form warns for z below -88.72
```

</details>

So we choose the form by the sign of $z$. Then `np.exp` never receives a positive number, as in the softmax of [post 06](nn-006).

> **Find the mistake.** A colleague fits this into one line: `np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))`. "Every entry gets the form that is safe for it, so nothing can overflow." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**`np.where` chooses too late.** Python computes both forms for *all* entries first, and `np.where` then picks from two finished arrays. The picked values are right, but the overflow has already happened in the others, and the warnings stay. Each form has to receive only its own entries.

</details>

A Boolean mask does that. In the class of post 17, only `forward` changes:

```python
class Activation_Sigmoid:

    def forward(self, inputs):
        self.inputs = inputs
        # Changed in post 34: two forms, chosen by sign, so that np.exp
        # never receives a positive argument.
        out = np.empty_like(inputs, dtype=np.float64)
        pos = inputs >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-inputs[pos]))     # exp of a value <= 0
        neg = ~pos
        ex = np.exp(inputs[neg])                           # exp of a value < 0
        out[neg] = ex / (1.0 + ex)
        self.output = out

    def backward(self, dvalues):
        # f'(z) = sigma(z) * (1 - sigma(z)), read from the cached output
        self.dinputs = dvalues * self.output * (1 - self.output)
```

**Rounding is lopsided.** At $z = 37$, the denominator is $1 + 8.5 \times 10^{-17}$. Float64 stores this as 1, so $\sigma(z)$ is exactly 1 from there on. Near 0, its numbers lie far closer together, and $\sigma(-z)$ is exactly 0 only from about $z = 745$ on. That "exactly 1" will cause trouble in a moment.

> **Good to know.** With float32 logits, as after `nnfs.init()`, the two limits are 17 and 104.

## 3. Binary cross-entropy

For one sample with the label $y$ and the prediction $\hat{y}$, the loss is

$$L_i = -\bigl[\, y \log \hat{y} + (1 - y) \log(1 - \hat{y}) \,\bigr]$$

and the loss $L$ of a batch is the mean of all $L_i$.

**The label switches one term off.** For $y = 1$ the loss is $-\log \hat{y}$, and for $y = 0$ it is $-\log(1 - \hat{y})$. Either way, it is minus the logarithm of the probability on the true class. So this is the categorical cross-entropy of [post 08](nn-008) for two classes, term for term.

> **Predict first.** In a batch of 100 samples, the network gives the true class a probability of 0.99, except once. In that one sample it is just as sure of the *wrong* class, so the true one gets 0.01. How much of the total loss does this one sample cause?
>
> - **A.** About 1 percent
> - **B.** About a third
> - **C.** More than four fifths

<details>
<summary>Check your prediction</summary>

**C.** The one mistake costs $-\log 0.01 = 4.6052$. A right answer costs 0.0101, and 99 of them cost about 0.995 together. So one sample in a hundred causes 82 percent of the loss. The price depends on how sure the wrong answer was.

</details>

A prediction of exactly 0.5 costs $\log 2 = 0.6931$ for either label. Anything on the wrong side of 0.5 costs more, and anything on the right side less.

<details>
<summary>Show the worked batch of this post</summary>

Four samples, which come back in the next sections. The last one gives its true class only 0.0474, and pays the most.

```text
z              [ 2.0000 -1.0000  0.5000 -3.0000]
y              [1 0 0 1]
y_hat          [0.8808 0.2689 0.6225 0.0474]
sample losses  [0.1269 0.3133 0.9741 3.0486]
mean loss      1.1157
```

</details>

### 3.1. What the clip protects

Post 08 clipped every prediction to the range from $10^{-7}$ to $1 - 10^{-7}$. Now $1 - \hat{y}$ stands in a logarithm too, so the upper limit matters as much as the lower one.

**Without the clip, a prediction can be too right.** Take $z = 40$ and the label 1. The sigmoid is exactly 1, and the active term is a perfect 0. But the other term, which should have vanished, is 0 times $-\infty$. In floating point that is `nan`, and so is the mean of the whole batch. With the label 0, the loss is `inf`.

**The clip removes both, and caps the loss.** Once the logit exceeds 16.118 in size, a wrong prediction costs 16.118, however wrong it is.

![Two charts. Left, over z from -6 to 6, the sigmoid rising from near 0 to near 1 through 0.5 at z = 0, and its slope peaking at 0.25 at z = 0, with the printed values at z = -5, -2, 0, 2 and 5 marked. Right, the binary cross-entropy of one sample with label 1 over z from -40 to 40: the exact loss, dashed, falls along a line from 40 to near 0; the clipped loss, solid red, follows it from z = -16.118 on and stays at 16.118 below that. Points mark the printed values at z = -40, -17, -5, 0, 5, 17 and 40, and a note says that without the clip z = 40 gives nan.](diagrams/03-sigmoid-and-loss.svg)

*Left, the sigmoid and its slope. Right, the loss of one sample with label 1, exact and clipped.*

> **Watch out.** A sample loss of 16.118 means "at least 16.118".

**There is a way without a clip.** Putting $\hat{y} = \sigma(z)$ into the loss and simplifying gives $L_i = \log(1 + e^{z}) - y z$. Our class still clips, like post 19 and the [two-moons project](nn-p02), so that the numbers of the series stay comparable.

<details>
<summary>Show the loss in three forms</summary>

From [`loss_forms.py`](codebox). The clip starts at $\log\bigl((1 - 10^{-7})/10^{-7}\bigr) = 16.118$. This is the loss from the logit, written so that nothing overflows:

```python
def bce_from_logits(z, y):
    # max(z, 0) - z * y + log(1 + exp(-|z|)): no probability, no clip
    return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
```

Between $-16$ and 16, where the clip does nothing, the clipped form and the one from the logits agree to $1.4 \times 10^{-9}$.

```text
z                            -40        -17         -5          0          5         17         40
y = 0  unclipped               0   4.14e-08   0.006715     0.6931      5.007         17        inf   warnings: ['divide by zero encountered in log']
y = 0  clipped             1e-07      1e-07   0.006715     0.6931      5.007      16.12      16.12
y = 0  from logits     4.248e-18   4.14e-08   0.006715     0.6931      5.007         17         40
y = 1  unclipped              40         17      5.007     0.6931   0.006715   4.14e-08        nan   warnings: ['divide by zero encountered in log', 'invalid value encountered in multiply']
y = 1  clipped             16.12      16.12      5.007     0.6931   0.006715      1e-07      1e-07
y = 1  from logits            40         17      5.007     0.6931   0.006715   4.14e-08  4.248e-18
```

</details>

## 4. The combined gradient

We need the slope of the loss at the logit. The chain rule leads there through the prediction, in two factors.

**The loss with respect to the prediction.** We differentiate $L_i$ term by term. The derivative of $\log x$ is $1/x$, and the inner derivative of $1 - \hat{y}$ is $-1$:

$$\frac{\partial L_i}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1 - y}{1 - \hat{y}}$$

On a common denominator, the two products $y \hat{y}$ in the numerator cancel:

$$\frac{-y(1 - \hat{y}) + (1 - y)\hat{y}}{\hat{y}(1 - \hat{y})} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})}$$

**The prediction with respect to the logit.** This is the slope from [Section 2](#2-the-sigmoid), $\partial \hat{y} / \partial z = \hat{y}(1 - \hat{y})$. It is exactly the denominator above, so in the product it cancels:

$$\frac{\partial L_i}{\partial z} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})} \cdot \hat{y}(1 - \hat{y}) = \hat{y} - y$$

**The batch.** $L$ is a mean over $N$ samples, and the logit $z_i$ appears in $L_i$ alone. So we get a factor $1/N$, as in post 19:

$$\frac{\partial L}{\partial z_i} = \frac{\hat{y}_i - y_i}{N}$$

**Prediction minus label, once more.** A prediction below its label gives a negative gradient, so a descent step raises the logit. The push is proportional to the error.

**A badly wrong output keeps its gradient.** Take $z = -10$ with the label 1. The sigmoid is almost flat there, but its small slope has cancelled, and the logit receives $-0.999955$. With a squared error nothing cancels, and it would be $-0.000091$.

## 5. The combined class

The class is built like its softmax sister in post 19:

```python
class Activation_Sigmoid_Loss_BinaryCrossentropy:

    def __init__(self):
        self.activation = Activation_Sigmoid()

    def forward(self, inputs, y_true):
        self.activation.forward(inputs)
        self.output = self.activation.output               # (N, 1) probabilities

        # Labels of shape (N,) or (N, 1) become a float column.
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)
        y_pred_clipped = np.clip(self.output, 1e-7, 1 - 1e-7)
        sample_losses = -(y_true * np.log(y_pred_clipped) +
                          (1 - y_true) * np.log(1 - y_pred_clipped))
        return float(np.mean(sample_losses))

    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1, 1)

        # Two steps: subtract the label, normalise.
        self.dinputs = (dvalues - y_true) / samples
```

It is also used in the same way:

```python
    loss_activation = Activation_Sigmoid_Loss_BinaryCrossentropy()
    loss = loss_activation.forward(logits, y)
    loss_activation.backward(loss_activation.output, y)
```

On the worked batch this returns the loss 1.1157 and stores `dinputs` $(-0.0298, 0.0672, 0.1556, -0.2381)$ with shape $(4, 1)$.

**The clip is in the loss and not in the gradient.** `backward` reads the unclipped output. It neither takes a logarithm nor divides by $\hat{y}$, so there is nothing to protect.

> **Watch out.** As in post 19, `dvalues` holds the predictions. If you pass the logits instead, no error appears, but on our batch the first two signs are wrong.

**The class reshapes the labels.** Without that, a column minus a flat array would give an $(N, N)$ table without an error, as [post 05](nn-005) showed.

**The predicted class is 1 where $\hat{y} \ge 0.5$,** which is where $z \ge 0$. The threshold is not part of the model, so you can choose another one after training, on validation data ([post 29](nn-029)).

> **Watch out.** Some texts code the two classes as $-1$ and $+1$. The class accepts that without complaint, but then the loss can fall below zero, and samples of the first class push their logit down without end. Convert the labels to 0 and 1 first.

<details>
<summary>Show the output for these mistakes</summary>

From [`what_can_go_wrong.py`](codebox), on the worked batch. Its predicted classes are $(1, 0, 1, 0)$, for the labels $(1, 0, 0, 1)$. A forgotten division by `samples` makes the gradient 4 times too large. Under plain gradient descent, that acts like a learning rate multiplied by the batch size.

```text
central difference         [-0.0298  0.0672  0.1556 -0.2381]
correct                    [-0.0298  0.0672  0.1556 -0.2381]  relative error 1.1e-10
logits handed to backward  [ 0.2500 -0.2500  0.1250 -1.0000]  relative error 1.3e+00
no division by samples     [-0.1192  0.2689  0.6225 -0.9526]  relative error 7.5e-01
```

Labels $-1$ and $+1$. For the first class, the gradient is $(\hat{y} + 1)/N$, which never vanishes:

```text
worked batch: loss 0.9907 (with labels 0 and 1: 1.1157)
one sample, z = -20, y = -1, a correct prediction: loss -16.1181, dinputs +1.0000
```

Two output neurons, although the class is written for one. Flat labels pass, and both outputs are trained on the same label. One-hot labels fail after the reshape. With $J$ columns, `np.mean` divides by $N \cdot J$ but `backward` only by $N$, so the gradient is $J$ times the slope of the reported loss:

```text
logits (4, 2), labels (4,): loss 1.0532, dinputs shape (4, 2), no error
logits (4, 2), one-hot labels (4, 2): ValueError: operands could not be broadcast together with shapes (8,1) (4,2) 
```

One sigmoid output with the categorical loss ([Section 7](#7-one-sigmoid-output-or-two-softmax-outputs)):

```text
integer labels: IndexError: index 1 is out of bounds for axis 1 with size 1
one-hot labels: loss 1.2407, no error; mean of -log(y_hat) over all four samples: 1.2407
```

</details>

## 6. Checking the gradient

We compare `dinputs` with a central difference, as in posts [16](nn-016) and [21](nn-021). On the worked batch, the largest relative error is $1.1 \times 10^{-10}$, far below the pass mark of $10^{-7}$.

<details>
<summary>Show the script's output</summary>

From [`gradient_check.py`](codebox), in float64 with $h = 10^{-5}$, the step of [post 10](nn-010). One check on random logits is above the pass mark. As on seed 2 of post 16, the gradient is tiny, here because the prediction is right and sure. An absolute gap of $2.6 \times 10^{-11}$ is large beside it. The third block puts a dense layer in front of the head, and the last one shows a logit inside the range of the clip and two beyond it.

Beyond $|z| = 16.118$, the check fails although nothing is wrong. The clipped loss is flat there, so its measured slope is 0. `dinputs` still holds the slope of the unclipped loss, and training needs that one.

```text
== The worked batch: dinputs against the measured slope of the loss
dinputs            [-0.029801  0.067235  0.155615 -0.238144]
central difference [-0.029801  0.067235  0.155615 -0.238144]
largest relative error 1.1e-10, largest absolute gap 8.1e-12
two-step route, largest |two-step - combined|: 2.8e-17

== Seeds 0 to 9: 8 logits drawn as 3 * randn, labels drawn 0 or 1
dinputs: largest relative error 1.7e-07, largest absolute gap 4.8e-10
checks above the pass mark: ['seed 0: z = 6.72, y = 1, dinputs -1.5e-04, absolute gap 2.6e-11']

== Seeds 0 to 9: one Layer_Dense(2, 1) in front of the head, 8 samples
dweights  largest relative error 3.6e-09, largest absolute gap 1.3e-11
dbiases   largest relative error 2.7e-10, largest absolute gap 3.9e-11
checks above the pass mark: []
```

```text
z =    10, y = 0: loss 10.0000  dinputs +0.999955  central difference +0.999955
z =    20, y = 0: loss 16.1181  dinputs +1.000000  central difference +0.000000
z =   -20, y = 1: loss 16.1181  dinputs -1.000000  central difference +0.000000
```

</details>

Do we need the combined class at all? A `backward` of the loss alone would divide by $\hat{y}(1 - \hat{y})$, and that of the sigmoid would then multiply by it. On the worked batch, both routes agree. But at $z = 40$ the sigmoid is exactly 1, and the division by 0 ends in `nan`.

> **Predict first.** So a colleague clips $\hat{y}$ to at most $1 - 10^{-7}$ before that division. The `nan` is gone. A sample with $z = 40$ and the label 0 is badly wrong, and $\hat{y} - y$ is 1. What does its logit receive now, before the division by $N$?
>
> - **A.** About 1
> - **B.** 0
> - **C.** About $10^7$

<details>
<summary>Check your prediction</summary>

**B.** The loss does send about $10^7$. But then the sigmoid multiplies by its own slope, and with its cached output of exactly 1 that is 0. The repair has silenced the alarm, and the sample that needs a correction most gets none. The combined class gets all four samples right. That is the main reason to use it.

```text
z                        [  40.000000   40.000000  -40.000000 -800.000000]
y                        [0 1 1 1]
two-step                 [      nan       nan -0.250000       nan]
two-step, y_hat clipped  [ 0.000000 -0.000000 -0.000000 -0.000000]
combined                 [ 0.250000  0.000000 -0.250000 -0.250000]
exact (sigma(z) - y) / 4 [ 0.250000  0.000000 -0.250000 -0.250000]
```

</details>

## 7. One sigmoid output or two softmax outputs?

**They are the same function.** Let $z_1$ be the softmax logit of class 0, and $z_2$ that of class 1. We divide the numerator and the denominator by $e^{z_2}$:

$$\hat{y}_2 = \frac{e^{z_2}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_2 - z_1)}} = \sigma(z_2 - z_1)$$

Here is the rope again: only the difference counts. The losses agree as well, and so do the gradients: at $z_2$, the softmax gradient is that of the sigmoid head, and at $z_1$ its negative.

<details>
<summary>Show both heads side by side, and the comparison on six samples</summary>

| | Softmax and categorical cross-entropy, $K = 2$ | Sigmoid and binary cross-entropy |
|---|:---:|:---:|
| Output neurons | 2 | 1 |
| Logits | $(N, 2)$ | $(N, 1)$ |
| Labels | integers $(N,)$ or one-hot $(N, 2)$ | 0 or 1, $(N,)$ or $(N, 1)$ |
| Last layer after 16 hidden neurons | 34 parameters | 17 parameters |

[`softmax_equivalence.py`](codebox) gives six random pairs of logits to the class of post 19, and their differences to ours. When we add 100 to both logits, the softmax output changes by at most $8.9 \times 10^{-16}$, which is rounding.

```text
largest |softmax class 1 - sigmoid(z_2 - z_1)|: 0.0e+00
largest |softmax class 0 - sigmoid(z_1 - z_2)|: 1.1e-16
categorical cross-entropy 1.346182   binary cross-entropy 1.346182   gap 0.0e+00
```

```text
largest |column z_2 - sigmoid dinputs|: 0.0e+00
largest |column z_1 + column z_2|:      2.8e-17
```

</details>

But the two need not train alike, because Adam scales the step of each parameter separately. So we trained the network of the two-moons project with both heads on ten seeds, to separate two interleaved half-circles.

> **Predict first.** Which head gets more of 200 test points right?
>
> - **A.** Neither, on most seeds
> - **B.** The softmax head, on most seeds
> - **C.** The sigmoid head, on most seeds

<details>
<summary>Check your prediction</summary>

**A.** On this easy problem, the test counts are equal on nine seeds and the sigmoid head has one point more on seed 3. That is no evidence for either head, and the test loss is lower with the sigmoid head on five seeds and with the softmax head on five.

![One row per seed, 0 to 9. Left, test points correct of 200 on an axis from 196 to 200: the sigmoid head, blue diamonds, and the softmax head, hollow circles, sit on the same value on every seed but seed 3, where the sigmoid head has 200 and the softmax head 199; seed 6 has 197 and seed 8 199 for both. Right, the test data loss on a log axis from 10 to the minus 4 to 10 to the minus 1, the two heads joined by a line on each seed; neither head is lower on most seeds, and seed 6 has the highest loss for both, 0.0333 and 0.0433.](diagrams/04-heads-per-seed.svg)

*Both heads, seed by seed: right answers on the left, the test loss on the right.*

</details>

<details>
<summary>Show the setup and the results in numbers</summary>

For each seed $s$, [`seeds.py`](codebox) draws 1,000 points at noise 0.1 with `np.random.default_rng(s)`, and splits them 800 to 200. The weights come from `np.random.seed(s)`, in float64. The layers have 2, 16, 16 and then 1 or 2 neurons, with ReLU between them. Both heads start with the same hidden weights, from the He initialisation of [post 33](nn-033). The two hidden weight arrays pay the L2 penalty of [post 30](nn-030) at $10^{-4}$. [Adam](nn-027) makes 2,000 full-batch updates with a learning rate of 0.01.

| Head | Parameters | Training points correct, of 800 | Test points correct, of 200 | Seeds with 200 of 200 | Test data loss |
|---|:---:|:---:|:---:|:---:|:---:|
| sigmoid, 1 output | 337 | 800 on all ten seeds | 197 to 200 | 8 of 10 | 0.0004 to 0.0333 |
| softmax, 2 outputs | 354 | 800 on all ten seeds | 197 to 200 | 7 of 10 | 0.0003 to 0.0433 |

The training loss was lower with the softmax head on eight of the ten seeds. The sigmoid counts are those of the two-moons project, with 200 of 200 and a test loss of 0.0045 on seed 0.

</details>

### Which head for which task

| Task | Output | Activation and loss |
|---|---|---|
| Two classes | 1 neuron | sigmoid and binary cross-entropy |
| $K \ge 3$ classes, one per sample | $K$ neurons | softmax and categorical cross-entropy |
| $K$ labels, any number per sample | $K$ neurons | one sigmoid and one binary cross-entropy for each |
| A real number | 1 or more neurons | no activation, mean squared error ([California housing project](nn-p04)) |

For two classes, both heads are correct. In the third row, the choice matters. On a pizza order, every topping is a yes-or-no question of its own. This is **multi-label** data. Softmax would make the toppings compete for a total of 1, as if everybody ordered exactly one. Our class does not cover this case.

> **Watch out.** Do not combine the heads. With one sigmoid output, the categorical loss raises an `IndexError` at the first integer label 1. With one-hot labels it runs, but charges $-\log \hat{y}$ for every sample, whatever its label. The best network then always says "class 1".

Without hidden layers, a dense layer with a sigmoid head is known in statistics as **logistic regression**.

## 8. Make it run: the scripts

| Script | What it shows | Time |
|---|---|:---:|
| [`binary_classes.py`](codebox) | both classes, the worked batch | 1 s |
| [`sigmoid_overflow.py`](codebox), [`loss_forms.py`](codebox) | rounding | 1 s |
| [`gradient_check.py`](codebox), [`what_can_go_wrong.py`](codebox) | the check, the mistakes | 1 s |
| [`softmax_equivalence.py`](codebox) | one output against two | 1 s |
| [`network.py`](codebox), [`seeds.py`](codebox) | two moons, one seed and ten | 10 s, 40 s |

All scripts compute in float64. The times are upper limits for each.

## Case file: the bus and the twelve side roads

The bus company below is invented. The numbers come from a small training run on made-up mornings.

A school bus passes twelve side roads. At the end of each, a child may be waiting, or may be ill, or in a parent's car. All last year, the driver turned in everywhere and noted who was there. A network with one sigmoid output learned from 150 of these mornings. Class 1 means "a child is waiting". For the other 50 mornings, which are 600 rows, the technician's script ends like this:

```python
loss = loss_activation.forward(dense2.output, y)          # y has the shape (600,)
predictions = loss_activation.output >= 0.5
accuracy = np.mean(predictions == y)
```

```text
loss 0.254 | acc 0.506
```

"Right half of the time," says the technician. "For that, we can toss a coin."

> **Case question 1.** What do the two numbers tell you?
>
> - **A.** The network is guessing, and the loss is low because it is never very sure
> - **B.** They cannot both be right, because so many mistakes would cost more than 0.254
> - **C.** The network is guessing, and the loss is low because the clip caps every mistake

<details>
<summary>Check your answer</summary>

**B.** A wrong class means a prediction on the wrong side of 0.5, and that costs at least 0.693. If 49.4 percent of the rows were wrong, they alone would bring the mean to at least 0.342. A network that is never sure has a loss near 0.693, so A does not fit. And the clip only caps losses at 16.118.

The loss class reshapes its labels. The accuracy line does not. It compares a column of 600 predictions with a flat array, so every prediction meets every label, 360,000 times. With `predictions.ravel()`, the accuracy is 0.880.

The faulty line only counts ones, whatever row they are in. A child was waiting in 324 rows, so even a perfect network would get $(324^2 + 276^2)/600^2 = 0.503$.

</details>

Now for the driver's rule. Turning in costs 3 minutes, whether somebody is there or not. If the bus passes a waiting child, it has to come back, which costs 30 minutes.

> **Case question 2.** Take any network whose outputs can be trusted as probabilities. From which output on should the bus turn in?
>
> - **A.** From 0.1, because a forgotten child costs ten times as much as a side road
> - **B.** From 0.5, because from there on, a waiting child is more likely than an empty stop
> - **C.** From 0.9, because a side road only pays if somebody is almost certainly there

<details>
<summary>Check your answer</summary>

**A.** At an output of $\hat{y}$, passing costs $30 \hat{y}$ minutes on average, and turning in always 3. The two are equal at 0.1. The threshold 0.5 finds the more probable class, and here nobody asked for that.

</details>

<details>
<summary>Close the case</summary>

The company keeps the network, repairs the accuracy line, and turns in from 0.1. On the 50 test mornings, that would have cost 27.7 minutes a morning, with 2 passed children. Turning in everywhere costs 36. The threshold 0.5 would have cost 36.7, with 27 passed children: worse than no network.

The network knew the temperature, and whether the child had waited the day before. We made up ten such years. The loss contradicted the printed accuracy in all ten, and on 2,000 new mornings each, 0.1 was cheaper than 0.5 every time.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Comparing a column of predictions with flat labels, which gives a number that is not an accuracy.
2. Taking the logarithm without the clip, so that a perfect prediction returns `nan`.
3. Reading a clipped loss of 16.118 as the exact value.
4. Sending the gradient through the loss and the sigmoid separately.
5. Using softmax for labels that can be true together.
6. Coding the labels as $-1$ and $+1$.

## Further reading

- Bishop, C. M., *[Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)*, section 4.3.2 (Springer, 2006). Logistic regression.
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.2.2.2 (MIT Press, 2016). Sigmoid units for a yes-or-no output.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 16 (2020).

## What to read next

- **[Post 35 - What to read after this series](nn-035):** where the dense stack built here leads, architecture by architecture.
- **[Post 19 - Softmax derivatives and the combined backward pass](nn-019):** the $K$-class cancellation that this post repeats for one output.
