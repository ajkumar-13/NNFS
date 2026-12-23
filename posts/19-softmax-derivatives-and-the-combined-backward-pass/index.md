# 19 - Softmax derivatives and the combined backward pass

> **TL;DR.** One `backward` method is still missing, the one of the softmax. Every output of a softmax depends on every input, so its slopes fill a whole square table. We derive that table, multiply it by the gradient of the loss, and watch nearly all of it cancel. What remains fits into three lines of code, and it also works where the long way returns `nan`.

![Two routes for one sample with softmax output 0.7, 0.2, 0.1 and true class 0. Top, the Jacobian route: the row minus y over y-hat, -1.43, 0, 0, times the 3 by 3 softmax Jacobian gives -0.30, 0.20, 0.10; the non-zero entry and the first Jacobian row are outlined, and a worked line shows that row is 0.7 times 0.3, -0.2, -0.1, so the 0.7 cancels the 1/0.7. Bottom, the combined route: y-hat minus the one-hot y, 1, 0, 0, gives the same -0.30, 0.20, 0.10.](diagrams/01-two-routes.svg)

*Two ways to the same row, for one sample. The **Jacobian** is the table of all slopes of the softmax: how much each output $\hat{y}_k$ changes with each input $z_j$.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The Jacobian of the softmax is full.** It has $\hat{y}_k(1 - \hat{y}_k)$ on the diagonal and $-\hat{y}_k \hat{y}_j$ elsewhere, because every input is part of the shared denominator.
- **With cross-entropy behind it, the table cancels.** The loss divides by $\hat{y}_k$, and every entry in row $k$ of the table contains the factor $\hat{y}_k$.
- **What remains is predicted minus true,** divided once by the batch size: $(\hat{\mathbf{y}} - \mathbf{y})/N$.
- **In code, that is three lines:** copy the softmax output, subtract 1 at the true class, divide by $N$.
- **The shortcut is exact.** It agrees with the long route up to rounding, and with a central difference to about $2 \times 10^{-11}$.
- **It is also safer.** It never divides by a probability, so a probability of exactly 0 does no harm.
- **It belongs to this pair.** With a squared error behind the softmax, the same three lines give a wrong gradient.

**Have ten minutes?** Read [Section 3](#3-the-cancellation) for the cancellation, and [Section 5](#5-the-combined-class) for the class.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 17 - Backpropagation through activation functions](nn-017), [Post 18 - Backpropagation through the loss function](nn-018).
>
> **Safe to skip?** Yes, if you can derive the softmax Jacobian, show how it turns the cross-entropy gradient into $(\hat{\mathbf{y}} - \mathbf{y})/N$, and code the result for integer and one-hot labels.
>
> **After reading, you will be able to:**
>
> - Explain why softmax's Jacobian is full rather than diagonal.
> - Apply the combined formula (y-hat - y) / N and recognise the cancellation that produces it.
> - Implement Activation_Softmax_Loss_CategoricalCrossentropy with a three-line backward method.

---

## 1. The question: does the softmax backward need a matrix?

A removal firm was to bring 50 boxes to the bakery. The driver left 35 of them there, 10 at the mill, and 5 at the school.

At the office, the case goes through two departments. The first divides by the 35 boxes that reached the bakery. The second multiplies by the same 35, in a large table for all three houses, and hands on one line: 15 too few at the bakery, 10 too many at the mill, 5 too many at the school. The driver knew that on the pavement. It is what was delivered, minus what should have been.

Our network still works like the office. The loss of [post 18](nn-018) divides by the prediction and hands on $\partial L / \partial \hat{\mathbf{y}} = -\mathbf{y} / (N \hat{\mathbf{y}})$. The softmax has to turn that into $\partial L / \partial \mathbf{Z}$, the gradient for its inputs, the **logits**. The last dense layer needs it as its `dvalues`.

For one sample with $K$ classes, the softmax is

$$\hat{y}_k = \frac{e^{z_k}}{\sum_{j} e^{z_j}}$$

The denominator contains every logit, so a change in one logit moves every output. [Post 17](nn-017) gave the table of slopes without a proof (there with $a_k$ for $\hat{y}_k$). We now derive it, and then ask: **does the softmax need that table, or can we do it like the driver?**

## 2. The softmax Jacobian

### 2.1. One new derivative: the exponential

[Post 10](nn-010), Section 2.4, mentioned that $e^x$ has its own value as its slope. Here is the reason. Its difference quotient is

$$\frac{e^{x + h} - e^{x}}{h} = e^{x} \cdot \frac{e^{h} - 1}{h}$$

As $h$ shrinks, $(e^h - 1)/h$ tends to 1. This property singles out the base $e$, as its mirror image did for the logarithm in post 18. So

$$\frac{d}{dx} e^{x} = e^{x}$$

### 2.2. The entries

The logarithm turns the quotient of the softmax into a difference:

$$\log \hat{y}_k = z_k - \log \sum_{m} e^{z_m}$$

We differentiate both sides with respect to one logit $z_j$, and hold the others fixed.

- **The left side** gives $\dfrac{1}{\hat{y}_k} \dfrac{\partial \hat{y}_k}{\partial z_j}$, by the chain rule and the slope of the logarithm.
- **The first term on the right,** $z_k$, gives 1 when $k = j$, and 0 otherwise.
- **The second term** needs the chain rule again. The logarithm gives one over the sum. Inside the sum, only $e^{z_j}$ depends on $z_j$, and its slope is $e^{z_j}$. The product is $e^{z_j} / \sum_{m} e^{z_m}$, and that is $\hat{y}_j$.

Now we multiply by $\hat{y}_k$:

$$\frac{\partial \hat{y}_k}{\partial z_j} = \begin{cases} \hat{y}_k (1 - \hat{y}_k) & k = j \\ -\hat{y}_k \hat{y}_j & k \ne j \end{cases}$$

Row $k$ stands for an output, and column $j$ for a logit. On paper, every probability lies strictly between 0 and 1, so no entry is zero. That is what a **full** Jacobian means. For ReLU or the sigmoid, everything with $k \ne j$ is 0.

### 2.3. The Jacobian of one sample

In code, the table is `np.diagflat(y_hat) - np.outer(y_hat, y_hat)`. For the output $[0.7, 0.2, 0.1]$, [`softmax_jacobian.py`](codebox) prints:

```text
[[ 0.210000 -0.140000 -0.070000]
 [-0.140000  0.160000 -0.020000]
 [-0.070000 -0.020000  0.090000]]
largest gap to a central difference: 7.6e-12
column sums: [0.000000 0.000000 0.000000]  symmetric: True
```

The first entry is $0.7 \times 0.3$, and its neighbour is $-0.7 \times 0.2$. Each column sums to zero, because the three outputs always sum to 1: what one gains, the others lose. The table is symmetric, so its rows sum to zero as well.

> **Predict first.** A network is badly wrong: it gives the true class a probability of 0.001. The gradient of post 18 at this output is $-1/0.001 = -1000$. For one sample, how large is the gradient that reaches the *logit* of the true class?
>
> - **A.** About $-1000$
> - **B.** About $-0.001$
> - **C.** About $-1$

<details>
<summary>Check your prediction</summary>

**C.** All other entries of the incoming gradient are 0, so one product is left: $-1000$ times the diagonal entry $0.001 \times 0.999$, which is $-0.999$. The softmax is almost flat here, but the loss is steep to the same degree, and the two make up for each other.

</details>

## 3. The cancellation

Now we put the two halves together. As in post 17, the softmax multiplies the incoming gradient by its Jacobian. For one sample, that gradient is $\partial L_i / \partial \hat{y}_k = -y_k / \hat{y}_k$, so

$$\frac{\partial L_i}{\partial z_j} = \sum_{k} \left(-\frac{y_k}{\hat{y}_k}\right) \frac{\partial \hat{y}_k}{\partial z_j}$$

Every entry in row $k$ of the Jacobian contains the factor $\hat{y}_k$, and it cancels the division by $\hat{y}_k$. The term with $k = j$ becomes $-y_j (1 - \hat{y}_j)$, and each other term becomes $+y_k \hat{y}_j$. We collect everything that contains $\hat{y}_j$:

$$\frac{\partial L_i}{\partial z_j} = -y_j + \hat{y}_j \sum_{k} y_k = \hat{y}_j - y_j$$

The last step uses that the entries of a label row sum to 1. **Predicted minus true:** the exponentials, the logarithm, the division and the sum are gone.

In a batch, $L$ is the mean of the $L_i$, and each logit belongs to one sample. So the $1/N$ of post 18 comes along unchanged:

$$\frac{\partial L}{\partial \mathbf{Z}} = \frac{\hat{\mathbf{y}} - \mathbf{y}}{N}$$

> **Watch out.** The $1/N$ used to live in the `backward` of the loss. The shortcut skips that method, so it has to divide for itself, once. In a batch of five, a forgotten division makes every entry 5 times too large, and a second one makes it 5 times too small. Neither raises an error.

### 3.1. Why this is not magic

There is a second way to the same result, without a Jacobian. Let $c$ be the true class. The loss of the sample is $-\log \hat{y}_c$, and the first formula of [Section 2.2](#22-the-entries) writes it in the logits:

$$L_i = -z_c + \log \sum_{j} e^{z_j}$$

Now differentiate with respect to $z_k$. The term $-z_c$ gives $-1$ when $k = c$, and 0 otherwise, which is $-y_k$. The second term gives $\hat{y}_k$, as in Section 2.2. Together: $\hat{y}_k - y_k$.

So the logarithm in the loss undoes the exponential in the softmax. An arbitrary activation and loss do not fit together like that.

> **Predict first.** Two samples both belong to class 0. The network gives the first $[0.4, 0.6, 0]$, rounded, and the second $[0.4, 0.3, 0.3]$. Both have the same loss, $-\log 0.4$. What about their gradients at the logits?
>
> - **A.** They agree at class 0 and differ at the other two
> - **B.** They are the same
> - **C.** They differ in all three entries

<details>
<summary>Check your prediction</summary>

**A.** Predicted minus true gives $[-0.6, 0.6, 0]$ and $[-0.6, 0.3, 0.3]$. The *loss* reads only the probability of the true class. But through the shared denominator, every logit has a part in that probability. In the first sample, class 1 took nearly all of the missing 0.6, so it gets nearly all of the blame.

</details>

The entry of the true class is negative, and all others are positive. Gradient descent subtracts the gradient, so it pushes the logit of the true class up and the others down, each in proportion to its own error.

> **Find the mistake.** A colleague trains a softmax network with the squared error $\sum_k (\hat{y}_k - y_k)^2$ instead of cross-entropy. "The softmax and the labels are the same as before, so $(\hat{\mathbf{y}} - \mathbf{y})/N$ is still the gradient at the logits." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The other half of the cancellation is missing.** A squared error has no logarithm, so nothing divides by $\hat{y}_k$, and the factors of the Jacobian stay. For one sample of a batch of five, the measured slopes are $-0.0069$, $-0.0489$, $0.0666$ and $-0.0108$. The formula gives $0.0122$, $-0.1804$, $0.1232$ and $0.0451$. The sizes are wrong, and so are two signs.

</details>

### 3.2. Why frameworks ship a combined version

![Two panels. Left, a table of the numbers each route computes for one sample: 9 against 3 at 3 classes, 1,000,000 against 1,000 at 1,000 classes, and 2,500,000,000 against 50,000 at 50,000 classes. Right, the logits 0, -800, 0 with true class 1: the softmax output 0.5, 0, 0.5, the Jacobian route's minus y over y-hat with minus infinity in the middle and the nan row it ends in, and the combined route's finite 0.5, -1, 0.5.](diagrams/02-why-combined.svg)

*Left, the work, counted and not timed. Right, one extreme sample, sent through both routes.*

**Less work.** The Jacobian route fills a table of $K^2$ numbers for each sample, and the combined route needs $K$. With 50,000 classes, the size of a language model's vocabulary, that is 2.5 billion against 50,000.

**No division.** On paper, dividing by $\hat{y}$ and multiplying by it cancel. In the computer they do not, if any $\hat{y}$ was rounded to exactly 0. At a wrong class, $0/0$ has no value ([post 18](nn-018)). At the true class, $-1/0$ gives $-\infty$, and infinity times 0 has no value either. Both turn the whole row into `nan`. The combined route stays finite. So the sample that needs a correction most gets one, and no entry of $\hat{\mathbf{y}} - \mathbf{y}$ is ever larger than 1 in size.

> **Good to know.** Even without the loss, the softmax can do without the table, and use rows of $K$ numbers only. But the division by $\hat{y}$ has already happened in the loss, so this version returns `nan` as well.

PyTorch's `CrossEntropyLoss` goes further. It starts from the logits, which [Section 3.1](#31-why-this-is-not-magic) makes possible, and never stores a probability. Our class joins the two for the backward pass only.

## 4. Worked example

Here are the three samples of post 08 ([`worked_example.py`](codebox)):

```python
import numpy as np

softmax_output = np.array([[0.7,  0.1, 0.2 ],
                           [0.1,  0.5, 0.4 ],
                           [0.02, 0.9, 0.08]])

y_true = np.array([0, 1, 1])   # integer class indices

# Combined backward.
dinputs = softmax_output.copy()
dinputs[range(len(y_true)), y_true] -= 1      # subtract 1 at the true class
dinputs /= len(y_true)                         # divide by batch size

print(dinputs)
```

The second of the three lines is the advanced indexing of post 08: row $i$, column `y_true[i]`. A one-hot row is 0 everywhere else, so subtracting $\mathbf{y}$ changes one entry per row, and we never build the one-hot matrix.

![The three lines of the combined backward, as in the snippet and as in the class of section 5, above the batch they act on: the labels 0, 1, 1; the copy of the softmax output; the copy with 1 subtracted at each true class, the three changed cells outlined; and dinputs after the division by 3, rows -0.100, 0.033, 0.067; 0.033, -0.167, 0.133; 0.007, -0.033, 0.027.](diagrams/03-three-lines.svg)

*The batch after each of the three lines.*

The gradient of post 18 had one non-zero entry per row. Here, the softmax has spread it over all three logits. Sample 3, the most confident and correct one, gets the smallest correction, and sample 2, with 0.5 on its true class, the largest.

> **Tip.** Each row of this gradient sums to zero, because its predictions sum to 1, and so does its label. `dinputs.sum(axis=1)` is a quick first look. It does not replace a gradient check.

## 5. The combined class

First, the long route in code, as a method of the softmax class of [post 06](nn-006). We need it for the comparison in [Section 7](#7-make-it-run-both-routes-against-a-central-difference), and not for training:

```python
    def backward(self, dvalues):
        self.dinputs = np.empty_like(dvalues)

        # One Jacobian and one product for every sample of the batch.
        for index, (single_output, single_dvalues) in enumerate(zip(self.output, dvalues)):
            jacobian = np.diagflat(single_output) - np.outer(single_output, single_output)
            self.dinputs[index] = single_dvalues @ jacobian
```

Each sample has a table of its own, so there is a loop. And this is the class that the series uses from now on:

```python
class Activation_Softmax_Loss_CategoricalCrossentropy:

    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss       = Loss_CategoricalCrossentropy()

    def forward(self, inputs, y_true):
        self.activation.forward(inputs)
        self.output = self.activation.output
        return self.loss.calculate(self.output, y_true)

    def backward(self, dvalues, y_true):
        samples = len(dvalues)

        # If labels are one-hot, convert to indices.
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)

        # Three lines: copy, subtract 1 at the true class, normalise.
        self.dinputs = dvalues.copy()
        self.dinputs[range(samples), y_true] -= 1
        self.dinputs /= samples
```

![The combined class between the last dense layer and the loss. Its forward card takes the logits, shape N by K, stores self.output, tagged cached, and returns the loss, one number. A purple arrow carries softmax_loss.output, N by K, down into the backward card as dvalues, and a purple arrow carries dinputs, N by K, left to the dense layer, which reads it as its dvalues. The dense layer appears twice, a forward card and a backward card joined by a dashed edge labelled the same object. A note says neither standalone backward method is called, and a key gives grey for forward, purple for backward and the cached tag.](diagrams/04-combined-class.svg)

*Follow the purple arrows: the predictions go in, and the gradient for the dense layer comes out.*

**`dvalues` holds the predictions,** as in post 18. You pass `softmax_loss.output`.

**`dinputs` has the shape of the logits,** $(N, K)$. Neither of the two separate `backward` methods is called.

> **Predict first.** We forget `.copy()` and write `self.dinputs = dvalues`. After each backward pass, the training loop computes the accuracy from `softmax_loss.output`. No prediction is exactly 0 or 1. What does it report?
>
> - **A.** The right accuracy
> - **B.** 0 percent
> - **C.** 100 percent

<details>
<summary>Check your prediction</summary>

**B.** Without the copy, `dinputs` and `output` are two names for one array. After the subtraction, the entry of the true class is negative, and all others are still positive. So `argmax` never picks the true class. The gradient itself is right, and the network learns while its log says that it knows nothing.

</details>

> **Watch out.** The combined `dinputs` is finished. If you also send it through `Activation_Softmax.backward`, it meets the Jacobian a second time. On the batch of Section 7, two of the four signs in the first row are then wrong. The shape is right, and no error appears.

## 6. Label formats

The three lines need integers, so one-hot labels are converted first. `np.argmax(y_true, axis=1)` finds the column of the 1 in each row.

> **Watch out.** Any array with two dimensions counts as one-hot here, and two kinds are not. A column of integers, of shape $(N, 1)$, becomes class 0 everywhere. A **soft label** such as $[0.9, 0.05, 0.05]$ is rounded to $[1, 0, 0]$. For the prediction $[0.7, 0.1, 0.2]$, the class then returns $[-0.3, 0.1, 0.2]$, where $[-0.2, 0.05, 0.15]$ would be right.

The *formula* is fine with soft labels, because the derivation only needed a row that sums to 1. The code for them would be `(dvalues - y_true) / samples`. The loss in `forward` would have to change as well ([post 08](nn-008), section 5.2), so this series keeps to hard labels.

## 7. Make it run: both routes against a central difference

Is the shortcut exact, or only close? [`combined_class.py`](codebox) draws five random samples with four classes, in float64, and computes $\partial L / \partial \mathbf{Z}$ in three ways: with the combined class, with the two separate `backward` methods, and with the central difference of post 10, which moves each of the 20 logits by $h = 10^{-5}$.

| Compared with the combined class | Largest gap |
|---|:---:|
| the Jacobian route | $2.8 \times 10^{-17}$ |
| the central difference | $2.3 \times 10^{-11}$ |

So this is the same derivative, and not an approximation: the first gap is rounding. The central difference measures the *mean* loss, so it confirms the single division by $N$ as well. One-hot labels give the same result.

<details>
<summary>Show the script's output</summary>

```text
labels: [1 2 1 3 0]  loss: 1.891199
combined dinputs, shape (5, 4)
[[ 0.012157 -0.180410  0.123154  0.045099]
 [ 0.013429  0.068968 -0.162834  0.080437]
 [ 0.005289 -0.166367  0.033419  0.127659]
 [ 0.021484  0.026081  0.003517 -0.051082]
 [-0.193136  0.140296  0.033517  0.019323]]
row sums: [0.000000 0.000000 0.000000 0.000000 0.000000]
largest |combined - Jacobian route|     = 2.78e-17
largest |combined - central difference| = 2.27e-11
largest |one-hot labels - central difference| = 2.27e-11
section 4 batch, largest |combined - Jacobian route| = 5.55e-17
numbers built: Jacobian route 80  combined 20
```

</details>

> **Tip.** If such a check fails on a single sample, look at its true class. Below the clip of post 08, the reported loss is flat, and the measured slopes are 0. `backward` still returns the slope of the loss without the clip, and that is the one you want ([`what_can_go_wrong.py`](codebox)).

## Case file: twelve thousand keys

The key shop below is invented, and so is its story. The rules that you need come from this post.

A customer puts a key under the camera, and a small network names the blank, the uncut key from which the copy will be made. For years, it knew 40 blanks. Now the shop has a catalogue with 12,000, and trains the network again, on an old computer with 2 GB of memory. A batch has 64 photos with one-hot labels, and softmax and loss each run their own `backward`. In the very first step, `Activation_Softmax.backward` stops with an error: NumPy cannot get 1.07 GiB for an array of shape (12000, 12000).

"Too many photos at once," says the apprentice. "I will take 4 instead of 64."

> **Case question 1.** What does the smaller batch do for the memory that the Jacobians need?
>
> - **A.** A sixteenth is enough, because every photo has a table of its own
> - **B.** Nothing, because the tables are built one after the other
> - **C.** Each table shrinks, because fewer photos share it

<details>
<summary>Check your answer</summary>

**B.** The loop works on one photo at a time, so a smaller batch means fewer rounds, and not smaller ones. The size of a table comes from the number of classes: $12{,}000^2$ is 144 million numbers of 8 bytes each. With 40 blanks, a table had 1,600 numbers, and nobody noticed it.

</details>

You put the combined class in. It needs 12,000 numbers per photo, and the training runs. The apprentice has tested it: "Every row of `dinputs` sums to zero, as it should. So the gradient is right."

> **Case question 2.** Which of these mistakes would that test have noticed?
>
> - **A.** The division by the batch size is missing
> - **B.** The old softmax `backward` still runs, on the finished `dinputs`
> - **C.** `backward` was given the logits instead of the predictions

<details>
<summary>Check your answer</summary>

**C.** Predictions sum to 1, and logits in general do not, so the rows would no longer sum to zero. With A, every entry is 64 times too large, and 64 times zero is still zero. With B, the result is a mixture of rows of the Jacobian, and each of those sums to zero as well.

</details>

<details>
<summary>Close the case</summary>

You sign the combined class, and add a better test. On a small copy of the network with five blanks and a batch of several photos, `dinputs` is compared with a central difference, which would show all three mistakes. The batch stays at 64. Until photos of known keys show that the network can tell 12,000 blanks apart, the locksmith holds every blank against the original before cutting.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Using $\hat{\mathbf{y}} - \mathbf{y}$ behind a softmax when the loss is not cross-entropy.
2. Leaving out `.copy()`, so that the predictions are overwritten.
3. Sending the finished `dinputs` through the softmax `backward` as well.
4. Leaving out the division by $N$, which the loss `backward` no longer does for you.
5. Passing soft labels, or integers in a column.
6. Trusting row sums of zero as proof of a right gradient.

## Further reading

- Bishop, C. M., *[Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)*, section 4.3.4 (Springer, 2006).
- Bridle, J. S., *["Probabilistic Interpretation of Feedforward Classification Network Outputs"](https://doi.org/10.1007/978-3-642-76153-9_28)* (Neurocomputing, NATO ASI Series, 1990).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.2.2.3 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).
- PyTorch documentation, [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) (latest).

## What to read next

- **[Post 20 - Assembling full backpropagation](nn-020):** every `backward` method of posts 16 to 19 chained into one pass, with this class at its start.
- **[Post 34 - Sigmoid and binary cross-entropy](nn-034):** the same cancellation for a single yes-or-no output.
