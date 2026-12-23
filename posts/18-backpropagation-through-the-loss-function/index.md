# 18 - Backpropagation through the loss function

> **TL;DR.** Every `backward` that we have written so far waits for a gradient from the component after it. After the loss comes nothing, so the loss has to make the first gradient itself. In this post we derive it from the definition of cross-entropy, and code it in a short method that takes both label formats. Then we meet a sample whose loss is almost perfect, and whose gradient is not even a number.

![Four 3 by 3 grids for the batch of section 3.1. The one-hot labels divided element by element by the predictions 0.7, 0.2, 0.1; 0.1, 0.6, 0.3; 0.2, 0.3, 0.5, and negated, give each sample's gradient: -1.429, -1.667 and -2.000 on the true classes and 0 elsewhere. Divided by N = 3 they give -0.476, -0.556 and -0.667. Below, the two lines of backward that do the two steps, and the third sample worked out: -1 / (3 times 0.5) = -0.667.](diagrams/01-cross-entropy-backward.svg)

*The first gradient of the backward pass, for three samples and three classes. A **one-hot** label has a 1 at the true class and a 0 everywhere else.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The backward pass starts at the loss.** Its gradient with respect to the predictions is the first one, and all others are made from it.
- **The gradient is a division,** $-\mathbf{y} / \hat{\mathbf{y}}$, because the slope of $-\log x$ is $-1/x$.
- **With one-hot labels, each row has one non-zero entry.** It sits at the true class, and grows in size as the probability there falls.
- **Divide by the batch size once, in the loss.** The reported loss is a mean, and the dense layers sum over the rows without averaging.
- **Here, `dvalues` holds the predictions,** and not a gradient.
- **The clip in `forward` does not protect `backward`.** A prediction of exactly 0 gives `nan` or `-inf`, even when the loss looks excellent.

**Have ten minutes?** Read [Section 2](#2-the-gradient-from-the-definition) for the derivation, and [Section 5](#5-the-complete-backward-method) for the method and its traps.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 08 - Loss: categorical cross-entropy](nn-008), [Post 16 - Coding backpropagation](nn-016).
>
> **Safe to skip?** Yes, if you can derive $\partial L / \partial \hat{y}_{i,k} = -y_{i,k} / (N \hat{y}_{i,k})$ from the definition of the loss, code it for both label formats, and say where the $1/N$ comes from.
>
> **After reading, you will be able to:**
>
> - Derive the cross-entropy gradient -y / y-hat from the definition of the loss.
> - Implement Loss_CategoricalCrossentropy.backward for integer and one-hot labels.
> - Explain why the gradient is divided by the batch size.

---

## 1. The question: where does the first gradient come from?

A tortoise has escaped, and the village is out looking for it. Of 100 helpers, 70 comb the meadow, 20 the wood and 10 the stream. The tortoise turns up at the stream.

In the evening, the organiser writes one line for next time: "More people at the stream." The meadow and the wood get no line. And how urgent is this one? One more helper would have raised the number at the stream by a tenth. If only one person had stood there, one more would have doubled it.

Cross-entropy writes the same kind of note. The shares of helpers are the predicted probabilities, and the place of the tortoise is the true class. The note goes to our classifier, the pipeline of [post 07](nn-007) with the loss of [post 08](nn-008) at its end:

$$\text{inputs} \to \text{Dense} \to \text{ReLU} \to \text{Dense} \to \text{Softmax} \to \hat{\mathbf{y}} \to \text{cross-entropy} \to L$$

Backpropagation walks it from right to left. In [post 16](nn-016), each `backward(dvalues)` was handed the gradient of the loss with respect to its own output. The softmax will need one too, $\partial L / \partial \hat{\mathbf{y}}$, and if it is wrong, so is every weight update. So: **what is the first gradient, and how does the loss make it?**

## 2. The gradient, from the definition

For one sample $i$ with the one-hot label row $\mathbf{y}_i$ and the predicted probabilities $\hat{\mathbf{y}}_i$ over $K$ classes, post 08 defined the loss as

$$L_i = -\sum_{k} y_{i,k} \log \hat{y}_{i,k}$$

The partial derivative with respect to $\hat{y}_{i,k}$ holds all other predictions fixed ([post 10](nn-010)). Only one term of the sum contains $\hat{y}_{i,k}$, and its label $y_{i,k}$ is a constant factor. What remains is the slope of a logarithm.

### 2.1. The derivative of the logarithm

For $f(x) = \log x$, the difference quotient of post 10 is

$$\frac{\log(x + h) - \log x}{h} = \frac{\log(1 + h/x)}{h} = \frac{1}{x} \cdot \frac{\log(1 + u)}{u}, \qquad u = \frac{h}{x}$$

The first step uses that a difference of two logarithms is the logarithm of the quotient, here $(x + h)/x = 1 + h/x$. The second writes $h$ as $u x$. As $h$ shrinks, so does $u$, and $\log(1 + u) / u$ tends to 1. This is the property that singles out the base $e$: at 1, the natural logarithm has the slope 1. So the limit is

$$\frac{d}{dx} \log x = \frac{1}{x}, \qquad \frac{d}{dx} \bigl[-\log x\bigr] = -\frac{1}{x}$$

> **Good to know.** In this series, and in `np.log`, $\log$ is always the natural logarithm. With base 10, a constant factor of about 0.434 would stand in front of every slope.

Now use the rule on two predictions.

> **Predict first.** A network gave the true class of one sample a probability of 0.5, and that of another 0.05. The second loss is about 4 times the first, 2.996 against 0.693. How do the slopes of the two losses compare?
>
> - **A.** They are equal
> - **B.** The second is about 4 times as steep
> - **C.** The second is 10 times as steep

<details>
<summary>Check your prediction</summary>

**C.** The slopes are $-1/0.5 = -2$ and $-1/0.05 = -20$. The loss is the logarithm of $1/x$, and the slope grows with $1/x$ itself. The organiser knew it: where few stood, one more would have counted for much.

</details>

### 2.2. The gradient of one sample

With this rule, the one term that is left gives

$$\frac{\partial L_i}{\partial \hat{y}_{i,k}} = -\frac{y_{i,k}}{\hat{y}_{i,k}}$$

For the whole row, this is the element-wise division $-\mathbf{y}_i / \hat{\mathbf{y}}_i$. The label $[1, 0, 0]$ and the prediction $[0.7, 0.2, 0.1]$ give $[-1.429, 0, 0]$.

Two things follow from the one-hot label:

- **Only the entry of the true class $c_i$ is non-zero.** Everywhere else the label is 0, and so is the quotient, as long as no prediction is exactly 0.
- **That entry is $-1/\hat{y}_{i,c_i}$.** It is negative, because more probability on the true class means less loss. Its size has no upper limit: it is 1.43 at a probability of 0.7, 10 at 0.1, and 100 at 0.01.

> **Find the mistake.** "The gradient is 0 for the wrong classes," says a colleague. "So training will raise the probability of the true class, and leave the others as they are." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The others cannot stay as they are.** Our derivative treated the $K$ predictions as independent, and a softmax row is not: it sums to 1. If the true class gets more, the others together get less, like the lamps in the dining room of [post 17](nn-017). The zeros say that a wrong class has no *direct* effect on the loss. The coupling enters with the softmax, in [post 19](nn-019).

</details>

> **Good to know.** The formula also holds for a **soft label**, which spreads the 1 over several classes. But the shortcut in our `forward` computes something else for such labels ([post 08](nn-008), section 5.2), so this series uses hard labels only.

## 3. Batch behaviour

The loss of a batch of $N$ samples is the mean of their losses:

$$L = \frac{1}{N} \sum_{i} L_i$$

The prediction $\hat{y}_{i,k}$ appears in $L_i$, and in the loss of no other sample. So one term of the sum is left, with its factor $1/N$:

$$\frac{\partial L}{\partial \hat{y}_{i,k}} = \frac{1}{N} \frac{\partial L_i}{\partial \hat{y}_{i,k}} = -\frac{y_{i,k}}{N \, \hat{y}_{i,k}}$$

> **Predict first.** In a batch of five samples, the prediction for sample 2 improves: its true class now gets 0.8 instead of 0.2. The other four predictions stay the same. What happens to the other four rows of the gradient?
>
> - **A.** They stay the same
> - **B.** They shrink
> - **C.** They grow

<details>
<summary>Check your prediction</summary>

**A.** The formula contains the sample's own label, its own prediction, and $N$, which is still 5. It does not contain the loss. Only row 2 changes, from $-1/(5 \times 0.2) = -1$ to $-1/(5 \times 0.8) = -0.25$ at its true class.

</details>

The gradient has the shape of $\hat{\mathbf{y}}$, which is $(N, K)$: one row per sample, and one column per class.

### 3.1. Worked batch example

```python
y_true = np.array([[1, 0, 0],
                   [0, 1, 0],
                   [0, 0, 1]])

y_pred = np.array([[0.7, 0.2, 0.1],
                   [0.1, 0.6, 0.3],
                   [0.2, 0.3, 0.5]])

N = len(y_pred)
dinputs = (-y_true / y_pred) / N
print(dinputs)
```

```text
[[-0.47619048  0.          0.        ]
 [ 0.         -0.55555556  0.        ]
 [ 0.          0.         -0.66666667]]
```

## 4. Integer labels

`spiral_data` returns integers ([post 08](nn-008), section 5). One line makes them one-hot:

```python
y_true_indices = np.array([0, 1, 2])

n_labels = y_pred.shape[1]                  # number of classes
y_true_onehot = np.eye(n_labels)[y_true_indices]
```

`np.eye(n)` is the identity matrix, and its row $c$ is the one-hot vector of class $c$. The integers pick one row per label. Here the result is the `y_true` of [Section 3.1](#31-worked-batch-example).

## 5. The complete `backward` method

The class of post 08 keeps its `forward`, and gets this method:

```python
    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        labels  = len(dvalues[0])

        # Integer labels become one-hot rows.
        if len(y_true.shape) == 1:
            y_true = np.eye(labels)[y_true]

        # The gradient of each sample's loss, then the 1/N of the batch mean.
        self.dinputs = -y_true / dvalues
        self.dinputs = self.dinputs / samples
```

As in `forward`, one dimension means integers, and two mean one-hot rows. The last two lines are Sections 2 and 3.

![Top, the classifier of section 1 as a row of cards, Dense, ReLU, Dense, Softmax and Loss, with forward arrows left to right and backward arrows right to left; the loss sends dinputs to the softmax, and to its right a dashed box holds nothing. Below, the loss class enlarged: the predictions y-hat of shape (N, K) and y_true arrive from the left at forward and at backward, where y-hat fills the dvalues slot, self.dinputs of shape (N, K) goes back to the left as the softmax's dvalues, the per-sample losses leave to the right, and where an upstream gradient would arrive there is nothing, because dL/dL = 1.](diagrams/02-where-backprop-starts.svg)

*What reaches the loss class from each side. From the right, where other classes get their gradient, nothing comes.*

> **Watch out.** Here, `dvalues` holds the predictions. Everywhere else in the series so far, it is the gradient from the next component.

The loss has no next component. Its upstream gradient is $\partial L / \partial L = 1$, and a multiplication by 1 can be left out. So the argument carries what the division needs, and only keeps the common name.

> **Predict first.** The labels of our batch, 0, 1 and 2, arrive as a column of shape `(3, 1)`. The first sample belongs to class 0. What does `backward` store in its row?
>
> - **A.** The right row
> - **B.** Three zeros
> - **C.** Nothing: an error is raised

<details>
<summary>Check your prediction</summary>

**B.** Two dimensions count as one-hot, so nothing is converted, and the column broadcasts over the classes. The first row becomes 0 divided by each prediction, and this sample teaches nothing. The label 2 of the third sample gives $-2/(3 \hat{y})$ at *every* class: $-3.333$, $-2.222$ and $-1.333$. `y.ravel()` makes the labels flat again, and the right array comes back.

</details>

### When a prediction is exactly zero

On paper, softmax never returns 0. In the computer it can ([post 08](nn-008), section 6), and `forward` therefore clips the predictions to the range from $10^{-7}$ to $1 - 10^{-7}$. But it clips a copy, and `backward` divides by the original. [`what_can_go_wrong.py`](codebox) tries three samples:

| Prediction | True class | Loss | Row of `dinputs` |
|:---:|:---:|:---:|:---:|
| $[0.7, 0.2, 0.1]$ | 0 | 0.357 | $-0.476$, 0, 0 |
| $[0, 0, 1]$ | 2 | 0.0000001 | `nan`, `nan`, $-0.333$ |
| $[0, 0.6, 0.4]$ | 0 | 16.118 | `-inf`, 0, 0 |

The second prediction is perfect. But at its wrong classes, the method computes $-0/0$, which has no value. NumPy prints a warning and goes on, and every sum that meets a `nan` becomes `nan` too. In the third sample, the zero is on the true class, and $-1/0$ gives `-inf`.

> **Good to know.** You can divide by `np.clip(dvalues, 1e-7, 1 - 1e-7)` instead. Then no entry exceeds $10^7/N$ in size. This is a guard, and not the slope of the clipped loss, which is flat below $10^{-7}$. We do not add it, because [post 19](nn-019) gets rid of the division.

<details>
<summary>Show the script's output</summary>

```text
1. exact zeros in the predictions
   forward, per sample: [3.56674944e-01 1.00000005e-07 1.61180957e+01]
   backward: [[-0.47619048 -0.         -0.        ]
   backward:  [        nan         nan -0.33333333]
   backward:  [       -inf -0.         -0.        ]]
   raised:   RuntimeWarning: divide by zero encountered in divide
   raised:   RuntimeWarning: invalid value encountered in divide
   clipped:  [[      -0.4762        0.            0.    ]
   clipped:   [       0.            0.           -0.3333]
   clipped:   [-3333333.3333        0.            0.    ]]
2. what the clip does to the gradient: one sample, true class 0
   prediction 0.3: loss 1.2040, its slope by central difference -3.33333, backward -3.33333, clipped backward -3.33333
   prediction 1e-09: loss 16.1181, its slope by central difference 0, backward -1e+09, clipped backward -1e+07
3. a soft label
   backward:                       [[-1.2857 -0.5    -0.25  ]]
   slopes of the cross-entropy:    [[-1.2857 -0.5    -0.25  ]]  value 0.5166
   slopes of what forward returns: [[-1.3953 -0.0775 -0.0775]]  value 0.4385
4. integer labels as a column of shape (N, 1)
   column: [[ 0.     0.     0.   ]
   column:  [-3.333 -0.556 -1.111]
   column:  [-3.333 -2.222 -1.333]]
   ravel:  [[-0.476  0.     0.   ]
   ravel:   [ 0.    -0.556  0.   ]
   ravel:   [ 0.     0.    -0.667]]
```

</details>

## 6. Why divide by the batch size

The division by `samples` is the derivative of the `np.mean` in `Loss.calculate`. The mean is the number that we report and minimise, so it is the one to differentiate.

It happens once. The dense layer of [post 16](nn-016) adds over the rows. A sum of $N$ rows that each carry $1/N$ is already an average. To see the effect, [`gradient_check.py`](codebox) repeats our batch ten and a hundred times, which changes $N$ and nothing else:

![A chart on log axes of the class-0 column of the gradient against the batch size N = 3, 30 and 300, sizes drawn since every value is negative. Summed over the rows with the 1/N it is 0.476 at every N, a flat line; a single entry falls as 0.476, 0.0476, 0.00476; summed without the 1/N it rises as 1.43, 14.29, 142.86.](diagrams/03-batch-size.svg)

*The dense layers work with sums over the rows. With the 1/N, that sum stays the same when the batch is repeated.*

Without the division, the gradient is $N$ times as long, and the right learning rate depends on the batch size ([post 08](nn-008)).

> **Watch out.** Do not average again in the dense layers or in the optimiser. If all of them do it, every parameter gradient is $N$ times too small. No error appears, and the direction is right. Only the learning rate seems to need a new value for each batch size.

<details>
<summary>Show the script's output for the three batch sizes</summary>

```text
N =   3  loss 0.5202  entry [0, 0]: -0.476190  summed over rows with 1/N: [-0.4762 -0.5556 -0.6667]  without: [-1.43 -1.67 -2.  ]
N =  30  loss 0.5202  entry [0, 0]: -0.047619  summed over rows with 1/N: [-0.4762 -0.5556 -0.6667]  without: [-14.29 -16.67 -20.  ]
N = 300  loss 0.5202  entry [0, 0]: -0.004762  summed over rows with 1/N: [-0.4762 -0.5556 -0.6667]  without: [-142.86 -166.67 -200.  ]
```

</details>

## 7. Make it run: the backward method against a central difference

[`loss_backward.py`](codebox) calls the class on our batch, with integer labels and then with one-hot labels. Both give the array of Section 3.1.

<details>
<summary>Show the script's output</summary>

```text
loss: 0.5202159160882228
[[-0.47619048 -0.         -0.        ]
 [-0.         -0.55555556 -0.        ]
 [-0.         -0.         -0.66666667]]
same array from one-hot labels: True
shape: (3, 3)  non-zero entries per row: [1 1 1]
```

</details>

But that array came from the same formula. For an independent test, `gradient_check.py` uses the central difference of post 10, with $h = 10^{-5}$ in float64. It draws five random rows of four probabilities, moves each of the 20 predictions up and down with the other 19 held fixed, and measures the change of `calculate`. For both label formats, the largest gap is $8 \times 10^{-10}$.

<details>
<summary>Show the script's output for the check</summary>

```text
labels: [2 0 2 2 3]  loss: 1.362287
integer labels: largest |backward - central difference| = 8.07e-10
one-hot labels: largest |backward - central difference| = 8.07e-10
sample 0, true class 2: prediction 0.202537, backward -0.987476, central difference -0.987476
1/N left out: backward / central difference = [5. 5. 5. 5. 5.]
```

</details>

> **Tip.** Measure the number that you minimise. This check moves the mean, so it tests the $1/N$ too: without it, each true-class entry is 5 times the measured slope.

## Case file: the night drop at the library

The library below is invented, and so are its numbers.

Books that come back at night fall into a box. A small network looks at size and weight, and suggests a trolley: children's books, novels or non-fiction. In the morning, a librarian notes the right one, and the books of the night form one batch for training.

Tired people note wrong trolleys. So the program prints, for each book, the one non-zero entry of its row in `dinputs`. These were the largest in size on two nights:

| Night | Books | Noted trolley | Entry |
|---|:---:|---|:---:|
| Monday | 50 | novels | $-0.4$ |
| Tuesday | 8 | children's books | $-0.5$ |

> **Case question 1.** For which of the two books had the network given the noted trolley less probability?
>
> - **A.** Tuesday's
> - **B.** That cannot be told without the predictions
> - **C.** Monday's

<details>
<summary>Check your answer</summary>

**C.** The entry is $-1/(N \hat{y})$, so $\hat{y} = 1/(N \times \text{size})$. For Monday's book, that is $1/(50 \times 0.4) = 0.05$, and for Tuesday's $1/(8 \times 0.5) = 0.25$. Answer A forgets that each entry carries the $1/N$ of its own night.

</details>

The librarians want to check by hand each book whose noted trolley got a probability below 0.1, after quiet nights and busy ones.

> **Case question 2.** Which rule do you sign?
>
> - **A.** List each book whose entry, times the number of books, is below $-10$
> - **B.** List each book whose entry is below $-0.3$
> - **C.** List the five entries of each night that are largest in size

<details>
<summary>Check your answer</summary>

**A.** The entry times $N$ is $-1/\hat{y}$, which is below $-10$ exactly when $\hat{y}$ is below 0.1. On a night of three books, B lists even one that got 0.9, because $-1/(3 \times 0.9) = -0.37$. On a night of 50, it misses those between 0.067 and 0.1. Answer C lists five on any night with at least five books, whether none or twenty need a look.

</details>

<details>
<summary>Close the case</summary>

You sign rule A. Monday's book turns out to be a thick picture book, and the network had given children's books 0.9. With the right label, its entry would have been $-1/(50 \times 0.9) = -0.022$, in another column and 18 times smaller. But a large entry does not prove a wrong label. The network may be the one that is mistaken, and so a person looks at the book.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Reading the zeros in a row as "the wrong classes stay as they are".
2. Taking `dvalues` for a gradient in the loss class.
3. Passing integer labels as a column of shape $(N, 1)$.
4. Trusting the clip in `forward` to protect `backward`.
5. Leaving out the division by $N$, or doing it twice.

## Further reading

- Bishop, C. M., *[Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)*, section 4.3.4 (Springer, 2006).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, sections 6.2.2 and 6.5 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).
- Murphy, K. P., *[Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html)*, chapter 10 (MIT Press, 2022).

## What to read next

- **[Post 19 - Softmax derivatives and the combined backward pass](nn-019):** what the softmax does with this gradient, and how the division disappears.
- **[Post 34 - Sigmoid and binary cross-entropy](nn-034):** the same derivation for the two-term loss of a yes-or-no output.
