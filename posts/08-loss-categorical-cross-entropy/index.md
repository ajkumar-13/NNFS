# 08 - Loss: categorical cross-entropy

> **TL;DR.** Our classifier prints rows of probabilities, and training needs one number that says how wrong they are. Categorical cross-entropy makes that number with little more than a logarithm. In this post we find out why it is a logarithm, build the two classes that calculate it, and protect them from a zero. Then we put the loss next to the accuracy, and see that the two can disagree.

![A line chart of the loss, minus log p, against the probability p on the true class, from p = 0.01 to 1. The curve falls from 4.605 at p = 0.01 through 2.303 at 0.10 and 0.693 at 0.50 to 0 at p = 1, and a diamond marks ln 3 = 1.099 at p = 1/3, the uniform guess over three classes. Two shaded steps of equal width show the loss falling by 2.303 from 0.01 to 0.10 and by 0.095 from 0.90 to 0.99, while the dashed straight line 1 minus p falls by 0.09 on each.](diagrams/01-cross-entropy-curve.svg)

*The curve of this post. The less probability the network gave to the right class, the more it pays, and close to 0 the price rises steeply. The **clip** in the last line is a safety limit, which [Section 6](#6-clipping-never-take-log0) explains.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The loss of a sample is $-\log$ of the probability on its true class.** The loss of a batch is the mean over its samples.
- **The logarithm comes from likelihood.** Probabilities of independent samples multiply, and the logarithm turns the product into a sum.
- **One confident mistake is expensive.** A probability of 0.9 costs 0.105, one of 0.1 costs 2.303, and there is no upper limit.
- **Clip before the logarithm.** One probability of exactly 0 on a true class would make the loss of the whole batch infinite. With the clip, a sample costs at most 16.118.
- **Labels come as integers or as one-hot rows.** The class looks only at the number of dimensions, so a column of integers gives wrong losses without an error.
- **Compare every loss with $\ln K$,** the loss of a uniform guess over $K$ classes. Our untrained network scores 1.0986, which is $\ln 3$.
- **Train on the loss and report the accuracy.** Accuracy ignores confidence and gives training no slope to follow.

**Have ten minutes?** Read [Section 3](#3-the-intuition-of-the--log-curve) for the curve, and [Section 8](#8-make-it-run-the-forward-pass-with-a-loss-and-an-accuracy) for reading a loss.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 06 - Activation functions: ReLU and Softmax](nn-006), [Post 07 - Coding the complete forward pass](nn-007).
>
> **Safe to skip?** Yes, if you can compute the categorical cross-entropy of a batch from integer or one-hot labels, say why an untrained three-class network scores about 1.0986, and say what the clip before the logarithm protects against.
>
> **After reading, you will be able to:**
>
> - Compute the categorical cross-entropy of a batch of softmax outputs against integer or one-hot labels.
> - Explain in one sentence why the negative logarithm is the right function for turning a probability into a loss.
> - State why predictions are clipped to [1e-7, 1 - 1e-7] before the logarithm is taken.
> - Interpret a loss value using the uniform-guess baseline ln K and the accuracy reported beside it.

---

## 1. The question: how wrong is a batch of predictions, as one number?

It is quiz evening at the library. Each question has three possible answers, but no team has to choose one. It spreads 100 points of confidence over all three. Then the host reads out the right answer and writes down a charge: the fewer points a team had put on it, the more it pays. The lowest average charge wins. Here is the sheet of one team:

| | A | B | C | Right answer |
|---|:---:|:---:|:---:|:---:|
| Question 1 | **70** | 10 | 20 | A |
| Question 2 | 10 | **50** | 40 | B |
| Question 3 | 2 | **90** | 8 | B |

Its favourite was right three times. Should it pay nothing at all? And what about a team that had put a single point on the right answer, nearly certain of something wrong? The host needs a rule.

So do we. The forward pass of [post 07](nn-007) fills in such a sheet, with 300 rows of three probabilities. To say how good they are, we need a **loss function**, which takes the outputs and the true labels and returns one number, the **loss**. Lower is better. It has two jobs:

- **It is the scoreboard.** We can compare two versions of a network.
- **It is the target of training.** Training changes the weights so that the loss falls. The direction comes from its slope with respect to each weight ([post 09](nn-009) has the idea, and [post 10](nn-010) the calculus). So the loss must have a slope.

For a classifier with a softmax at the end, the standard choice is **categorical cross-entropy**. Our question is **how it turns a batch of probabilities and labels into one number, and why the negative logarithm is the function that does it.**

## 2. Categorical cross-entropy, formally

Take one sample $i$ of a problem with $K$ classes. Its prediction $\hat{\mathbf{y}}_i$ is one row of the softmax output, $K$ probabilities that sum to 1. We write its label as a **one-hot** vector $\mathbf{y}_i$, which has a 1 at the true class $c_i$ and a 0 everywhere else. The loss of this sample is

$$L_i = -\sum_{k} y_{i,k} \log \hat{y}_{i,k}$$

where $k$ runs over the $K$ classes. In this series $\log$ is the natural logarithm, like `np.log`: $\log x$ is the power to which $e$ must be raised to give $x$. For its values we write $\ln$, as in $-\log(1/3) = \ln 3$.

In a one-hot vector, all entries but one are 0, and so are their terms in the sum. Only the true class is left:

$$L_i = -\log \hat{y}_{i,c_i}$$

That is the host's rule: look up what was put on the right answer, and charge its negative logarithm. How the rest was spread over the wrong answers makes no difference. It still counts indirectly. The row sums to 1, so whatever goes to a wrong class is missing from the true one.

The loss of a batch of $N$ samples is the mean:

$$L = \frac{1}{N} \sum_{i} L_i = -\frac{1}{N} \sum_{i} \log \hat{y}_{i,c_i}$$

### 2.1. Where the formula comes from

Why a logarithm? Read a row of the output as a probability distribution over the classes. Then $\hat{y}_{i,c_i}$ is the probability that the model gave to the label which was really observed. This is called the **likelihood** of the sample. For independent samples, the likelihood of the whole batch is the product, and the logarithm turns a product into a sum:

$$\log \prod_{i} \hat{y}_{i,c_i} = \sum_{i} \log \hat{y}_{i,c_i} = -N L$$

The logarithm grows whenever its argument grows. So making the observed labels as likely as possible is the same as making $L$ as small as possible. The minus sign is there because an optimiser minimises. The loss is therefore also called the **negative log-likelihood**, here averaged over the batch.

The sum has a practical advantage too. For 300 samples with a probability of $1/3$ each, the product is $7.3 \times 10^{-144}$. The type `float32`, which our scripts use, stores that as 0. The sum of the logarithms is a harmless $-329.58$ ([`neg_log_curve.py`](codebox)).

> **Good to know.** The name comes from information theory. Shannon's entropy of a distribution $p$ (1948) is $-\sum_k p_k \log p_k$. The *cross*-entropy puts a second distribution $q$ inside the logarithm: $-\sum_k p_k \log q_k$. With the one-hot label as $p$ and the prediction as $q$, that is our formula. *Categorical* says that the label is one of $K$ categories.

Softmax and this loss are the default pair for classification into several classes. Bridle (1990), who named softmax, proposed it together with a probability score in place of the squared error. The pair also has a short combined derivative, which [post 19](nn-019) works out.

### 2.2. What this loss is *not*

- **It is not for regression.** It needs probabilities and class labels. For real-valued targets, the usual choice is the mean squared error, which this series trains with in its [California housing project](nn-p04). [Post 12](nn-012) uses the squared error of a single neuron as an example.
- **It is not the usual choice for two classes.** It works, with two softmax outputs. *Binary* cross-entropy ([post 34](nn-034)) needs only one output.
- **It does not compute a gradient yet.** The class of this post only measures. [Post 18](nn-018) adds the `backward` method, and the optimisers from [post 22](nn-022) on use it.

## 3. The intuition of the `-log` curve

Here are a few points of the curve at the top:

| Probability $p$ on the true class | Loss $-\log(p)$ |
|:---:|:---:|
| 1.00 | 0.000 |
| 0.90 | 0.105 |
| 0.70 | 0.357 |
| 0.50 | 0.693 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |

The loss is never negative, because the logarithm of a number between 0 and 1 is at most 0. It is zero only if the true class got a probability of exactly 1. So our quiz team does pay something, although it had every favourite right.

> **Predict first.** Two teams answer the same two questions. The first puts 50 of its 100 points on the right answer, both times. The second puts 90 on the right answer, and then 10. Who has the lower average charge?
>
> - **A.** The first team
> - **B.** The second team, because it was nearly perfect once
> - **C.** Neither, because both put 50 points on the right answer on average

<details>
<summary>Check your prediction</summary>

**A.** The first team pays 0.693 each time. The second pays 0.105 and 2.303, on average 1.204. Being nearly perfect saves little, and being nearly certain of something wrong costs a lot. The likelihood agrees: $0.5 \times 0.5 = 0.25$, and $0.9 \times 0.1 = 0.09$. Answer C would be right for a straight-line charge of $1 - p$.

</details>

The two shaded steps in the figure show it. They are equally wide, and the first is worth about 24 times as much loss as the second. The straight line $1 - p$ falls by 0.09 on either.

In training, the samples on which the network is most wrong have the largest share in the loss, and as a rule the strongest corrections come from them. [Post 19](nn-019) computes these corrections.

In one sentence: $-\log(p)$ is zero when the true class gets probability 1, grows without limit as that probability goes to 0, and adds up over samples just as their probabilities multiply.

## 4. Worked example

Back to the quiz sheet, now with probabilities and with classes 0, 1 and 2 instead of A, B and C:

| Sample | Softmax output | True class | Probability on it | Loss $-\log(p)$ |
|:---:|:---:|:---:|:---:|:---:|
| 1 | `[0.7, 0.1, 0.2]` | 0 | 0.70 | 0.357 |
| 2 | `[0.1, 0.5, 0.4]` | 1 | 0.50 | 0.693 |
| 3 | `[0.02, 0.9, 0.08]` | 1 | 0.90 | 0.105 |

The loss of the batch is the mean of the last column:

$$L = \frac{0.357 + 0.693 + 0.105}{3} = 0.385$$

Sample 2 costs the most. Its largest probability is on the right class, but it is only 0.50.

## 5. Two label formats, two ways to index

By hand, we found the right probability in each row by looking. In code, the way depends on the format of the labels:

| Format | The labels of [Section 4](#4-worked-example) | Shape | Where it comes from |
|---|---|:---:|---|
| **Integer index** | `[0, 1, 1]` | $(N,)$ | what `spiral_data` returns, one integer per sample |
| **One-hot** | `[[1,0,0], [0,1,0], [0,1,0]]` | $(N, K)$ | a conversion such as `np.eye(3)[class_targets]` |

![Two rows on the worked batch of softmax outputs. Top, integer labels: class_targets 0, 1, 1 picks row 0 column 0, row 1 column 1 and row 2 column 1, the cells 0.70, 0.50 and 0.90. Bottom, one-hot labels: the one-hot rows times the softmax outputs, element by element, keep 0.70, 0.50 and 0.90 and turn every other entry into 0.00, and the row sums recover them. Both paths end in the same correct_confidences 0.70, 0.50, 0.90, and minus log of it gives the losses 0.357, 0.693 and 0.105, with mean 0.385.](diagrams/02-indexing-methods.svg)

*Two ways to the same three probabilities. Above, the label says which cell to pick. Below, the label blanks out the other cells.*

### 5.1. Integer labels: advanced indexing

```python
import numpy as np

softmax_outputs = np.array([[0.7,  0.1, 0.2 ],
                            [0.1,  0.5, 0.4 ],
                            [0.02, 0.9, 0.08]])

class_targets = [0, 1, 1]

correct_confidences = softmax_outputs[
    range(len(softmax_outputs)),
    class_targets
]
print(correct_confidences)      # [0.7 0.5 0.9]
```

NumPy takes the two lists in pairs: row 0 with column 0, row 1 with column 1, row 2 with column 1. This is called **advanced indexing**. The result has one entry per sample, the probability on the true class. The code calls it the correct confidence.

### 5.2. One-hot labels: element-wise multiply, then sum

```python
class_targets_onehot = np.array([[1, 0, 0],
                                 [0, 1, 0],
                                 [0, 1, 0]])

correct_confidences = np.sum(
    class_targets_onehot * softmax_outputs,
    axis=1
)
print(correct_confidences)      # [0.7 0.5 0.9]
```

The product keeps the probability on the true class and turns the others into 0, so the sum of each row is that one number. We need no `keepdims`, because the result does not go back to the table ([post 05](nn-005)).

From here on, both ways are the same ([`worked_example.py`](codebox)):

```python
sample_losses = -np.log(correct_confidences)
print(sample_losses)            # [0.35667494 0.69314718 0.10536052]
print(np.mean(sample_losses))   # 0.38506088005216804
```

> **Watch out.** Each way needs its own format. On 300 samples, integers in the multiplication raise a `ValueError`, and one-hot rows in the indexing raise an `IndexError`. On our 3 samples and 3 classes, both mistakes run. The first returns `[0.3 0.9 0.98]`, and the second an array of shape $(3, 3)$. It is the square-table trap of [post 05](nn-005) again.

A row can also hold a **soft label** such as `[0.9, 0.05, 0.05]`: mostly class 0, with some room for doubt. This series does not train with them, and the code above is not made for them. It takes the logarithm of a weighted average, where cross-entropy takes the weighted average of the logarithms. With the prediction `[0.7, 0.1, 0.2]`, it returns 0.4385, and the cross-entropy is 0.5166. Soft labels need the full sum of [Section 2](#2-categorical-cross-entropy-formally).

## 6. Clipping: never take `log(0)`

What does a team pay that put nothing at all on the right answer? On paper, softmax never outputs 0. In the computer it can, as [post 06](nn-006) showed with the logits $[0, -800]$. In `float32`, a probability becomes exactly 0 once its logit lies about 104 below the largest of its row. In `float64`, it takes about 745.

If that zero sits on the true class, NumPy returns `inf` for $-\log(0)$, with a warning. The mean of a batch that contains one `inf` is `inf` as well. The usual repair is to **clip** the predictions before the logarithm, which means to push every value into a safe range:

```python
y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
```

[`clipping.py`](codebox) tries it on three predictions for true class 0, which give the true class a probability of 0, 1 and 0.7:

```text
   without: [       inf 0.         0.35667494]  mean: inf
   raised:  RuntimeWarning: divide by zero encountered in log
   with:    [1.61180957e+01 1.00000005e-07 3.56674944e-01]  mean: 5.491590231632352
```

- **The lower limit does the work.** It replaces `inf` by $-\log(10^{-7}) = 16.118$. That still marks the sample as very wrong, but it is finite.
- **The upper limit protects nothing here,** because $\log(1) = 0$ is harmless. Kinsley and Kukieła, whose code we follow, clip both sides equally so that the clip does not pull the mean to one side. In binary cross-entropy ([post 34](nn-034)) the upper limit is needed, because $\log(1 - \hat{y})$ appears there too.
- **Values in between stay as they are.** The loss of the batch in Section 4 does not change.

Why $10^{-7}$? The upper limit must stay below 1. In `float32`, $1 - 10^{-8}$ is rounded to exactly 1, and $1 - 10^{-7}$ is stored as 0.9999999. So $10^{-7}$ is the smallest power of ten that works on both sides.

> **Predict first.** A colleague leaves out the clip and codes the full sum: `-np.sum(y_true * np.log(y_pred), axis=1)`. A sample of class 0 has the label `[1, 0, 0]` and the prediction `[0.6, 0.0, 0.4]`. This time the zero is on a *wrong* class. What comes out?
>
> - **A.** 0.511, because the label multiplies the wrong classes by 0
> - **B.** `inf`, because there is a $\log(0)$ in the sum
> - **C.** `nan`

<details>
<summary>Check your prediction</summary>

**C.** NumPy takes the logarithm of all three entries first. The second becomes $-\infty$, and only then is it multiplied by 0. The product $0 \times (-\infty)$ has no value, so it is `nan`, and so is the sum. Answer A is what the formula means, and what our two ways of Section 5 return, since they pick the right entry *before* the logarithm.

</details>

> **Good to know.** Frameworks often avoid the problem in another way. PyTorch's `CrossEntropyLoss` takes the logits and computes the logarithm of the softmax in one step, so there is no stored probability that could become 0. [Post 19](nn-019) joins the same two functions for the backward pass.

## 7. The two classes: `Loss` and `Loss_CategoricalCrossentropy`

Now we put the pieces together. A base class takes the mean, and a subclass computes the loss of each sample:

```python
class Loss:
    def calculate(self, output, y):
        sample_losses = self.forward(output, y)
        data_loss     = np.mean(sample_losses)
        return data_loss


class Loss_CategoricalCrossentropy(Loss):
    def forward(self, y_pred, y_true):
        samples        = len(y_pred)
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)

        # Integer labels:
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[
                range(samples),
                y_true
            ]
        # One-hot labels:
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(
                y_pred_clipped * y_true,
                axis=1
            )

        negative_log_likelihoods = -np.log(correct_confidences)
        return negative_log_likelihoods
```

**The label format is recognised by the number of dimensions.** One dimension means integers, two mean one-hot rows. There is no other check.

> **Watch out.** Integer labels sometimes arrive as a column of shape $(N, 1)$. That has two dimensions, so the class takes them for one-hot rows, and broadcasting does the rest. For the batch of Section 4 with the labels 0, 1, 2 as a column, the class returns `inf`, 0 and $-0.693$ instead of 0.357, 0.693 and 2.526, without an error. At most, NumPy warns about a division by zero. `y.ravel()` makes the labels flat again.

**`forward` returns one loss per sample,** an array of shape $(N,)$. If the mean looks bad, look here, because it shows which samples are responsible.

**`calculate` returns the mean,** the one number that we report and that training pushes down. It sits in the base class because other losses need the same step. The name `data_loss` leaves room for a second term, the penalty of [post 30](nn-030).

> **Find the mistake.** A colleague replaces `np.mean` by `np.sum`. "The sum is just $N$ times the mean," says the colleague. "Both are smallest for the same weights, so it makes no difference which one we use." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**For one fixed batch the first half is true. The conclusion is not.** For the batch of Section 4 the sum is 1.155. Repeat the same three samples ten times, and it is 11.552, although the predictions are no worse. The mean is 0.385 both times. So sums from batches of different sizes cannot be compared. Training notices it too: the slopes grow with the batch, so the same setting would make larger steps for a larger batch ([post 18](nn-018)).

</details>

## 8. Make it run: the forward pass with a loss and an accuracy

[`forward_pass_with_loss.py`](codebox) is the script of [post 07](nn-007) with the two loss classes and a measurement at the end:

```python
loss_fn = Loss_CategoricalCrossentropy()
loss    = loss_fn.calculate(activation2.output, y)

predictions = np.argmax(activation2.output, axis=1)
accuracy    = np.mean(predictions == y)
```

It prints both numbers, and what is behind them:

```text
Loss: 1.0986
Accuracy: 0.340
per-sample losses: (300,) from 1.0984129 to 1.098722
log(3): 1.0986122886681098
loss with one-hot labels: 1.0986104
correct: 102 of 300
predictions per class: [  8   0 292]
```

> **Watch out.** Pass `activation2.output` and not `dense2.output`. The class does not check that it gets probabilities, and the clip forces any numbers into the permitted range. With the logits of this network it returns 14.3504, without an error. The same goes for the outputs of a regression.

The loss is $\ln 3$, to five decimals. The untrained network gives each class about $1/3$, and $-\log(1/3) = \ln 3$. The one-hot labels give the same loss as the integers.

> **Predict first.** Somebody has mixed up the label file, so that the 300 labels are now in random order. We run the untrained network again. What happens to its loss of 1.0986?
>
> - **A.** It stays at about 1.0986
> - **B.** It rises clearly, because most labels are now wrong
> - **C.** It becomes `inf`, because some samples now have nothing on their class

<details>
<summary>Check your prediction</summary>

**A.** In post 07, no probability in the whole output was further than 0.00007 from $1/3$. So whichever column a label points at, it finds about one third, and the loss lies between 1.0984 and 1.0988 for *any* labels. A first loss of $\ln K$ is a good sign. It does not show that the labels are right, or that the network can learn anything from them.

</details>

### 8.1. Reference numbers: the uniform-guess baseline

A uniform guess over $K$ classes puts $1/K$ on the true class, so its loss is $\ln K$:

| Number of classes $K$ | Loss of a uniform guess, $\ln K$ |
|:---:|:---:|
| 2 | 0.693 |
| 3 | 1.099 |
| 10 | 2.303 |
| 100 | 4.605 |
| 1,000 | 6.908 |

A new network with small random weights should start close to this number. If it does not, look for a mistake in the forward pass or in the loss, and check whether the inputs or the weights are much larger than you thought.

> **Predict first.** After training, network P sorts photos into 3 classes with a loss of 0.9. Network Q sorts photos into 10 classes with a loss of 1.2. Which one has got further away from a uniform guess?
>
> - **A.** P, because its loss is lower
> - **B.** Q
> - **C.** Neither, because both are about 1 and still close to a guess

<details>
<summary>Check your prediction</summary>

**B.** P is only 0.2 below its baseline of 1.099. Q is 1.1 below its baseline of 2.303. A loss means little without the number of classes: 1.5 would be worse than a guess for 3 classes, and far better than one for 100.

</details>

You can also turn a loss back into a typical probability on the true class, $e^{-L}$ (the geometric mean over the batch). For the untrained network, $e^{-1.0986} = 1/3$. For the worked batch, $e^{-0.385} = 0.680$. For Q it is about 0.30, three times a guess.

A loss *above* the baseline is harder to read. Nine predictions with 0.9 on the true class and one with $10^{-6}$ have a loss of 1.476. That is worse than a uniform guess over three classes, with nine of ten answers right. The one confident mistake costs 13.8 on its own.

### 8.2. Accuracy: the complementary metric

Accuracy is the share of samples whose largest probability is on the true class. Our untrained network scores 0.340. As [post 07](nn-007) showed, it gives nearly every point the same answer, and one fixed answer would score a third.

| Metric | What it measures | Has a slope to follow? | Used for |
|---|---|:---:|---|
| Categorical cross-entropy | how much probability went to the true class | yes | training |
| Accuracy | whether the largest probability is on the true class | no | reporting |

![Two batches of three softmax rows with true classes 0, 1 and 1, each row with a bar for its loss on one shared scale. The left batch, the worked batch of section 4, has 0.70, 0.50 and 0.90 on the true classes, per-sample losses 0.357, 0.693 and 0.105, and a mean loss of 0.385. The right batch, which is more confident, has 0.95, 0.96 and 0.97 on them, per-sample losses 0.051, 0.041 and 0.030, and a mean loss of 0.041. A solid bar under each lane shows the mean, and a row of three squares marks the three samples whose top prediction is right: both batches have an accuracy of 1.000, 3 of 3.](diagrams/03-loss-vs-accuracy.svg)

*Both batches are right on every sample, so accuracy cannot tell them apart. The loss can.*

On the left is our quiz team, and on the right a team that is surer of the same answers. Their losses differ by a factor of 9.4. [`loss_vs_accuracy.py`](codebox) has a more extreme pair.

Why not train on accuracy? Because it gives no direction. Change the weights a tiny bit, and usually no prediction changes, so the accuracy stays exactly the same. When one does change from wrong to right, the accuracy jumps by $1/N$. The loss moves a little with every small change of a probability, so training can follow it downhill.

> **Tip.** When you report a loss, put $\ln K$ and the accuracy beside it. If loss and accuracy point in different directions, look at the losses of the single samples.

<details>
<summary>All six scripts, and what they show</summary>

Each takes about a second on a CPU.

| Script | What it shows |
|---|---|
| [`neg_log_curve.py`](codebox) | the curve of Section 3, the product of Section 2.1, and the baselines |
| [`worked_example.py`](codebox) | the batch of Section 4 with both label formats |
| [`clipping.py`](codebox) | a zero with and without the clip, and why the limit is $10^{-7}$ |
| [`forward_pass_with_loss.py`](codebox) | the network of post 07 with loss and accuracy |
| [`loss_vs_accuracy.py`](codebox) | two batches with the same accuracy and different losses |
| [`pitfalls.py`](codebox) | seven mistakes and surprises, run on purpose |

</details>

## Case file: the app that got better at mushrooms

The app below is invented, and so are its numbers. The rules that you need come from this post.

A mushroom club builds an app that looks at a photo and gives a probability for each of three names: *chanterelle*, *false chanterelle* and *deadly webcap*. The members want to replace the old version by a new one. Both were tested on the same 100 photos, which neither had seen before:

| | Old version | New version |
|---|:---:|:---:|
| Right names | 80 of 100 | 90 of 100 |
| Loss | 0.61 | 0.97 |
| Probability on the right name, in the photos that it got right | 0.70 each time | 0.95 each time |

"More right names, and surer of them," says the club's chair. "The loss must be a mistake." You have been asked to look at it before the release.

> **Case question 1.** The loss is no mistake. How much probability did the new version typically put on the right name in the ten photos that it got *wrong*?
>
> - **A.** About 0.3, so it was nearly undecided
> - **B.** About 0.03
> - **C.** About 0.0001

<details>
<summary>Check your answer</summary>

**C.** A mean of 0.97 over 100 photos is a total of 97. The 90 right ones cost 0.051 each, together less than 5. So about 92 is left for ten photos, or 9.2 each, and $e^{-9.2}$ is about 0.0001. The same sum for the old version gives 1.6 for each of its 20 mistakes, a probability of about 0.2. The new app is wrong less often, and when it is, it has practically ruled out the right name.

</details>

The programmer has an idea. "Those ten photos spoil the average. I have raised the lower limit of the clip from $10^{-7}$ to 0.01. Now the loss of the new version is 0.51, and the old one still has 0.61. The new one wins on both."

> **Case question 2.** What do you say?
>
> - **A.** Good, because now loss and accuracy agree
> - **B.** The app gives the same answers as before
> - **C.** The 0.51 must be wrong, because a clip leaves ordinary predictions alone

<details>
<summary>Check your answer</summary>

**B.** The clip is part of the scoreboard, and not of the network. Each of the ten mistakes now costs $-\log(0.01) = 4.6$ instead of 9.2 on average, however sure the app was. The user still reads the same wrong name with the same certainty. C is right that the 90 good predictions did not change, but the ten bad ones are not ordinary. They lie far below the new limit.

</details>

<details>
<summary>Close the case</summary>

The new version is not released yet, and the clip goes back to $10^{-7}$. Next you take the 100 losses of the single photos, sort them, and look at the ten at the top. The averages cannot say what is on them, and it matters: a chanterelle taken for a webcap spoils a dinner, and a webcap taken for a chanterelle can kill. Whatever you find, the version that the members use today needs a clear sentence on its first page now: no name that the app gives is a reason to eat a mushroom.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Taking a logarithm without the clip, so that one zero makes the loss `inf` or `nan`.
2. Passing integer labels as a column of shape $(N, 1)$, which gives wrong losses without an error.
3. Passing logits, or anything else that is not a probability. The clip hides the mistake.
4. Adding up the losses of a batch instead of averaging them.
5. Using the one-hot path for soft labels.
6. Reading a loss without its baseline $\ln K$, or an accuracy without its loss.

## Further reading

- Bishop, C. M., *[Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)*, section 4.3.4 (Springer, 2006). Cross-entropy as the negative log-likelihood of a classifier with several classes.
- Bridle, J. S., *["Probabilistic Interpretation of Feedforward Classification Network Outputs"](https://doi.org/10.1007/978-3-642-76153-9_28)* (Neurocomputing, NATO ASI Series, 1990). Softmax, and a probability score instead of the squared error.
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/ml.html)*, section 5.5 (MIT Press, 2016). The derivation from maximum likelihood in full.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 5 (2020). The loss classes and the clip on both sides.
- PyTorch documentation, [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) (latest). The version that takes logits.
- Shannon, C. E., *["A Mathematical Theory of Communication"](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)* (Bell System Technical Journal, 1948). Entropy.

## What to read next

- **[Post 09 - Introduction to optimisation](nn-009):** the search for weights that lower this loss, starting from why random search fails.
- **[Post 18 - Backpropagation through the loss function](nn-018):** the derivative of categorical cross-entropy with respect to the predictions, where the backward pass starts.
