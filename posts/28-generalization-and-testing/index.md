# 28 - Generalisation and testing

> **TL;DR.** Every accuracy of Part VI was measured on the points that the network had trained on. In this post we take the network of [post 27](nn-027) and show it 300 new points from the same spiral. We measure how much worse it does, and follow the difference through the training. Four levers are said to reduce it, and we try two of them.

![A dot plot with one row per seed, 0 to 4, for the network of post 27: a green circle marks its accuracy on its 300 training points and a hollow blue diamond its accuracy on 300 new points, with the same weights. Training and test are 96.33 and 82.33 percent on seed 0, 83.33 and 72.00 on seed 1, 78.00 and 67.33 on seed 2, 88.00 and 77.00 on seed 3, and 96.33 and 82.67 on seed 4, gaps of 14.00, 11.33, 10.67, 11.00 and 13.67 points.](diagrams/01-gap-over-seeds.svg)

*Five trained networks, each scored on the points that it has trained on (green), and on new ones (blue).*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **A test pass is four `forward` calls on data that played no part in training.** There is no `backward` and no optimiser.
- **New points are harder on every seed.** The accuracy is 10.67 to 14.00 points lower than on the training points. This difference is the generalisation gap.
- **One test set is a noisy reading.** With 300 points, an accuracy scatters by about 2.2 points.
- **Loss and accuracy can disagree.** The test loss turns upward after 400 to 2,800 epochs. Yet on all five seeds, the test accuracy is higher at the end than at that turning point.
- **A small gap is not the goal.** With 8 neurons in place of 64, the gap shrinks, and 28 to 42 points of test accuracy are lost.
- **More neurons helped here.** With 128, the test accuracy is higher on all five seeds.

**Have ten minutes?** Read [Section 3](#3-running-the-test-pass) for the test pass, and [Section 4](#4-reading-the-gap) for what the gap says.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 27 - Adam](nn-027).
>
> **Safe to skip?** Yes, if you can score a trained network on new data without touching its parameters, and can say what a training accuracy, a test accuracy and their difference each measure.
>
> **After reading, you will be able to:**
>
> - Run a forward-only test pass on held-out data and read its loss and accuracy against the training figures.
> - Distinguish good generalisation from overfitting by the shape of the loss curves and the geometry of the decision boundary.
> - Map an overfitting symptom to one of four levers: capacity, epoch budget, weight penalties and dropout.

---

## 1. The question: what does a training accuracy leave out?

Two waiters work in the same café, and both bring the regulars the right thing before anyone has ordered. The first has noticed that people in wet coats want soup. The second remembers faces. From behind the counter you cannot tell them apart. Then a coach breaks down outside, and forty strangers come in. Now you can.

There is a catch, though. As soon as the waiters are told what a stranger really wanted, that face is known too, and tests nothing any more.

Every loss and every accuracy of posts 22 to 27 comes from the regulars, the 300 points that the network was trained on. So we ask: **how well does the network do on points that it has never seen, and what does the difference tell us?**

How well a trained model does on such data is its **generalisation**. We measure it on data kept aside, the **test set**. The training accuracy minus the test accuracy is the **generalisation gap**. A model that fits its training data much better than new data is **overfitting**. One that does poorly even on its training data is **underfitting**: that waiter brings everybody tea.

## 2. Where the framing comes from

We borrow three ideas from statistics, and derive none of them.

**Two kinds of risk.** In the vocabulary of Vapnik (1998), the average loss over the training set is the **empirical risk**. The expected loss over everything that the source of the data could produce is the **risk**. Training lowers the first, and we care about the second. A test set can estimate it, as long as its points played no part in training.

**Bias and variance.** For a squared-error loss, the expected test error splits into three parts. One is noise that no model can remove. The **bias** says how wrong the model is on average over many training sets (this is not the bias of a neuron). The **variance** says how much its predictions change when the training set is drawn again. In overfitting, variance dominates. Geman, Bienenstock and Doursat (1992) brought this split to neural networks.

**Three sets.** Hastie, Tibshirani and Friedman (2009, chapter 7) fit on a training set, choose between models on a validation set, and take the final number from a test set. We use the first and the last, and [post 29](nn-029) adds the one in the middle.

## 3. Running the test pass

The network is that of post 27, trained on seed 0. The test pass repeats the forward half of the training loop, with new points:

```python
# Fresh test data: the same generator, new points. Drawn after training and without a new
# seed, so these are the next 300 normal draws of the stream that np.random.seed(0) started.
X_test, y_test = spiral_data(samples=100, classes=3)

# Forward pass only. No backward call, no optimiser call.
dense1.forward(X_test)
activation1.forward(dense1.output)
dense2.forward(activation1.output)
loss = loss_activation.forward(dense2.output, y_test)

predictions = np.argmax(loss_activation.output, axis=1)
accuracy = np.mean(predictions == y_test)
```

It gets 247 of the 300 new points right. On its training points, it gets 289. That is **82.33 against 96.33 percent, a gap of 14.00 points.**

<details>
<summary>The exact setup</summary>

`nnfs.init()` sets seed 0 and float32, and replaces `np.dot` with a float32 version. Then come `spiral_data(samples=100, classes=3)`, `Layer_Dense(2, 64)`, ReLU, `Layer_Dense(64, 3)`, and softmax with cross-entropy. The weights are `0.01 * randn`, and the optimiser is `Optimizer_Adam(learning_rate=0.02, decay=1e-5)`. All 300 points go into each of the 10,001 updates.

</details>

**Are the new points really new?** `spiral_data` draws from NumPy's global stream of random numbers, one normal draw for each point, which shifts its angle. The radii are the same in every set. The training data takes draws 1 to 300, and the two weight arrays take the next $128 + 192 = 320$. The training loop draws nothing. So the test data takes draws 621 to 920. The only point that both sets share is the centre, where all three arms start.

![Three rows of blocks, each block as wide as the normal draws it takes after the seed is set. The documented order: training data draws 1 to 300, the weights of the two layers 301 to 620, the training loop none, the test data 621 to 920, a gap of 14.00 points. The seed set again before the test draw: the test data takes draws 1 to 300 again and is the training set, a gap of 0.00 points. The test data drawn before the layers: test data 301 to 600, weights 601 to 920, a gap of 18.67 points.](diagrams/02-draw-order.svg)

*Three orders of the same calls. Only the first one gives new points and the network of post 27.*

> **Watch out.** "To make the test repeatable", somebody writes `np.random.seed(0)` before the second `spiral_data` call. The stream starts again, and the call returns the training set. No error appears. The sign is a gap of exactly 0.00 points.

The third row is no mistake, but another experiment. The weights come from later draws, so another network is trained. A result is repeatable only together with the order of all calls that draw.

> **Find the mistake.** On seed 2, a colleague reads the training accuracy off the last line that the training loop printed: 81.33 percent. The test pass that follows gives 67.33. "So the gap on seed 2 is 14.00 points." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The two numbers belong to different weights.** The loop measures its accuracy *before* the update of each epoch, so its last line describes the network one update earlier. After that update, the training accuracy of seed 2 is 78.00 percent, and the gap is 10.67 points. For a fair gap, score the training points again after the last update, as we do in this post.

</details>

One seed is one draw of data and weights, so the figure at the top repeats everything on seeds 0 to 4. Both accuracies differ by more than 15 points between seeds. The gap moves least, from 10.67 to 14.00 points. Of these five, seed 0 is at the upper end, not typical.

### 3.1. Why the test pass is forward-only

> **Predict first.** A colleague copies the whole training loop for the test pass and forgets to delete the last eight lines, the four `backward` calls and the four optimiser calls. The pass runs once on `X_test`. What is wrong afterwards?
>
> - **A.** The network, but not the accuracy that was reported
> - **B.** The network, and the accuracy that was reported
> - **C.** Nothing worth mentioning

<details>
<summary>Check your prediction</summary>

**A.** The pass reports the honest 82.33 percent, because it counts before it updates. But that one update takes the training accuracy from 96.33 down to 81.00 percent. The hundredth pass of this kind reports a "test" accuracy of 92.00 percent. It means nothing, because the strangers have become regulars.

</details>

Loss and accuracy are complete after the forward pass, so nothing in a test needs a gradient.

[`test_pass.py`](codebox) compares the network before and after a correct pass. All 387 parameters and the four gradient arrays are unchanged, and the optimiser still counts 10,001 steps.

> **Good to know.** One thing does change. Each `forward` stores its input ([post 16](nn-016)), so `dense1` now holds the test points. That does no harm as long as every `backward` follows a `forward` on training data.

<details>
<summary>Show the output for the correct pass and for the wrong ones</summary>

```text
parameters changed: 0 of 387
gradient arrays changed: 0 of 4
optimizer.iterations: 10001 before, 10001 after
dense1.inputs is X_test: True
```

The seed set again, and the test data drawn before the layers:

```text
identical to the training data: True
'test' loss 0.0806  acc 0.9633  gap 0.00 points
```

```text
same training data: True; same test data: False
training loss 0.0951  acc 0.9733;  test loss 0.9650  acc 0.7867;  gap 18.67 points
```

The test pass with an update in it:

```text
test pass   1 reports loss 1.1168  acc 0.8233; training acc after its update 0.8100
test pass   2 reports loss 1.3355  acc 0.7733; training acc after its update 0.7400
test pass 100 reports loss 0.2096  acc 0.9200; training acc after its update 0.8700
optimizer.iterations: 10101
```

</details>

## 4. Reading the gap

So far we have compared accuracies. What about the loss?

> **Predict first.** On seed 0, the training loss is 0.0806. A network that gives each of the three classes a probability of one third has a loss of $\ln 3 = 1.0986$ ([post 08](nn-008)), and is right on about a third of the points. Ours is right on 82 percent of the test points. What is its test loss?
>
> - **A.** About 0.2
> - **B.** About 0.5
> - **C.** Above 1.0986

<details>
<summary>Check your prediction</summary>

**C.** It is 1.1168, worse than that of a network that knows nothing. The 247 points it gets right have a mean loss of only 0.05. But the 53 others have one of 6.09, and carry 96 percent of the total. A loss of 6.09 belongs to a probability of $e^{-6.09} \approx 0.002$ for the true class. The accuracy counts mistakes, and the loss also weighs how sure the network was.

The mean hides a spread. On 30 of the 53 points, the network gives a wrong class more than 90 percent, and on nine, its favourite gets less than 60. The 11 misses on the training points cost only 1.17 on average.

</details>

**How far can we trust one test set?** We drew twenty more for the same network. The accuracy went from 77.67 to 84.67 percent. For $n$ independent points and a true accuracy of $p$, the standard error is

$$\sqrt{\frac{p(1 - p)}{n}}$$

For $p = 0.818$, the mean of the twenty, and $n = 300$, that is 2.2 points. The gap of 14.00 is more than six times as large. But a difference of two points between two networks could be luck.

> **Good to know.** Nothing forces the test accuracy below the training accuracy. If the two are close, a lucky test set can come out on top. More test points help: the projects [MNIST](nn-p01) and [Fashion-MNIST](nn-p03) test on 10,000 images, where the formula gives 0.39 points for the same $p$.

**Read a gap beside its two accuracies.** There are four usual cases:

| Case | Training | Test | On the spiral |
|---|:---:|:---:|---|
| Underfitting | low | low | 8 hidden neurons: training 41.33 to 50.67, test 38.00 to 46.67 |
| Good fit | high | high | none of our runs |
| Overfitting | high | clearly lower | 64 neurons, with a gap of 10.67 to 14.00 |
| Distribution shift | high | often lower, by any amount | not measured: it needs test data from another source |

Our 64 neurons do not fit neatly into one row. On seeds 1 to 3, the training accuracy is only 78.00 to 88.00 percent. These networks miss many of their own points, and are still more than ten points worse on new ones: a bit of both.

> **Watch out.** With 8 neurons, the gaps are the smallest of this post, from 0.33 to 7.00 points, and the network is little better than guessing. A small gap alone is no praise. (Part of the trouble is dead neurons, as in [post 17](nn-017): only 4 to 7 of the 8 are alive at the end.)

<details>
<summary>Show the output for seed 0 and for all five seeds</summary>

```text
last epoch of the loop, before its update: loss 0.0806  acc 0.9633
training data  loss 0.0806  acc 0.9633  (289 of 300)
test data      loss 1.1168  acc 0.8233  (247 of 300)
gap            loss +1.0362  acc 0.1400  (14.00 percentage points)
distinct points the two sets share: 1 (the centre (0, 0), where every arm starts)
```

```text
misclassified test points: 53 of 300, mean loss 6.0916, share of the summed loss 0.9637
correct test points: 247 of 300, mean loss 0.0493
misclassified training points: 11 of 300, mean loss 1.1715
```

```text
test accuracy: lowest 0.7767, highest 0.8467, mean 0.8180
sets that reach the training accuracy of 0.9633: 0 of 20
binomial standard error at p = 0.818: 0.0223 for 300 points, 0.0039 for 10,000
```

```text
seed  train loss  train acc  test loss  test acc  gap in points
   0      0.0806     0.9633     1.1168    0.8233          14.00
   1      0.3915     0.8333     0.8949    0.7200          11.33
   2      0.4721     0.7800     0.8288    0.6733          10.67
   3      0.3070     0.8800     0.6568    0.7700          11.00
   4      0.1129     0.9633     1.1503    0.8267          13.67
loop's last accuracy, before its update: 0.9633  0.8233  0.8133  0.8867  0.9633
```

</details>

## 5. What overfitting looks like

### 5.1. The shape of the loss curves

We now read both sets every 100 epochs during training, forward only. The points are the same as before, because the loop draws no random numbers.

![Two charts against epochs 0 to 10,000 for seed 0, both sets read every 100 epochs. Top, the loss: both start at ln 3, 1.0986; the training loss falls to 0.0806; the test loss is lowest, 0.4900, at epoch 700, then climbs to 0.8000 at epoch 5,000 and 1.1165 at epoch 10,000. Bottom, the accuracy: the training accuracy rises to 96.33 percent; the test accuracy is 81.33 percent at epoch 700, 84.67 at epoch 5,000 and 82.33 at epoch 10,000. A dotted line marks epoch 700 in both.](diagrams/03-loss-curves.svg)

*Seed 0. Above, the two losses part ways after epoch 700. Below, the two accuracies.*

Up to epoch 700, both losses fall together. Then the test loss turns, and ends at more than twice its lowest value, while the training loss keeps falling. This is the classic picture of overfitting. The training loss alone shows nothing of it.

> **Predict first.** We compare the same two moments, the lowest test loss and the end of the run, on all five seeds. On how many is the test accuracy *higher at the end*?
>
> - **A.** On one or none, because the test loss has got worse
> - **B.** On all five, although the test loss has got worse
> - **C.** On two or three, because the difference is noise

<details>
<summary>Check your prediction</summary>

**B.** It is higher by 1.00 to 12.33 points. The test loss is worse on all five as well, by 0.08 to 0.63. Both can be true: on balance, more points end up on the right side, while those on the wrong side cost more and more as the network gets surer of itself. The accuracy gap is no guide either: it widens on three seeds and narrows on two.

</details>

Held-out curves are not smooth, so read a turn from many checks, and not from the first rise. Prechelt (1998) studies rules for this.

> **Watch out.** We found the turn by looking at the test set. For a diagnosis, that is fine. But the accuracy at an epoch chosen like this is no longer an honest result.

Stopping where the held-out loss is lowest is called **early stopping**. If somebody will use the *probabilities*, the low loss matters. If only the predicted class counts, judge by the accuracy. On these five seeds, early stopping would have cost some.

<details>
<summary>Show seed 0 along the run, and the turn on all five seeds</summary>

```text
epoch  train loss  train acc  test loss  test acc
    0      1.0986     0.3600     1.0986    0.3567
  100      0.7692     0.6733     0.8433    0.6200
  300      0.4453     0.8400     0.5727    0.7733
  700      0.2872     0.8900     0.4900    0.8133
 1000      0.2382     0.9133     0.4968    0.8200
 2000      0.1621     0.9333     0.5347    0.8400
 5000      0.1097     0.9467     0.8000    0.8467
10000      0.0806     0.9633     1.1165    0.8233
```

Each row compares the check with the lowest test loss with the end of the run.

```text
seed  epoch  test loss -> end     test acc -> end     gap in points -> end  boundary -> end  weight norm -> end
   0    700  0.4900 -> 1.1168     0.8133 -> 0.8233      7.67 -> 14.00            2161 ->  2346      54.75 -> 187.46
   1   1100  0.7635 -> 0.8949     0.6567 -> 0.7200     10.00 -> 11.33            2030 ->  2286      36.11 ->  66.14
   2   2400  0.7201 -> 0.8288     0.6267 -> 0.6733     11.67 -> 10.67            2277 ->  2402      52.89 -> 122.63
   3   2800  0.5719 -> 0.6568     0.7367 -> 0.7700     11.33 -> 11.00            2214 ->  2234      63.63 -> 104.34
   4    400  0.7419 -> 1.1503     0.7033 -> 0.8267     11.00 -> 13.67            1916 ->  2246      35.28 -> 135.46
runs whose test accuracy is lower at the check of lowest test loss than at the end: 5 of 5
```

</details>

### 5.2. The geometry of the decision boundary

With two inputs, we can draw what a network answers. The usual picture is this: a good classifier draws smooth curves and accepts a few misses, and an overfitted one bends its boundary around single points, noise included. Does that happen here?

![Two plots of the plane from minus 1 to 1 for seed 0, each tinted by the class the network answers on a 201 by 201 grid, with the 300 training points on top and the misclassified ones ringed. Left, epoch 700, the check of lowest test loss: 33 training points wrong, train 89.00 and test 81.33 percent, boundary length 2,161, weight norm 54.75. Right, epoch 10,000: 11 wrong, 96.33 and 82.33 percent, boundary length 2,346, weight norm 187.46.](diagrams/04-boundary-check-vs-end.svg)

*Seed 0 at the lowest test loss and at the end. The rings mark training points that the network gets wrong.*

Only a little. Counted as neighbouring grid points with different answers, the boundary grows by 1 to 17 percent, depending on the seed. And at the end, 11 of the 300 training points are still wrong on seed 0.

What does grow is the weights. Their **norm**, the root of the sum of all squared weights, ends 1.64 to 3.84 times as large. Larger weights can make the probabilities change more steeply across the boundary. That fits the costly mistakes of Section 4: the boundary moves in places and gets hardly longer, but the network is surer on both sides of it.

> **Good to know.** Of two models that fit equally well, prefer the simpler one, says **Occam's razor**. But "simpler" does not mean "fewer parameters": two networks of equal size can compute very different functions. Within one architecture, small weights are a rough sign of a simple function, and no exact measure.

## 6. Four levers against overfitting

| Lever | What it changes | Where we build it |
|---|---|---|
| **Capacity** | the architecture: fewer neurons or layers | here, and [post 29](nn-029) |
| **Epoch budget** | the schedule: stop before the held-out loss climbs | Section 5.1, and post 29 |
| **Weight penalties (L1, L2)** | the loss: a term that grows with the weights | [post 30](nn-030) |
| **Dropout** | the forward pass in training: random activations are set to zero | [post 31](nn-031) |

For the first lever, we train the same five seeds with other widths. With 8, the gap shrinks on all five seeds. But the test accuracy is 28.33 to 41.67 points lower than with 64.

> **Predict first.** The 64 neurons overfit. We *double* them to 128 and change nothing else. What happens to the test accuracy?
>
> - **A.** It rises on every seed
> - **B.** It falls on most seeds
> - **C.** It hardly moves, while the training accuracy rises

<details>
<summary>Check your prediction</summary>

**A.** It rises by 0.33 to 19.33 points. The smallest two gains, 0.33 and 1.00, are within the noise of a test set, and the largest takes seed 2 from 67.33 to 86.67 percent. More capacity gives more room to overfit, so B is the textbook guess. But on seeds 1 to 3, the 64 neurons did not even fit their training points well. With 128, 94.33 to 98.00 percent of those are right. The gap is wider on three seeds and narrower on two.

![Three dot plots for 8, 64 and 128 hidden neurons, 51, 387 and 771 parameters, one row per seed from 0 to 4, each with the training accuracy as a green circle and the test accuracy as a hollow blue diamond. 8 neurons: test 38.00 to 46.67 percent, gap 0.33 to 7.00 points. 64 neurons: test 67.33 to 82.67 percent, gap 10.67 to 14.00 points. 128 neurons: test 80.67 to 86.67 percent, gap 7.67 to 16.67 points.](diagrams/05-three-widths.svg)

*The distance between circle and diamond is the gap. What we want is a diamond far to the right.*

So on this problem, 64 neurons are not too many, although the network overfits.

</details>

> **Tip.** Look at the training accuracy before you reach for a lever. If it is low, the network underfits, and a lever that holds it back is the wrong one. Try more neurons, more layers or more epochs.

<details>
<summary>Show the output for both widths</summary>

A width changes how many draws the weights take, so each width is tested on 300 points of its own.

```text
== 8 neurons, after the last update
train accuracy 41.33 to 50.67 percent, test accuracy 38.00 to 46.67 percent, gap 0.33 to 7.00 points
== 128 neurons, after the last update
train accuracy 94.33 to 98.00 percent, test accuracy 80.67 to 86.67 percent, gap 7.67 to 16.67 points
```

```text
hidden neurons whose output is zero on all 300 training points, after the last update, by seed: 3  2  4  1  4
neurons still alive: 4 to 7 of 8
```

</details>

Every lever has a setting that training does not learn: the width, the number of epochs, the strength of a penalty, the dropout rate. Like the learning rate, these are **hyperparameters**. To pick one by the test accuracies above would use up the test set. Post 29 shows another way.

## 7. Make it run: the test pass, the seeds and the widths

| Script | What it shows | Time |
|---|---|:---:|
| [`network.py`](codebox) | the classes, the training loop and `evaluate` | 1 s |
| [`test_pass.py`](codebox) | seed 0: the test pass, and the twenty test sets | 10 s |
| [`seed_spread.py`](codebox) | five seeds, and the test loss along the run | 45 s |
| [`narrower.py`](codebox), [`wider.py`](codebox) | 8 and 128 hidden neurons | 25 s, 70 s |
| [`what_can_go_wrong.py`](codebox) | three other test passes from Section 3 | 20 s |

All need the `nnfs` package. The count of the 30 confident mistakes in Section 4 comes from a separate look at the same run.

## Case file: the piano in the window

The shop below is invented. The numbers come from a small training run on made-up notes.

A shop sells second-hand pianos. A technician has judged the hammer felt of 20 instruments, each as a whole: too soft, right, or too hard. From each one, the shop records 15 notes, and describes every note by two numbers, how bright it is and how fast it fades. A small network learns the verdict from these two.

The 300 notes are shuffled. The network trains on 200 of them, and the other 100 are its test set. Then 20 more pianos arrive, from the same kind of sellers. They are recorded and judged in the same way:

| Notes | Right |
|---|:---:|
| 200 training notes | 198 (99%) |
| 100 test notes | 88 (88%) |
| 300 notes of the 20 new pianos | 212 (71%) |

> **Case question 1.** The test set promised 88 percent. Why was that so far off?
>
> - **A.** The test set was too small, and 88 was a lucky draw
> - **B.** The network was trained for too long, and the test came too late to show it
> - **C.** The network had already met the pianos of the test set

<details>
<summary>Check your answer</summary>

**C.** The *notes* were shuffled, so nearly every piano has some on both sides. A test note resembles its neighbours from the same piano, and carries the same verdict. The strangers were relatives of the regulars. Answer A falls short: the standard error of 88 percent on 100 independent notes is 3.2 points, and 17 are missing. Answer B may even be a fault of the network, but a test set of truly new pianos would have shown it.

</details>

The shop wants to play one note on each piano and put in a card: the verdict, with its probability. If the network is less than 80 percent sure, the technician listens first. Two versions of the network were saved, and both have been scored on the 300 new notes:

| Saved after | Training loss | New notes: right | New notes: loss |
|:---:|:---:|:---:|:---:|
| 100 epochs | 0.18 | 208 | 0.98 |
| 3,000 epochs | 0.02 | 212 | 3.52 |

> **Case question 2.** Which version writes the cards?
>
> - **A.** That of epoch 3,000, because it gets more of the new notes right
> - **B.** That of epoch 100, because its loss on the new notes is lower
> - **C.** That of epoch 3,000, because its training loss is lower

<details>
<summary>Check your answer</summary>

**B.** The cards print probabilities, and a loss of 3.52 with 212 right answers means that mistakes are made with great confidence. That is a strong hint, and a count under the shop's rule confirms it: the later network makes 85 of its 88 mistakes with a probability of at least 80 percent, and the technician never hears of them. The earlier one makes 57 such mistakes, and passes 73 notes on. Four more right notes do not make up for that.

</details>

<details>
<summary>Close the case</summary>

No card goes into a piano yet, because even the better version makes too many confident mistakes. The next test set keeps whole *pianos* out of the training, and many of them: 15 notes of one piano are hardly 15 independent opinions. The 20 new pianos have helped to choose a version, so they cannot give the final number. We repeated the story with ten made-up shops. In all ten, the shuffled test set promised too much, by 3 to 35 points, and the later network had the higher loss on new pianos. In nine, it also made more confident mistakes.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Reporting only the training accuracy.
2. Setting the same seed again before the test points are drawn.
3. Leaving `backward` or the optimiser in the test pass.
4. Computing a gap from two different states of the weights.
5. Taking a small gap for a good model.
6. Choosing a width or an epoch by the test set, and then reporting that same test accuracy.

## Further reading

- Geman, S., Bienenstock, E., and Doursat, R., *["Neural Networks and the Bias / Variance Dilemma"](https://doi.org/10.1162/neco.1992.4.1.1)* (Neural Computation, 1992).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/ml.html)*, section 5.2 (MIT Press, 2016).
- Hastie, T., Tibshirani, R., and Friedman, J., *[The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)*, chapter 7 (Springer, 2009).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 11 (2020).
- Prechelt, L., *["Early Stopping: But When?"](https://doi.org/10.1007/3-540-49430-8_3)* (Neural Networks: Tricks of the Trade, 1998).
- Vapnik, V., *[Statistical Learning Theory](https://www.wiley.com/en-us/Statistical+Learning+Theory-p-9780471030034)* (Wiley, 1998).

## What to read next

- **[Post 29 - Validation and hyperparameter tuning](nn-029):** a third set of data, so that widths, epochs and penalties can be chosen without using up the test set.
- **[Post 30 - L1 and L2 regularisation](nn-030):** a penalty on the size of the weights, which grew here while the test loss climbed.
