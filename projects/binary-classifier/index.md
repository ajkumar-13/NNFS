# Project: binary-classifier

> **TL;DR.** We train a small network twice. The first time it gets 174 of 200 answers right, and nothing in the training looks wrong. But is 174 good? In this project we find a lowest and a highest mark for a result, and with their help we catch a network that hardly deserves the name.

![A chart of 200 points in the plane. 106 circles form an arch, 94 squares form a bowl, and each reaches into the opening of the other without touching it.](diagrams/01-two-moons.svg)

*The task: the network gets the position of a point, and says whether it is a circle or a square.*

<details>
<summary>In a hurry? The whole project in one minute</summary>

Reading the full page? Leave this closed, because it gives away the answers.

- **A network can be broken and still get 87 percent.** Loss, accuracy and test all look healthy. No error message comes.
- **Give the same task to a straight line.** It has three parameters. If your network is no better, it is not using the others.
- **The cause was in the first weights.** From such a small start, the neurons all grew in the same two directions and became copies. In the end, none of them bent anything.
- **Every task has a ceiling.** With more noise, our good network gets 192 of 200. The best rule that can exist gets 194.
- **A training score above the ceiling is a warning.** Whatever goes beyond it has been learned by heart.
- **Usually you do not know the ceiling.** But you can find out roughly where it is.

**Have ten minutes?** Read [Section 3](#3-the-rival-with-three-numbers) for the straight line, and [Section 5](#5-how-good-can-it-get) for the ceiling.

</details>

> **Before you start.** Each training takes about two seconds on a laptop, without a graphics card. The points are generated on your computer, so there is no data to fetch.
>
> **Prerequisites:** [Post 34 - Sigmoid and binary cross-entropy](nn-034) for the output and the loss, and [Post 33 - Weight initialisation](nn-033) for the first weights.
>
> **Safe to skip?** You can skip this page if you can say how a network with 337 parameters ends up as a straight line, how you would notice, and what the best possible result of a task is.
>
> **After reading, you will be able to:**
>
> - Unmask a network that does no more than a much simpler rule.
> - Explain how too small first weights can turn the neurons of a network into copies.
> - Judge a result by how much was possible.
> - Recognise a training score that is too good.

---

## 1. The question: is the dial connected?

Your friend has bought a sewing machine with 200 stitches. For half a year they hem trousers with it, and every seam is perfect. Then they want to sew a flower. They turn the dial to number 87, and the machine sews a straight line. They try 88, 89, 140. A straight line each time. The dial has never been connected to anything.

Nobody lied, and nobody noticed. The trousers were fine. They would have been just as fine on grandmother's machine, which has one stitch.

This happens with networks, too. They have hundreds of parameters, or millions, and a decent result. Are they using them? In this project we take a task so small that we can draw it, and so we can see what usually stays hidden: which part of a network is doing the work. Then we ask the opposite question: when has a network got everything there is to get?

## 2. Two trainings, one difference

Our points lie on two half-circles that reach into each other. They are called the **two moons**. We make them ourselves: choose a place on one of the moons, and shift it a little at random, by 0.1 on average in each direction (to be exact, that is the standard deviation). We call this shift the **noise**. We make 1,000 points, train on 800, and keep 200 for the test.

The network gets the two coordinates. Then come two hidden layers of 16 neurons with ReLU, and one output with the sigmoid from [post 34](nn-034). That is 337 parameters. We train for 2,000 epochs with Adam.

We do this twice, with the same points and the same settings. Only the size of the first weights differs. Once we draw them as in the first posts of this series, `0.01 * randn`. Once we take the He initialisation from [post 33](nn-033), which makes them 35 to 100 times larger here.

| First weights | Loss at the start | Loss at the end | Right in training | Right in the test |
|---|---:|---:|---:|---:|
| `0.01 * randn` | 0.6931 | 0.2472 | 707 of 800 | 174 of 200 |
| He | 0.4717 | 0.0035 | 800 of 800 | 200 of 200 |

Side by side, it is clear which one is better. But in real life you do not have the second row. You have one network, and it gets 174 of 200. So cover the second row with your hand, and look at the first one again.

The loss has fallen by almost two thirds, and then levelled off, as it does when a training is finished. No `nan`, no error message. The test (87 percent) is almost as good as the training (88 percent), so the network has not learned anything by heart. Ten times as many epochs change nothing. You could easily think: this is a hard task, and 87 percent is what you can get.

One decision before we go on. The weights file also holds the 800 and the 200 points. We could have left them out, and made them again from the seed when testing. Then the file would be a third of the size. But another version of NumPy may deal other points for the same seed, and then some of the test points would be ones that the network has trained on. The result would look good, and nobody would notice.

## 3. The rival with three numbers

There is a cheap way to find out more. Give the same 800 points to something far simpler, and compare. For yes-or-no questions, that is **logistic regression**: our network without its hidden layers. Two weights, one bias, one sigmoid. Its border between the two answers is always a straight line.

> **Predict first.** The two moons reach into each other, so no straight line can separate them. How many of the 200 test points does the best line get right?
>
> - **A.** About 100, like tossing a coin.
> - **B.** About 140, clearly fewer than our network.
> - **C.** 174, exactly as many as our network.

<details>
<summary>Check your prediction</summary>

**C.** Look at the first figure again: a line that rises gently from left to right has most of the arch above it, and most of the bowl below. Only the tips are on the wrong side. So a line is not as bad as A and B suggest. And our network does no better at all. It even fails on the same 26 points.

</details>

One equal score could be chance. So we make 100,000 new points of the same kind. (That is the nice thing about points that you make yourself.) On 99,973 of them, the network and the line give the same answer. This network *is* the line. It has 337 parameters, and it does the work of three.

And because our task has only two inputs, we can look at it:

![Two charts of the same 200 test points in two interleaved half-circles. On the left, the border between the network's two answers is a straight, gently rising line that cuts through both half-circles, and 26 points on its wrong side are ringed. On the right, the border winds between the half-circles, and no point is ringed.](diagrams/02-two-borders.svg)

*The two networks after training. Both have the same 337 parameters, and only the one on the right uses them.*

With 784 pixels instead of two coordinates, you cannot draw such a picture. But you can still train the rival. That takes a few seconds, and it is the most useful thing on this page: **before you believe in a network, let a straight line do its job.** If the line is just as good, then either the task needs no network, or your network is broken. A second look tells you which. Here, the He network shows that far more was possible.

## 4. Why nothing bends

A network without ReLU is a straight line, however many layers it has. ([Post 03](nn-003) shows why.) The bends come from the ReLUs, and a ReLU has just one place where it bends: where its input changes from negative to positive. On one side of this place it is off, and on the other side it passes on its input as it is.

So a neuron can only bend something if some of the points are on one side, and some on the other. We counted that in the first hidden layer of our bad network. Of its 16 neurons, 7 are off for all 800 points, and 9 are on for all 800. Not one of them bends anything. In the He network, 12 of the first 16 do.

How does it come to this? We stopped the training again and again, and looked at the 9 neurons that are still active at the end. How large are they, and how many different kinds are there? (We count two neurons as the same kind if their two weights and the bias are in almost the same proportion.)

| After epoch | Size of a neuron, small start | Kinds, small start | Size of a neuron, He |
|---:|---:|---:|---:|
| 1 | 0.02 | nearly all different | 1.37 |
| 10 | 0.16 | 3 | 1.37 |
| 20 | 0.34 | 2 | 1.38 |
| 50 | 0.69 | 2 | 1.34 |

The He neurons hardly grow. They are large enough from the start, each in its own direction, and the training only corrects them. The small ones have to grow first, by about 30 times. And at the beginning, this network answers "about one half" to every point, so all its neurons get nearly the same message: some are to grow in this direction, the others in the opposite one. What they grow together is soon much larger than the tiny differences that we drew at random. After 20 epochs, only two kinds are left, one with six copies and one with three.

Two kinds of neurons can do little more than one can. Their bends move to the edge of the points and then out of them: for one kind the bend lies above all the points at the end, for the other below. What is left is a straight line, and as a line it is about as good as a line can be. So no small step makes it much better, and the training stays where it is.

It was no bad luck, either. With ten seeds and this noise, the small first weights gave a line ten times, with 173 to 181 right answers. He gave 197 to 200. Smaller steps in the training did not help. We tried steps of a tenth, and the neurons became copies all the same.

This is a story about *this* network. The deeper lesson is not "never use 0.01". Our [first projects](nn-p01) use it, and work. The lesson is that you cannot see such a failure in the loss or in the accuracy. You have to look for it.

> **Tip.** The comparison with the line is the real test. Counting the bends is a second hint: a neuron that is on, or off, for more than 99 percent of the points bends nothing worth mentioning. If no neuron is left that bends, the network is a line. But a few bends prove nothing: after 100 epochs, our bad network still had some at the edge, and already gave the same answers as the line. Our script [`how_good.py`](codebox) does both.

## 5. How good can it get?

Now to the good network. It got 200 of 200. That is perfect, isn't it?

> **Predict first.** We show it the 100,000 new points. How many does it get wrong?
>
> - **A.** None. It has understood the moons.
> - **B.** About 100, one in a thousand.
> - **C.** About 5,000. New points are much harder than the test.

<details>
<summary>Check your prediction</summary>

**B.** It is 93. With 200 test points, you cannot see something that happens once in a thousand: usually, none of the 200 is affected. So "200 of 200" does not mean "never wrong". It means "probably wrong in fewer than 2 of 100". C would be a network that has learned the training points by heart, but then the test would have shown it, because the test points were new to it as well.

</details>

Could a better network avoid these 93 mistakes? Some of them, but not all. The noise sometimes throws a point of the arch right into the bowl. Such a point looks like a square, and every sensible judge will call it one. It cannot be helped.

And because we made the points, we can say exactly how much cannot be helped. We know both moons, and we know how the noise shifts a point. So for any place in the plane, we can work out which of the two moons it is more likely to have come from. **On new points, nobody can do better on average than by always choosing the more likely moon**, no matter how large the network. This is the best possible rule (the experts call it the **Bayes classifier**). It gets 57 of the 100,000 points wrong. So of our 93 mistakes, only about 36 are the network's own.

Now we make the task harder. We double the noise to 0.2, so that the moons begin to mix, and train the He network again.

> **Predict first.** This time, the network gets 192 of 200 test points right. How many does the best possible rule get?
>
> - **A.** 194.
> - **B.** 198.
> - **C.** 200. It is the best possible, after all.

<details>
<summary>Check your prediction</summary>

**A.** With this much noise, about 3 of 100 points end up on the wrong side, and no rule can know that. So the network misses only two points that could have been had. "Best possible" does not mean "without mistakes", as C assumes. It means that the remaining mistakes are nobody's fault.

</details>

Here are all three networks between their two marks. The straight line is the floor, and the best possible rule is the ceiling:

![Three rows, each a band from the score of the straight line to that of the best possible rule, with the network as a dot, in percent of 100,000 new points. Too small first weights: line 88.2, network 88.2, best rule 99.9. Suitable first weights: line 88.2, network 99.9, best rule 99.9. The same with more noise: line 87.0, network 96.6, best rule 97.2.](diagrams/03-floor-and-ceiling.svg)

*An accuracy alone says little. What counts is where it stands between floor and ceiling.*

So 87 percent was bad, because 99.9 was possible. And 96 percent is good, because there is not much more than 97 to be had. If you try to squeeze the last 3 percent out of this task, you are wasting your time.

## 6. Too good

> **Find the mistake.** With the noise at 0.2, a colleague looks at the training points and cheers: "788 of 800 are right. The best possible rule gets only 780 of these. Our network is better than the best possible rule!"

<details>
<summary>Show the mistake</summary>

**The network has seen these 800 points, together with their answers.** The best rule only knows how the points were made. If the noise throws a circle in among the squares, the rule calls it a square, and is wrong. The network can put a dent into its border, just around this one point, and is right. But the dent is useless for new points, and even does harm: a square that lands there will be called a circle.

On the 100,000 new points, the order is as it has to be: 96.6 percent for the network, and 97.2 for the best rule. The surplus on the training points is not skill, it is memory.

</details>

That was no coincidence, either. We repeated it with ten seeds. On the training points, the network was better than the best possible rule every time, by 4 to 10 points. On new points, it was worse every time.

[Post 28](nn-028) recognised overfitting by the gap between training and test. Here you can see what the gap is made of: the network is a little above the ceiling in training, and a little below it afterwards. And this suggests a way to find the ceiling if you do not know it. Give the network more points. It cannot remember all their accidents, so the training score sinks. It sees the moons more clearly, so the score on new points rises. The two meet at the ceiling:

| Training points | Training | New points |
|---:|---:|---:|
| 240 | 100.0 % | 95.8 % |
| 800 | 98.5 % | 96.6 % |
| 2,400 | 97.6 % | 97.0 % |
| 8,000 | 97.2 % | 97.1 % |

*Noise 0.2, seed 0. The best possible rule gets 97.2 percent of the new points. With few points, the rows change by a percent or so from seed to seed. With 8,000, five seeds all came out between 97.0 and 97.2 in both columns.*

Suppose you knew nothing about how these points were made. You could still read from the last row that about 97 percent is the end, at least for a network like this one. That last part is important. If the network is broken, the two scores also meet, but too low: our straight line has 88 percent in training and 88 on new points. So look for the floor first, and only then for the ceiling.

> **Good to know.** With real data, nobody hands you the recipe. Then this helps: let two people answer the same questions separately, and see how often they disagree. If two doctors give different answers on 8 of 100 pictures, then some of your answers are wrong, or the pictures do not show enough. A network that is trained and tested with such answers will not reach 100 percent. And if it does, be suspicious.

## 7. What was wrong with it before

This project is older than this page, and we had made some of these mistakes ourselves.

**Two changes at once.** The first version used the small first weights and the noise 0.2. It got 170 of 200. Then somebody changed both on the same day, and it got 200. A great success for the He initialisation? We have now measured it one at a time. With better first weights and the old noise, it is 192. With the old weights and less noise, it is 174. So most of the 30 points came from the weights: 22 or 26 of them, depending on which of the two you change first. The rest came from an easier task.

**A test that asked too much.** Our own check demanded 200 of 200. But of the ten seeds, two get 197 and 199, and nothing is wrong with these networks. Now it asks for 97 percent. That is far above any straight line, and leaves room for luck.

**A picture that nobody had measured.** The old figure showed a beautiful curve between the moons, with two accuracies next to it. All of it was drawn by hand. In the figures on this page, every point and every border comes from a real run.

**A trap in the weights file.** A tiny prepared file could tell our program to reserve a huge amount of memory. Now the program checks whether each table in the file is as large as it claims, before it reads it. A reviewer still found a way around our first repair, with entries that are zero bytes long. That is closed, too.

## 8. Run it on your computer

You need [uv](https://docs.astral.sh/uv/), which brings Python along if you do not have it. [Download version 1.1.0](download), unpack it, and open a terminal in the folder `binary-classifier`. Then:

```bash
uv sync --frozen --no-dev
uv run --no-dev python -m binary_classifier.train
uv run --no-dev python -m binary_classifier.evaluate
uv run --no-dev python scripts/how_good.py
uv run --no-dev python scripts/draw_boundary.py
```

The second command trains, and the third prints the results. [`how_good.py`](codebox) puts the network between floor and ceiling, which takes about ten seconds. [`draw_boundary.py`](codebox) writes `boundary.svg`, a picture like our second figure. Open it with your browser.

Is your network ours? Compare the line `rounded sha256` with this one:

```text
rounded sha256 ea0952810787ea0f53aef045eaf1fc7a218f5292643f070ebf30dedee38d39e4
```

If it differs, look at the test. From about 194 of 200 up, your network is sound, too.

Now break it. For each of these, train with the options given, and then run the two scripts with the same `--weights`:

- **The straight line:** `--init small --weights small.npz`. For the picture, add `--out small.svg`.
- **More noise:** `--noise 0.2 --weights noisy.npz`. Draw the picture with `--points training`, and look for a dent in the border that only serves one or two points. Then try `--noise 0.4 --weights noisier.npz`, and compare the network with the line in the row of the new points. Is the network still worth it?
- **More points:** `--noise 0.2 --n-samples 10000 --weights many.npz`. This takes about 15 seconds. Do training and new points meet?

We tried these commands on Windows 10. We have not tried them on Linux or on a Mac.

### How we tested it

The download includes 211 tests. You start them with `uv sync --frozen` and then `uv run pytest`. They compare the gradients with measured slopes, and the best possible rule with rules that are shifted a little and must be worse. And they hand the program damaged and dangerous files. They do not check whether the trained network is good. For that, there is the check that we loosened in Section 7: `--min-accuracy 0.97`, for the third command.

## 9. What it does not do

- **It is a toy.** Two inputs, two classes, and points that we made ourselves. That is why we can see everything here, and why the 99.9 percent mean nothing for other tasks.
- **It knows only the moons.** For a point far away from both, it gives an answer too, and often a very confident one.
- **It does not prove that small weights always fail.** With a learning rate ten times as large, four of five seeds escaped from the straight line. The fifth ended by giving the same answer to every point.

The code is under the MIT licence, and the text and figures are under CC BY 4.0.

## Case file: the knock on the melon

The company, its melons and all numbers in this case are invented.

A fruit wholesaler has built a machine that knocks on melons. A microphone records the sound, and a network says: ripe, or not ripe. To train it, a taster cut open 3,000 melons and wrote down the answer for each. In the test, the network agrees with the taster on 84 of 100 melons, and on the training melons on 85.

> **Case question 1.** "84 percent, and it only took a week!" says the owner. What do you do first?
>
> - **A.** Let it train for longer, until the loss stops falling.
> - **B.** Find out how far you get with the simplest rule, for example by weight alone.
> - **C.** Buy 3,000 more melons.

<details>
<summary>Check your answer</summary>

**B.** You need a floor before you can say anything about the 84. It takes an hour, and the scales are already there. A and C may help later, but they cost time and melons, and you do not know yet whether anything is missing.

</details>

> **Case question 2.** You try one rule: "Heavy means ripe." It also gets 84 percent. And it is wrong on almost the same melons as the network. What do you suspect?
>
> - **A.** Melons are simply hard to judge. 84 percent is the ceiling.
> - **B.** The network has learned its training melons by heart.
> - **C.** The network has become this simple rule, and you look at its neurons and at its first weights.

<details>
<summary>Check your answer</summary>

**C.** Two judges who make the same mistakes are probably using the same rule. (The network can hear the weight: heavy melons sound lower.) So you look inside: almost no neuron switches, and the weights started at 0.01. A could be true, but equal scores do not show it, because a floor is not a ceiling. With B, the training score would be far above the test, and not just at 85.

</details>

> **Case question 3.** With better first weights, the network gets 93 percent. Now the owner wants 99. How do you find out whether that is possible?
>
> - **A.** Both tasters try the same 200 fresh melons, and neither sees what the other one writes.
> - **B.** You train until all the training melons are right.
> - **C.** You take a network with ten times as many neurons.

<details>
<summary>Check your answer</summary>

**A.** The two tasters agree on 90 of 100 melons. Suppose that both slip equally often, and independently of each other. Then each of them is wrong on about 1 melon in 20, and even a judge who is always right would agree with the first taster on only about 95 of 100. So 99 is very unlikely, and the 93 are not bad at all. B only shows how much the network can remember. C can fail for two reasons, and you would not know whether it was the network or the melons.

</details>

<details>
<summary>Close the case</summary>

The owner is disappointed for a minute. Then they ask the right question: "On which melons do the two of them disagree?" It is the ones that need another day or two. So the machine gets a third basket, "ask again on Thursday", for all melons with a probability between 0.3 and 0.7. For the other melons, it now agrees with the taster on 98 of 100. The tasters still argue about the third basket. They say it is the best part of the job.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Believing in a network because its loss falls and no error appears.
2. Taking equal scores in training and test as proof that all is well.
3. Reporting an accuracy without the score of a simple rule.
4. Reading "200 of 200" as "never wrong".
5. Hunting for the last percent when the data does not contain it.
6. Cheering about a training score above the ceiling.
7. Changing two things at once, and giving all the credit to one of them.

## Further reading

- scikit-learn, [make_moons](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html): the two moons in a well-known library. Ours have the same shape, but other noise.
- Hastie, Tibshirani and Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/), Section 2.4: the best possible rule, with a picture of its border. The book is free on the website of the authors.
- Goodfellow, Bengio and Courville, [*Deep Learning*](https://www.deeplearningbook.org/), Section 5.2: its Figure 5.4 shows how the errors in training and on new examples meet as the data grows.

## What to read next

- **[Post 35 - What to read after this series](nn-035):** where to go from here.
- **[Project: california-housing-regression](nn-p04):** the same question, "compared with what?", for a network that answers with a number.
