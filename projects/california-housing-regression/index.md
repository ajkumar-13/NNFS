# Project: california-housing-regression

> **TL;DR.** So far, our networks chose one of a few classes. This one answers with a number: what a home in a Californian neighbourhood is worth, in dollars. It is never exactly right, and usually wrong by tens of thousands. In this project we find out what it takes to call such a result good, and whether this task needs a network at all.

![A chart with about a thousand points. Horizontally the published value, vertically the network's prediction. The points form a broad band along the diagonal. At the right edge, many of them stand in one vertical line at 500,001 dollars.](diagrams/01-predicted-and-published.svg)

*Every point is a neighbourhood that the network did not see in training. On the dashed line, prediction and truth would be equal. What the points at the right edge are doing, we find out in Section 5.*

<details>
<summary>In a hurry? The whole project in one minute</summary>

Reading the full page? Leave this closed, because it gives away the answers.

- **A number instead of a class** takes three changes: one output neuron, no softmax, and the mean squared error as the loss.
- **The network is off by 49,222 dollars (RMSE)**, or 50,905 when every neighbourhood is tested once. But four of five predictions are closer than that, and the worst 5 percent make up half of the squared error.
- **Always ask: compared with what?** The mean of the ten neighbourhoods that are most alike in place and income needs no network, and is better: 46,880 dollars against 50,905.
- **Sort errors by the prediction, not by the truth.** When you use the network, the prediction is all you have.
- **The highest value in the data is not a value.** 965 neighbourhoods are recorded at 500,001 dollars, which means "more than 500,000".
- **The usual test is a kind one.** In parts of California that the network has never seen, its error grew from 50,905 to 64,287 dollars. A line with squares and products of the inputs was about as good there: 65,532. So with these eight columns, we have not shown that a network is needed.

**Have ten minutes?** Read [Section 4](#4-better-than-what) for the comparison, and [Section 6](#6-good-where) for the test that most people forget.

</details>

> **Before you start.** The project trains on your own computer in under a minute, without a graphics card. It fetches 0.4 MB of data once, and sends nothing.
>
> **Prerequisites:** [Post 12 - Backpropagation through a single neuron](nn-012) for the squared error, [Post 29 - Validation and hyperparameter tuning](nn-029) for scaling without leaks, and [Post 32 - Mini-batching](nn-032) for the training.
>
> **Safe to skip?** You can skip this page if you can say what an error of 49,222 dollars has to be compared with, and why a random test set can be too easy.
>
> **After reading, you will be able to:**
>
> - Turn a classifier into a network that predicts a number.
> - Judge an error by comparing it with simple rules that need no network.
> - Find the group of cases for which a good average hides a bad result.
> - Choose a test that is like the later use.

---

## 1. The question: four kilograms

At a village fair, a man guesses weights. You pay a coin, he takes a look, and says a number. Today he is wrong by four kilograms.

Is he any good? If he was guessing the weight of a bull, he is a genius. If it was a baby, he should look for another job.

With a classifier, we could count: right or wrong. A number is hardly ever exactly right. So we can only ask how far off it is, and that alone says little. In this project a network guesses the value of homes, and is off by 49,222 dollars. We ask what the fair would ask: compared with what? For which homes? And also in a village where he has never been?

## 2. A network that answers with a number

The data comes from the American census of 1990. California was divided into small areas of about 1,400 people each. We call them neighbourhoods here, and there are 20,640 of them. For each one, we know eight numbers: the median income, the median age of the houses, the rooms, bedrooms and people per household, the population, and the latitude and longitude. The network is to predict a ninth: the median value of the homes. (The median is the one in the middle, if you line them all up by value.) Predicting a number like this is called **regression**.

What do we have to change in our classifier? Less than you may think:

1. **One output neuron, and nothing behind it.** Softmax would turn the outputs into probabilities that sum to 1. With a single neuron, that is always 1. So we leave it out, and the output of the last layer is the answer.
2. **Another loss.** Cross-entropy needs classes. We take the squared distance between the prediction and the truth, averaged over the batch: the **mean squared error**.
3. **A scaled target.** Values around 200,000 would give huge losses and gradients. So we subtract the mean and divide by the standard deviation, as with the inputs. In the end, we calculate back to dollars.

$$L = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2 \qquad \frac{\partial L}{\partial \hat{y}_i} = \frac{2\,(\hat{y}_i - y_i)}{N}$$

You know the gradient on the right from [the single neuron in post 12](nn-012). Everything before the last layer remains: two hidden layers of 64 neurons with ReLU, L2, Adam and mini-batches. They pass gradients on, and do not care which loss these come from. The network has 4,801 parameters, and 200 epochs take about 20 seconds.

> **Watch out.** The predictions have the shape $(N, 1)$, and the targets often $(N,)$. If you subtract them, NumPy does not complain. It gives you a table of $N \times N$ differences, every prediction minus every target, and the network learns nonsense. Our [`Loss_MSE`](codebox) brings both into the same shape first.

One decision deserves a word. The means and standard deviations for the scaling come from the training part alone, as [post 29](nn-029) demands. And we store them in the weights file. Without them, the file would be useless to anybody who does not have the training data: the network says 0.7, and they cannot turn that into dollars.

> **Good to know.** The stored numbers also catch a nasty mix-up. The seed decides which neighbourhoods are kept for the test. If you test with another seed than you trained with, the network already knows most of the test, and the result is far too good. The program notices that the stored numbers do not fit, and refuses.

## 3. One number for 4,128 errors

We hold back a fifth of the neighbourhoods, 4,128, and train on the rest. Then we compare. To put all the errors into one number, we take the mean of their squares, as in the loss, and the root of it. This is the **RMSE** (root mean squared error), and it is in dollars again. Ours is **49,222 dollars**.

> **Predict first.** How many of the 4,128 predictions are closer to the truth than 49,222 dollars?
>
> - **A.** About half. It is the average error, after all.
> - **B.** About two thirds.
> - **C.** About four fifths.

<details>
<summary>Check your prediction</summary>

**C.** It is 79 percent, and half of all predictions are even closer than 22,714 dollars. Squaring makes a large error count far more than a small one: the worst 5 percent of the predictions make up 49 percent of the whole sum. A would be true for the median error. B is what many people remember from the bell curve, but these errors do not follow it: there are more very small and more very large ones.

</details>

If you only want to know how far off the network is on average, take the mean of the distances without squares, the **MAE** (mean absolute error). It is 33,708 dollars. Neither of the two is more correct. The RMSE is the right one if a large mistake is much worse for you than several small ones.

And would another seed give the same? We tried ten. To make them comparable, we use a third measure, **R²**. It says which part of the squared error you save, compared with someone who always answers the mean. 0 is no better than that, and 1 is perfect.

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R² | 0.823 | 0.814 | 0.807 | 0.788 | 0.795 | 0.791 | 0.800 | 0.802 | 0.815 | 0.807 |

Seed 0, the one we have used so far, is the best of all ten. So was the network lucky? No, the test was. The seed decides how the training runs (the first weights and the order of the batches), and also which neighbourhoods are tested. We kept the test of seed 0 and trained seven more times with other weights and another order. All seven came out between 0.818 and 0.829, better than any of the other nine seeds. So it is mostly the test that matters. Seed 0 has drawn easy neighbourhoods.

## 4. Better than what?

To get rid of this luck, we deal all neighbourhoods into five groups and train five networks. Each of them is tested on the group that it did not see. In the end, every neighbourhood has been tested exactly once. ([Post 29](nn-029) calls this 5-fold cross-validation.) The RMSE is then 50,905 dollars, a little more than before.

Now for the comparison. The first two rivals are simple. One always answers the mean of the training values, and is off by 115,397 dollars. The other multiplies each of the eight inputs by a fixed number and adds them up, a least-squares line. That is the best that a network without hidden layers could do. It is off by 72,699 dollars. So far, our network looks very good.

> **Predict first.** The third rival does not learn at all. It looks up the five training neighbourhoods that are nearest on the map, and answers their mean value. How far is it off?
>
> - **A.** About 52,000 dollars, almost as good as the network.
> - **B.** About 73,000 dollars, like the line.
> - **C.** About 100,000 dollars, a little better than always answering the mean.

<details>
<summary>Check your prediction</summary>

**A.** It is off by 51,701 dollars, just 796 more than our network. By the MAE, it even wins: 32,914 against 33,992 dollars. Good schools, a view of the sea or a noisy road are not in the data. But they are in the prices next door. B and C underestimate how alike neighbours are.

</details>

An estate agent would ask more: what were *similar* houses next door sold for? So the fourth rival takes the ten training neighbourhoods that are most alike in place *and* income, and answers their mean. It needs one more number: how much does a different income count, compared with a kilometre? We let the training groups choose it, by predicting each other. The tested group had no say.

| Tested among known neighbours | RMSE | MAE |
|---|---:|---:|
| Always the mean | 115,397 | 91,174 |
| Straight line | 72,699 | 53,163 |
| Five nearest | 51,701 | 32,914 |
| **Ten, place and income** | **46,880** | **29,662** |
| Network | 50,905 | 33,992 |

**Our network loses.** It is off by 4,025 dollars more than a rule that knows two things and needs no gradient. With other settings, it might win. As it stands, take the rule to fill gaps in this map.

> **Tip.** Look for the best simple rule *before* you train, and give it the same care as your network. Ask somebody who knows the subject how they would guess.

## 5. Good for which homes?

One RMSE for all can hide a lot. So let us cut the test into bands. These are again the 4,128 neighbourhoods of seed 0:

| Published value, in dollars | Neighbourhoods | Mean error | RMSE |
|---|---:|---:|---:|
| under 100,000 | 740 | +21,655 | 39,015 |
| 100,000 to 150,000 | 754 | +19,638 | 40,535 |
| 150,000 to 200,000 | 888 | +12,258 | 36,932 |
| 200,000 to 250,000 | 559 | +8,378 | 45,596 |
| 250,000 to 300,000 | 399 | +1,775 | 55,222 |
| 300,000 to 400,000 | 429 | −13,174 | 66,506 |
| 400,000 and more | 359 | −37,355 | 77,363 |

A plus means that the network answers too much. In the first row, the RMSE is only 39,015 dollars, the second smallest. But these homes are worth 75,239 dollars on average, so that is more than half of their value. It is the baby from the fair, and not the bull.

> **Find the mistake.** A colleague looks at the first row and has an idea: "For cheap homes, the network is 21,655 dollars too high on average. So whenever it predicts less than 100,000, we subtract 21,655. Then it fits."

<details>
<summary>Show the mistake</summary>

**The table is sorted by the truth, but your colleague only has the prediction.** Sort the same neighbourhoods by what the network says, and look at those with a prediction under 100,000: there it is only 5,543 dollars too high. Subtract 21,655, and it is 16,112 too low.

How can both be true? If you pick the homes that really are the cheapest, you also pick all those that the network took for something better. And you leave out the better ones that it took for cheap. So the errors that remain are mostly too high. At the top, it is the other way round. You would find this pattern even with a network that cannot be improved.

</details>

So sort by the prediction, if you want to know how far to trust an answer. (The script prints both tables.) On one thing they agree, roughly: the more expensive the homes, the larger the error in dollars.

### The value that is not a value

Now for the points at the right edge of the first figure. In 965 neighbourhoods, the value is 500,001 dollars, to the dollar. That is no coincidence. The census wrote down no median above 500,000, but this number instead. It means "more than that". Were the homes there worth 510,000, or two million? The data does not say.

We could have thrown these neighbourhoods away. Then the error in dollars would look smaller, and the network would know nothing about the most expensive areas. We keep them, and report them separately: 207 of them are in the test, and there the network is 31,246 dollars too low on average. This is the distance to 500,001, and not to the truth. The true error is larger, and nobody can calculate it from this data.

> **Good to know.** Such a limit is called **censoring**, and you find it everywhere: a scale that ends at 150 kg, a survey with the box "10 or more", a test stopped after an hour. Before you train, count how often the largest and the smallest value occur. If one of them occurs hundreds of times, it is probably not a measurement.

## 6. Good where?

So the neighbours are strong. Why? Because there *were* neighbours. We dealt the neighbourhoods at random, so a tested one lies in the middle of others that we know. In the data, positions are rounded to about a kilometre, and 55 percent of the tested neighbourhoods share theirs with one in the training part.

That is fine if we want to fill gaps in a map. But for an area without any known values, this test is too kind. It asks the man at the fair about bulls whose brothers he weighed this morning.

So we deal again, and this time in whole pieces. We cut the map into squares of one degree, about 111 kilometres from south to north and 90 from west to east. A square always stays together: either all of it is trained on, or all of it is tested. (Only along the edges, a tested one may still have a known neighbour.)

![Two maps of California made of points. On the left, the tested neighbourhoods are scattered evenly among the others. On the right, they fill whole squares of the map, and the squares around them are without any.](diagrams/02-two-ways-to-deal.svg)

*One of the five groups, dealt in two ways. Both times, the same number of neighbourhoods is tested.*

> **Predict first.** The network was off by 50,905 dollars, and the five nearest neighbours by 51,701. What happens in the whole squares?
>
> - **A.** Not much. There are still more than 16,000 neighbourhoods to learn from.
> - **B.** Both get worse, but the five neighbours far more than the network.
> - **C.** Both get worse by about the same amount, because both are missing the same neighbours.

<details>
<summary>Check your prediction</summary>

**B.** The network is now off by 64,287 dollars, and the five neighbours by 101,609. The nearest known homes are often far away now, and their prices say little. The network has also learned something that holds everywhere, for example that high incomes and expensive homes go together. A forgets that the 16,000 are in the wrong place. C would be right if the network had only learned the map by heart.

</details>

Our fourth rival falls back as well, to 75,863 dollars. The straight line stays at 75,300. So now the network is clearly ahead, isn't it?

Give the line a second chance first. For a straight line, 1,000 dollars more income always count the same, by the sea and in the desert. More columns can change that: the square of each input, and the product of every two. (Four inputs have a few huge values, so we take their logarithm first.) That makes 44 columns instead of eight, and still needs no training, only one calculation.

![Six pairs of bars, the error in dollars when neighbourhoods are dealt singly and in whole squares. Always the mean: 115,397 and 117,518. Straight line: 72,699 and 75,300. Line with products: 61,048 and 65,532. Five nearest: 51,701 and 101,609. Ten, place and income: 46,880 and 75,863. Network: 50,905 and 64,287.](diagrams/03-seen-and-unseen-places.svg)

*The network and its five rivals, in both tests.*

In whole squares, this line is off by 65,532 dollars, and the network by 64,287. That is no real lead: with two other starts, the network got 66,676 and 65,780. We also moved the squares five times by a part of a degree. In these six cuts, the network was ahead of the longer line twice, and behind it four times.

One cut held back the whole area around San Diego in the far south. Beyond the edge of what it knows, a network simply continues its curves. It predicted 336,919 dollars there on average, where 197,056 was right. This is called **extrapolation**. The longer line did not fail there, but it can: without the logarithms, it was off by 149,000 dollars or more in every cut.

**So with these eight columns, we have not shown that a network is needed.** Among known neighbours, one of our rivals was better. In new places, another did about as well. There may be better rules, and better networks, than those we tried. What speaks for the network: nobody had to choose logarithms and products for it. For the line, a person did, and tried several forms with these results in view.

Which of the two tests is the right one? The one that is like your use. If you fill gaps between known neighbourhoods, deal them singly. If you go to new places, hold back whole places. This is not only about maps. If a network is to judge new patients, hold back whole patients, and not single X-rays. If it is to predict next month, hold back the last months.

## 7. What was wrong with it before

This project is older than this page, and three things in it were not as they should be.

**Numbers without a run.** The old description said that for the neighbourhoods at the limit, the network predicts "about 200 to 280 thousand dollars". In the documented run it is 468,755. A figure showed six results that no run had ever given. Both are gone.

**A check that only luck could pass.** Our own test command asked for an R² of 0.82. Of the ten seeds, just one reaches that: seed 0, on which we had based it. If you had chosen another seed, we would have told you that your good network was broken. Now the command asks for 0.77.

**A test that was too kind.** The description did say that the result tells us nothing about unknown areas, but nobody had measured it. And our first rivals were too weak to show how far simple rules get on this table.

## 8. Run it on your computer

You need [uv](https://docs.astral.sh/uv/), which brings Python along if you do not have it. [Download version 1.1.1](download), unpack it, and open a terminal in the folder `california-housing-regression`. Then:

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/download_california_housing.py
uv run --no-dev python -m california_housing_regression.train
uv run --no-dev python -m california_housing_regression.evaluate
uv run --no-dev python scripts/how_wrong.py
uv run --no-dev python scripts/new_places.py
```

The third command trains, and the fourth prints the results in dollars, the neighbourhoods at the limit, and the first two rivals. [`how_wrong.py`](codebox) prints the bands of Section 5. [`new_places.py`](codebox) trains ten networks for Sections 4 and 6. That took about six minutes on our laptop, which was busy with other work.

Is your network ours? Compare the line `rounded sha256` with this one:

```text
rounded sha256 8f70c3889adacc9ac64557907111ad41b332ef958bcd04baf23e429f72cb507b
```

If it differs, look at R² for the test. From about 0.77 up, your network is sound, too. The line `weights sha256` may differ, because it can change with the processor and the number of its threads. ([The MNIST project](nn-p01) tells how we found that out.)

Three things to try, without opening the code:

- **Another seed:** `--seed 3 --weights seed3.npz`, for training and for the two commands after it. Then leave out `--seed 3` when you test, and see how the program catches you.
- **Smaller squares:** `--side 0.1` for the last command. That is about ten kilometres. There, our network was ahead of these five rivals, by 3,147 dollars or more. That is one cut and one start. `--shift 0.5 0.5` shows the case of San Diego.
- **A short training:** Train with `--epochs 5 --weights short.npz`, and test with `--weights short.npz`. Does the network beat the line already?

We tried these commands on Windows 10. We have not tried them on Linux or on a Mac.

### How we tested it

The download includes 346 tests, and they run without a network connection. They compare the gradients with measured slopes. They change the values of the tested neighbourhoods and check that neither the scaling nor any prediction for them moves. And they hand the program damaged and dangerous files. They do not train the full network, and they cannot tell you whether *your* test is too kind.

## 9. What it does not do

- **It does not value your house.** It knows neighbourhoods, not houses, and the dollars are those of 1990.
- **It gives no range.** It says 230,000, and not "between 180,000 and 280,000". The bands of Section 5 are only a rough substitute.
- **It does not warn you about unknown places.** It answers for Nevada as readily as for Los Angeles, and Section 6 shows what that can lead to.
- **We cannot say that you need it.** One simpler rival was better in Section 4, and another was about as good in Section 6.
- **It is not tuned.** We chose the settings once and left them alone. Boosted trees are often better on tables like this one, but we have not measured that here.

The code is under the MIT licence, and the text and figures are under CC BY 4.0. The data was published by Kelley Pace and Ronald Barry in 1997, from the census of 1990.

## Case file: how deep is the water?

The company, its wells and all numbers in this case are invented.

A company drills wells for farms. Before each job, it must say how deep the water is, because the customer pays by the metre. Somebody has trained a network on 2,000 old wells. It predicts the depth from the position, the height above the sea, the type of rock and five other numbers. A fifth of the wells was held back at random. On these, the RMSE is 9 metres.

> **Case question 1.** "The wells are 60 metres deep on average, so that is 15 percent," says the owner. "Is that good?" What do you want to know first?
>
> - **A.** How far off you are if you simply take the mean of the nearest old wells.
> - **B.** How many parameters the network has.
> - **C.** Whether the error in the training was smaller still.

<details>
<summary>Check your answer</summary>

**A.** Any driller asks at the farm next door how deep the well there is. If this rule is off by 10 metres, the network has gained just one metre. If it is off by 25, the network knows something that the neighbours do not. C is worth knowing, because it shows whether the network has overfitted. But it does not say whether 9 metres are good. B says nothing about that at all.

</details>

> **Case question 2.** You look at the data. 140 of the 2,000 wells are exactly 120 metres deep. No well is deeper, and no other depth occurs more than six times. What do you think?
>
> - **A.** At 120 metres there is a layer of rock that holds water.
> - **B.** Somebody mistyped. These rows should be deleted.
> - **C.** 120 is probably not a measured depth. You ask how it got into the list.

<details>
<summary>Check your answer</summary>

**C.** The owner laughs. "That is as far as our old rig could drill. If there was no water by then, we gave up and wrote 120." So the number means "deeper than 120, if at all". The network has learned that there is water at 120 metres, where in truth nobody has found any. A sounds good, but a layer is not equally deep everywhere to the metre. B would delete the most important warning in the whole list.

</details>

> **Case question 3.** The next customer has a farm in a valley beyond the mountains. The company has never drilled there. Which error should the owner expect?
>
> - **A.** 9 metres. The network was tested on wells that it had not seen.
> - **B.** An error that you still have to measure, by holding back whole valleys.
> - **C.** 9 metres plus a tenth, to be on the safe side.

<details>
<summary>Check your answer</summary>

**B.** The 400 tested wells lay between others that the network knew. In the new valley, it knows none. How much worse it gets there, you can find out: hold back one valley after the other, and predict it from the rest. A is true, but it answers another question. C is a guess that looks like a calculation.

</details>

<details>
<summary>Close the case</summary>

With whole valleys held back, the network is off by 21 metres, a line with a few more columns by 22, and the nearest wells by 38. The owner now writes in the offer: "about 60 metres, but it may well be 80 or more". The rig finds water at 74. For the second farm in the valley, the owner does not ask the network at all, but walks over to the first one. "How deep did you have to go?" Then they add the new well to the list. The next prediction for this valley will have a neighbour.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Calling an error good or bad without having compared it with anything.
2. Comparing only with weak rivals.
3. Taking the RMSE for the typical error.
4. Correcting predictions with a table that is sorted by the truth.
5. Taking the largest value in the data for a measurement.
6. Testing among neighbours, and then using the network where there are none.
7. Trusting a network beyond the edge of what it has seen.

## Further reading

- Pace and Barry, "Sparse spatial autoregressions", *Statistics & Probability Letters* 33 (1997): where the data was first used. It is about how much neighbours tell you.
- scikit-learn, [Cross-validation iterators for grouped data](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data): how to hold back whole patients, places or months with a well-known library.
- Roberts and others, ["Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure"](https://doi.org/10.1111/ecog.02881) (2017): the same problem in ecology, with many examples.

## What to read next

- **[Post 34 - Sigmoid and binary cross-entropy](nn-034):** the third kind of output, for questions that are answered with yes or no.
- **[Project: fashion-mnist](nn-p03):** how a network can say how sure it is, which ours here cannot.
