# Project: fashion-mnist

> **TL;DR.** We take the network that reads handwritten digits, change nothing in it, and show it clothes instead. Beside each answer, it also says how sure it is. In this project we find out what that is worth: when you may believe it, how to decide which pictures a person should look at, and for which pictures its word counts for nothing.

![Three test pictures with the network's answers. A pair of trousers: "Trouser", 100.0 percent sure, right. A pullover: "Coat", 37.3 percent sure, wrong. A bag in the shape of a llama: "Sandal", 99.7 percent sure, wrong.](diagrams/01-three-answers.svg)

*Three real test pictures. The first answer deserves its confidence, the second at least admits its doubt, and then there is the llama.*

<details>
<summary>In a hurry? The whole project in one minute</summary>

Reading the full page? Leave this closed, because it gives away the answers.

- **Same network, harder pictures.** On digits it makes 200 mistakes in 10,000, and on clothes 1,288.
- **Two seeds, two opinions.** Ten networks that differ only in their seed get 8,700 to 8,831 right, and any two of them disagree on hundreds of pictures.
- **Agreement is no proof.** On 442 pictures, all ten give the same answer, and it is wrong.
- **On test pictures, the confidence keeps its word, more or less.** Of the answers with about 75 percent, 70 percent are right.
- **So you can hand over the doubtful ones.** Keep the answers with 90 percent or more, and the network does two thirds of the work with 98.3 percent right.
- **Your costs decide where to draw the line.** If a mistake costs ten looks, the line is at 0.9.
- **It cannot tell that a picture is strange.** Swap light and dark, and the network is 98 percent sure and 9 percent right.

**Have ten minutes?** Read [Section 4](#4-when-it-says-75-percent) and [Section 5](#5-where-to-draw-the-line) for the useful part, and [Section 6](#6-pictures-from-somewhere-else) for the warning.

</details>

> **Before you start.** The project trains on your own computer, without a graphics card, in a few minutes. It fetches 30.9 MB of data once, and sends nothing.
>
> **Prerequisites:** [Post 06 - Activation functions: ReLU and Softmax](nn-006) for the ten probabilities, [Post 28 - Generalisation and testing](nn-028) for what a test set is, [Post 32 - Mini-batching](nn-032) for the training, and the project [mnist-from-scratch](nn-p01), whose network we borrow.
>
> **Safe to skip?** You can skip this page if you can choose a confidence limit from the cost of a mistake, and say for which pictures such a limit works.
>
> **After reading, you will be able to:**
>
> - Check whether a network that says "90 percent" is right in 90 of 100 cases.
> - Choose which answers to accept and which to hand to a person, from what each of them costs.
> - Explain why ten networks that agree can all be wrong.
> - Recognise the situations in which a high confidence means nothing.

---

## 1. The question: whom do you ask the way?

You are lost in a strange town and ask two people for the station. The first one says: "Left, and then the second right." The second one says: "Left, I am sure of that. After that I think it is the second right, but better ask again at the church."

Who is the better guide? They have told you the same. But the second one has also told you which part to trust, and where to ask again.

A classifier can be the first kind of guide or the second. Softmax gives ten probabilities, and so far we have mostly used the place of the largest one. The number itself says how sure the network is. If we can believe it, the network becomes far more useful, because it can do the easy pictures alone and leave the rest to us.

If we can believe it. That is what we test here.

## 2. The same network, other pictures

**Fashion-MNIST** was made as a harder twin of MNIST: 60,000 pictures for training and 10,000 for the test, 28 × 28 grey pixels, ten classes. But they are clothes: T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag and ankle boot. In the test set there are 1,000 of each.

We changed nothing else. The three dense layers with their 118,282 parameters, dropout, L2, Adam, 20 epochs and even seed 0 are those of [the MNIST project](nn-p01).

> **Predict first.** On digits, this network makes 200 mistakes in 10,000 pictures. How many does it make on clothes?
>
> - **A.** About 200. The pictures have the same size, and the network is the same.
> - **B.** About 400.
> - **C.** About 1,300.

<details>
<summary>Check your prediction</summary>

**C.** It makes 1,288, so 87.12 percent are right. The size of a picture says little about how hard it is. A 3 and a 7 differ in their whole shape. A shirt and a coat may have the same outline, and differ in a collar or a row of buttons, for which 28 × 28 pixels leave little room. Of the 1,288 mistakes, 816 happen among T-shirt/top, pullover, coat and shirt.

</details>

Which class is taken for which is a story of its own. The next series tells it [with this very run](cnn-013), and compares it with a convolutional network. Here we ask something else. 1,288 of the answers are wrong: can we find out which, without knowing the labels?

## 3. Ask ten networks?

A first idea: ask several, as you would in the strange town. We trained the network ten times and changed only the seed.

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Correct | 8,712 | 8,831 | 8,764 | 8,820 | 8,741 | 8,795 | 8,808 | 8,810 | 8,700 | 8,788 |
| Shirts found, of 1,000 | 752 | 698 | 677 | 667 | 649 | 697 | 609 | 656 | 779 | 642 |

The totals look similar. Below them, there is more movement. One network finds 779 of the 1,000 shirts, and another 609. And if you take any two of the ten, they give different answers to between 469 and 892 pictures. Where they disagree, at least one of them is wrong. That is useful to know.

> **Find the mistake.** A colleague turns this around: "Then the rest is easy. If all ten networks give the same answer, ten out of ten, it must be right."

<details>
<summary>Show the mistake</summary>

**The ten are not independent witnesses.** They have the same layers, and have seen the same 60,000 pictures. So they can share the same blind spot. All ten agree on 8,343 pictures, and on 442 of these they are wrong together. The llama is among them: all ten call it a sandal, and none is less than 98 percent sure. Agreement makes an answer more likely, but it is no proof.

</details>

Besides, training ten networks takes ten times as long, and so does every answer. Can one network tell us by itself?

## 4. When it says 75 percent

By the **confidence** of an answer we mean the largest of the ten probabilities. We take the network with seed 0 again and sort its 10,000 answers by it. Then we look at one group at a time and count how many are right.

> **Predict first.** Take the 741 answers with a confidence between 0.7 and 0.8. On average, the network is 75 percent sure of them. How many of them are right?
>
> - **A.** About half. A network is always too sure of itself.
> - **B.** About 70 percent.
> - **C.** Nearly all. The answer has by far the largest probability, after all.

<details>
<summary>Check your prediction</summary>

**B.** 69.9 percent are right, when 75.2 would have kept the promise exactly. So the network is a little too sure of itself, but only a little. C confuses the best answer with a certain one: a probability of 0.75 leaves 0.25 for the nine others. And A is true for some networks, but one has to measure it.

</details>

![A chart of seven groups of test pictures. Horizontally: how sure the network is on average, from 43 to nearly 100 percent. Vertically: how many are right, from 40 to nearly 100 percent. All seven points lie on or a little below the diagonal.](diagrams/02-says-and-is.svg)

*All seven groups. Below the dashed line, the network is too sure of itself.*

A network whose confidence fits its results in this way is called **well calibrated**. Ours is close to it. So are the other nine, although some of them are a little too careful in some groups, and one is nearly 8 points too sure in one group. Is this always so? No. A well-known paper from 2017 found that the large networks of its time were often much too sure (you find it under [Further reading](#further-reading)). So never assume it. The check is cheap: you need pictures with known labels which the network was not trained on, and a few lines of code. Here they are, from [`how_sure.py`](codebox):

```python
for low, high in zip(EDGES, (*EDGES[1:], np.inf), strict=True):
    inside = (sure >= low) & (sure < high)
    if inside.any():
        rows.append(
            (low, int(inside.sum()), float(sure[inside].mean()), float(right[inside].mean()))
        )
```

`sure` holds the 10,000 confidences, `right` says for each answer whether it is correct, and `EDGES` are the borders of the groups.

> **Watch out.** 75 percent is a statement about many answers together. For the one garment in your hand, it does not say what is wrong or why. It says: with a hundred like this, expect about 25 mistakes. (From this network, as we have just seen, rather 30.)

## 5. Where to draw the line

Now we can use it. We choose a **limit**. If the confidence reaches it, the network's answer counts. Below it, the picture goes to a person. This is what comes out for the 10,000 test pictures:

| Limit | The network answers | Wrong among them | Right | To a person |
|---:|---:|---:|---:|---:|
| none | 10,000 | 1,288 | 87.1 % | 0 |
| 0.70 | 8,334 | 496 | 94.0 % | 1,666 |
| 0.80 | 7,593 | 273 | 96.4 % | 2,407 |
| 0.90 | 6,580 | 111 | 98.3 % | 3,420 |
| 0.95 | 5,774 | 63 | 98.9 % | 4,226 |
| 0.99 | 4,184 | 11 | 99.7 % | 5,816 |

The network has not become any better. It only keeps quiet more often. But that is a great help: with a limit of 0.90, it does two thirds of the work, and of its answers only 1 in 60 is wrong instead of 1 in 8.

Which limit is the right one? No table can tell you, because it depends on what a mistake costs.

> **Predict first.** A second-hand shop sorts its stock with this network. If a person looks at a garment, that takes a minute. If a garment lands on the wrong shelf, it costs ten minutes later on. Which limit is best?
>
> - **A.** 0.9. That is strict, but not as strict as possible.
> - **B.** 0.99. Mistakes are expensive, so there should be as few as possible.
> - **C.** 0.5. From there on, the answer is more likely right than wrong.

<details>
<summary>Check your prediction</summary>

**A.** Look at a single garment. If the network is 90 percent sure, a mistake has a chance of 1 in 10 and costs ten minutes, so on average this answer costs one minute. That is what the person costs, too. Above 0.9 the network is cheaper, and below it the person is. The table agrees: with 0.90, the total is 111 × 10 + 3,420 = 4,530 minutes. With 0.99 it is 5,926, because the person now checks thousands of garments that were fine. With 0.5 it is more than 10,000, and then the shop could do without the network altogether.

</details>

The rule behind it is short. If a mistake costs $c$ times as much as a look, draw the line at $1 - 1/c$. This works only as well as the confidence keeps its word, which is why Section 4 came first. And it assumes that the person is right, and that every mistake costs the same.

> **Good to know.** Is the person right? The GitHub page of Fashion-MNIST lists a test, sent in by somebody else and not checked by the makers. On 1,000 of these pictures, three people without special knowledge looked at each, and the majority was right in 83.5 percent. That is less than our network. So do not show the person the tiny picture. Let them take the garment in their hands.

## 6. Pictures from somewhere else

So far, all pictures came from the same collection. Now the shop has a new camera, and it stores its pictures the other way round: what was light is dark, and what was dark is light. The shapes are all still there. Nobody has told the network. With digits, you may remember, this ruined the answers, but our network was only 79 percent sure on average. A limit of 0.9 would have stopped 59 of 100.

> **Predict first.** What happens to the swapped pictures, if the limit stays at 0.9?
>
> - **A.** The network has never seen anything like this, so it becomes unsure, and nearly everything goes to a person.
> - **B.** The network is as sure as before or even surer, and nearly always wrong.
> - **C.** Not much. The outlines are the same, and it goes by the outlines.

<details>
<summary>Check your prediction</summary>

**B.** On average it is 98 percent sure, and right in 9 of 100 cases. For 95 of 100 pictures the confidence reaches the limit, so hardly anything goes to a person. It calls 9,926 of the 10,000 pictures "Bag". A is what we would wish for. But "none of these" is not among the ten answers. Softmax could still give 10 percent to each, only nothing in the training has taught the network to do that for a strange picture. C describes how you would look at it. The network does not know outlines, only 784 numbers, and all of them have changed.

</details>

![Three rows with two bars each. Test pictures as they are: 88 percent sure, 87 percent right. Upside down: 74 percent sure, 20 percent right. Light and dark swapped: 98 percent sure, 9 percent right.](diagrams/03-sure-and-wrong.svg)

*The same 10,000 pictures, shown in three ways. Only in the first row do the two bars belong together. (On a light page, we draw light pixels dark. In the data, the clothes are light and the background is black.)*

We also gave it 1,000 pictures of pure noise, in which every pixel is a random number. All 1,000 are bags, it says, and it is 96 percent sure on average. How bad it gets depends on the seed. Of the swapped pictures, between 73 and 97 of 100 reach the limit in our ten networks. But no network gets even 10 of 100 right.

So the confidence answers a narrower question than we would like. It does not say "I know what this is". It says "*if* this is a picture like those I was trained on, then I am this sure". Whether the *if* holds, you have to find out in another way:

- **Look at the pictures themselves.** For the swap, the average brightness is enough: 0.29 in the test set, and 0.71 afterwards. It would not notice pictures that are upside down.
- **Watch the answers.** One tenth of the test pictures are bags. If it is suddenly 99 percent, something has happened.
- **Keep checking a few of the sure ones.** Let a person look at a small random part of the answers above the limit, too. Without it, you see only the doubts, and never the sure mistakes.

> **Tip.** The third point is the one that is most often forgotten, and it finds problems of which nobody has thought. Fifty pictures a week are enough to notice a disaster.

## 7. What was wrong with it before

This project is older than this page, and not everything in it was as it should be.

**A table without a run.** The old description listed an accuracy for each class: shirts were the hardest, with 71.0 percent, and two kinds of mistake happened "100 times" each. No run had ever produced these numbers. In the documented run, shirts have 75.2 percent, pullovers are the hardest, and the most frequent mistake happens 185 times. Now the numbers of our report come from commands that you can run yourself.

**A check that would have failed good networks.** Our own test command asked for 87.12 percent, exactly the result of seed 0. Of the ten seeds, only seed 8 lies below it. We were lucky that our own seed is nearly the worst, and a limit should not rest on luck. Now it is 86 percent.

**A file that could bring down the program.** The weights are stored as plain numbers, so loading them cannot run foreign code. But reviewers built files that stopped the loader with a page of error text. One such file still worked after our first repair. Another was small, but took 600 MB of memory. Now these files are refused in one sentence.

> **Tip.** Does your program open files from other people? Then do not rely on a list of the errors that reading may raise. We did, and an empty pair of brackets in a file raised one that was not on it. Count every failure to read as "this file is no good".

## 8. Run it on your computer

You need [uv](https://docs.astral.sh/uv/), which brings Python along if you do not have it. [Download version 1.1.1](download), unpack it, and open a terminal in the folder `fashion-mnist`. Then:

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/download_fashion_mnist.py
uv run --no-dev python -m fashion_mnist.train
uv run --no-dev python -m fashion_mnist.evaluate
uv run --no-dev python scripts/how_sure.py
```

The third command trains, which took between one and a half and five minutes on our laptop, which was busy with other work. The fourth prints the accuracy of each class and the full table of mistakes. The last one prints the three tables on which Sections 4 to 6 are built.

Is your network ours? Compare the line `rounded sha256` with this one:

```text
rounded sha256 9efa2fda1eca1c6e105b886bffe3692cc83e01e8aa17a09d201d6e9241415f69
```

The line `weights sha256` may differ, because it changes with the number of processor threads. ([The MNIST project](nn-p01) tells how we found that out.) Here we trained seed 0 with 1, 4 and 12 threads, and all 10,000 answers stayed the same.

Three things to try, without opening the code:

- **Another seed:** `--seed 7 --weights seed7.npz` when you train, and `--weights seed7.npz` for the other two commands. Does your network keep its word, too?
- **A short training:** `--epochs 2 --weights short.npz`. Think first: will this network be too sure, or not sure enough?
- **Your own costs:** Take a task you know. What does a look cost, and what does a mistake? Work out the limit, and look up the nearest row in the table.

We tried these commands on Windows 10. We have not tried them on Linux or on a Mac.

### How we tested it

The download includes 235 tests, and they run without a network connection. They compare the backward pass of every class with measured slopes, check the counting in the confidence tables, and hand the loader damaged and dangerous files. They do not train the full network, and they cannot tell you whether the confidence fits *your* pictures.

## 9. What it does not do

- **It does not sort your wardrobe.** It reads the files of Fashion-MNIST, and there is no command that takes a photo.
- **It does not hold anything back by itself.** The program shows what a limit would do. Using one is up to you.
- **It does not notice strange pictures.** See Section 6.
- **It is not a good classifier for clothes.** The settings were chosen for digits and left alone, so that the comparison is fair.

The code is under the MIT licence, and the text and figures are under CC BY 4.0. The pictures in the figures are from Fashion-MNIST by Zalando SE, under the MIT licence.

## Case file: twelve thousand costumes

The opera house and its costumes are invented. The numbers of our own network are those of this page.

An opera house moves, and 12,000 costumes need a new place. A volunteer has photographed all of them, scaled the photos to 28 × 28 grey pixels, and wants our network to say on which rail each belongs. If the wardrobe mistress looks at a costume herself, she needs one minute. If one hangs on the wrong rail, finding it again takes twenty.

> **Case question 1.** Which limit do you suggest to begin with?
>
> - **A.** 0.90, because that was best for the shop.
> - **B.** 0.95, because a mistake costs twice as much as in the shop.
> - **C.** 0.99, because twenty minutes are a lot.

<details>
<summary>Check your answer</summary>

**B.** A mistake costs twenty looks, and 1 − 1/20 is 0.95. A took the number from the shop, and not the rule. C forgets the other side: with such a high limit, she looks at many costumes that were right. (On our test pictures: 63 × 20 + 4,226 = 5,486 minutes with 0.95, and 6,036 with 0.99.)

</details>

> **Case question 2.** The first 1,000 photos have gone through. The volunteer is delighted: "On your test pictures, the network answered 58 of 100. With us it is 94 of 100!" What do you say?
>
> - **A.** "Wonderful. Costumes are easier than everyday clothes."
> - **B.** "Then we should lower the limit, and it will do the rest as well."
> - **C.** "Stop. Before we hang up anything, let us look at the photos and at the answers."

<details>
<summary>Check your answer</summary>

**C.** A network that is suddenly much surer than on its test set is an alarm, and not a success. You look, and the answers are nearly all "Bag". The volunteer had photographed the costumes against a white wall. In the training pictures the background is black, and nobody had swapped light and dark. A may be true, but then the answers would look different. B makes an unknown problem larger.

</details>

> **Case question 3.** The photos are corrected. Now the network answers 55 of 100, and the rails look sensible. To be safe, the mistress checks 100 of the sure answers, picked at random. 71 are right. On our test pictures it was 99. What next?
>
> - **A.** Measure again on the opera's own photos: label a few hundred, see how confidence and truth fit there, and train on some of them if necessary.
> - **B.** Raise the limit to 0.99. Then only the good answers remain.
> - **C.** Train again from another seed. Seeds make a great difference.

<details>
<summary>Check your answer</summary>

**A.** A doublet is no pullover, and a crinoline is no dress from a catalogue. For such pictures, the confidence never promised anything, so it has to be checked anew where it is used. B trusts the number that has just failed: nobody knows how many mistakes lie above 0.99 here. C changes the network, but not what it has seen. All ten of ours learned from the same catalogue.

</details>

<details>
<summary>Close the case</summary>

The mistress labels 600 photos in two days. You train on 400 of them, often enough that they count beside 60,000 others, and use the other 200 to compare confidence and truth again. This time they fit. Now 0.95 means something for costumes, too, and the network does a third of the work. She goes on checking a few of its sure answers every day. "Only a third?" asks the volunteer. "A third that I need not check," says the mistress, and hangs up the llama. It is from a children's opera, and it is not a bag.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Using the largest probability as an answer, and throwing away how large it is.
2. Believing the confidence without having compared it with the truth.
3. Taking agreement between networks that learned from the same data for proof.
4. Choosing a limit because it sounds good, and not from the costs.
5. Being pleased when the network is suddenly much surer than before.
6. Checking only the doubtful answers, and never the sure ones.

## Further reading

- Xiao, Rasul and Vollgraf, ["Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms"](https://arxiv.org/abs/1708.07747) (2017): how the pictures were made, and why MNIST had become too easy.
- Guo, Pleiss, Sun and Weinberger, ["On calibration of modern neural networks"](https://arxiv.org/abs/1706.04599) (2017): networks that are too sure of themselves, and a simple repair with a single number.
- Zalando Research, [Fashion-MNIST on GitHub](https://github.com/zalandoresearch/fashion-mnist): the data, many results to compare with, and the test with people.

## What to read next

- **[Training the same model on Fashion-MNIST](cnn-013):** the same pictures with a convolutional network, and what happens to the shirts.
- **[Project: field-reader](cnn-p01):** a program that puts this idea to work. It reads whole numbers from forms, and leaves the doubtful ones to a person.
