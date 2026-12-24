# Project: mnist-from-scratch

> **TL;DR.** For most of this series, our classes have trained on 300 points in a spiral. In this project they meet 60,000 handwritten digits, and get 9,800 of 10,000 new ones right. The longer part of the work was to turn that number into one that a stranger can check, and there we had promised something that we had never tried. Then we move each digit by a few pixels, and learn how little the number says.

![A drawn digit 9 of 28 by 28 pixels on the left. An arrow leads through three boxes: a first layer from 784 values to 128 with 100,480 parameters, a second from 128 to 128 with 16,512, and an output layer from 128 to 10 with 1,290. On the right, ten bars for the digits 0 to 9, of which only the bar of the 9 is long.](diagrams/01-from-pixels-to-a-digit.svg)

*The whole network. The digit is one that we drew ourselves, and the bars are the network's real answer. (On a light page, we draw light pixels dark. In the data, the digit is light and the background is black.)*

<details>
<summary>In a hurry? The whole project in one minute</summary>

Reading the full page? Leave this closed, because it gives away the answers.

- **The classes of the series work on real data as they are.** Three dense layers with 118,282 parameters read 98.00 percent of the MNIST test digits correctly.
- **One run is one run.** Ten seeds gave 9,786 to 9,814 correct answers, and the hardest digit is not always the same.
- **A seed does not fix the last digit.** With the same seed, code and packages, another number of processor threads gives other weights. They differ in the 14th decimal place, and all 10,000 answers are the same.
- **A checksum knows only "equal" and "different".** So the program now also prints one over rounded weights, and that one agrees.
- **A limit needs a margin.** Our own check asked for 98.00 percent, which is exactly what one seed had reached.
- **A weights file can be a program.** The first version stored the weights as a pickle. Now they are plain numbers.
- **The digits have to be in the middle.** Move them by three pixels, and only 60 of 100 are still read correctly.

**Have ten minutes?** Read [Section 4](#4-one-seed-two-computers) for the surprise, [Section 6](#6-what-98-percent-does-not-say) for the limits, and [Section 7](#7-run-it-on-your-computer) to try it.

</details>

> **Before you start.** The project trains on your own computer, without a graphics card, in a few minutes. It fetches 11.6 MB of data once, and sends nothing.
>
> **Prerequisites:** [Post 32 - Mini-batching](nn-032) for the training loop, [Post 27 - Adam](nn-027) for the optimiser, and [Post 31 - Dropout](nn-031) for the layer that behaves differently in training and testing.
>
> **Safe to skip?** You can skip this page if you can say why two runs with the same seed may end with different weights, and why a network with 98 percent on MNIST may fail on a digit that you draw yourself.
>
> **After reading, you will be able to:**
>
> - Put the classes of this series together into a network that reads real handwritten digits.
> - Say what has to be fixed so that somebody else gets the same result, and how close "the same" can be.
> - Set a check on accuracy that catches a broken network and lets an honest rerun pass.
> - Name what a test score does not tell you, and measure one such gap yourself.

---

## 1. The question: does the jumper fit?

A knitting pattern says: size medium, four-millimetre needles, cast on 88 stitches for the front. You follow every line, and the finished jumper fits your nine-year-old cousin. The pattern was not wrong. It had left out how tightly its author knits.

A result in machine learning is a pattern, too. "98 percent on MNIST" tells you what somebody got. If you want to build on it, you need to know what you will get, and how far apart the two may be.

This project has two kinds of readers in mind. The first has followed the series up to mini-batches and asks whether these small classes are any good outside the spiral. The second has a network of their own and needs a fair opponent. The convolutional networks of [another series](cnn-012) are measured against exactly this one.

For both, the task is the same:

1. Take the classes of the series, and do not change their arithmetic.
2. Train them on real pictures, with a result worth mentioning.
3. Make the result one that a stranger can check with a few commands.

The third point sounds like tidying up. It took most of the time.

## 2. The network, put together

**MNIST** is a collection of 70,000 handwritten digits: 60,000 for training, and 10,000 for the test. Each is a grey picture of 28 × 28 pixels, white on black, with the digit in the middle. For our first layer, a picture is a row of 784 numbers between 0 and 1.

You know all the parts. There are three `Layer_Dense`, with 128, 128 and 10 neurons, ReLU after the first two, and softmax with cross-entropy at the end. Dropout switches off a tenth of the hidden neurons in training, and an L2 penalty holds the weights of the two hidden layers down. Adam does the steps, 469 in each of the 20 epochs.

Here is the heart of [`train.py`](codebox). It is the loop of [post 32](nn-032), with a class around the layers:

```python
order = np.random.permutation(n_samples)

for start in range(0, n_samples, batch_size):
    batch = order[start : start + batch_size]
    X_batch = X[batch]
    y_batch = y[batch]

    data_loss = network.forward(X_batch, y_batch, training=True)
    loss = data_loss + network.regularization_loss()
    network.backward(y_batch)

    optimizer.pre_update_params()
    for layer in network.dense_layers:
        optimizer.update_params(layer)
    optimizer.post_update_params()
```

(We left out the lines that count and print.) The classes stand in [`nn.py`](codebox), and [`model.py`](codebox) connects them.

After 20 epochs the network reads 9,800 of the 10,000 test pictures correctly. That is 98.00 percent, and 200 mistakes. So yes, the classes are good for something outside the spiral.

### Choices that you may wonder about

| We chose | We did not take | What that would have cost |
|---|---|---|
| the plain classes of the series | faster or more modern ones | nobody could compare the code with the posts |
| starting weights of 0.01 times random numbers | the better rule of [post 33](nn-033) | the result would have changed, and others already quote it |
| settings written into the code | an option for each of them | with twenty options, "the result of this project" means nothing any more |
| all 60,000 pictures for training | a part kept aside for validation | nothing, if you want to change a setting: then you *must* keep a part aside ([post 29](nn-029)) |

The second row is the uncomfortable one. We know a better start, and we do not use it. A yardstick may be old-fashioned, but it must not change its length.

## 3. How much is one run worth?

Our report lists the accuracy of each digit. The 1 is read best, with 99.1 percent, and the 9 worst, with 95.1. Of the 49 nines that went wrong, 18 were taken for a 4. If you have seen how people write a 4, you will nod.

> **Find the mistake.** Somebody reads the table and writes: "This network has a weakness for the digit 9. We should train it on additional nines." What is missing?

<details>
<summary>Show the mistake</summary>

**A second run.** The table comes from seed 0. We trained the same network from seed 1, and there the 2 was the hardest digit, and not the 9. Each row rests on only about 1,000 pictures, so a few dozen of them decide the order. It may be true that nines are hard for this network. One run cannot show it, so look at several first. And look at validation data, because a test set that tells you what to train on has helped to choose ([post 29](nn-029)).

</details>

The total is steadier than its parts. We trained the network from ten seeds:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Correct | 9,800 | 9,791 | 9,801 | 9,786 | 9,799 | 9,796 | 9,796 | 9,814 | 9,793 | 9,814 |
| Hardest digit | 9 | 2 | 9 | 8 | 4 | 4 | 5 | 8 | 4 | 9 |

The mean is 9,799, so our 98.00 percent was neither lucky nor unlucky. But look at the last row: five different digits take turns at being the hardest.

> **Tip.** For a test set of 10,000 pictures and an accuracy near 98 percent, chance alone moves the result by about 14 pictures up or down. The difference between two networks moves by about as much. If it is only a few dozen pictures, compare several seeds before you write that one is better.

## 4. One seed, two computers

Ten seeds, ten networks. But one seed should give one network, always. This is what a seed is for.

We went to some trouble for that. The seed is set once, and the first weights, the shuffles and the dropout masks draw from it in a fixed order. NumPy is pinned to one version, and the four data files are checked down to the last byte. Then we ran the training twice, in two fresh installations. All 118,282 weights came out the same, to the last bit. So we wrote into our manual that the result "repeats bit for bit".

> **Predict first.** Now the same training runs once more, on the same computer. Seed, code, data and NumPy version stay as they are. Only this time, NumPy shares the work among 4 threads (workers that compute side by side), and not among 12. What comes out?
>
> - **A.** The same weights. Threads divide the work, and they do not change the arithmetic.
> - **B.** Other weights, but the same answer to every one of the 10,000 test pictures.
> - **C.** Other weights and another accuracy, because small errors grow over 9,380 updates.

<details>
<summary>Check your prediction</summary>

**B.** A matrix product consists of long sums. With 12 threads, the library gives each thread a smaller share of the rows than with 4. In the last rows of a share, it computes in slightly different steps. On paper the steps do not matter. But a computer rounds after every addition, so the last binary digit of a sum may come out differently. A would be right for whole numbers. C sounds plausible, and our own notes said the same. But we had never measured it. At the end of the training, no weight differed by more than about 0.00000000000003.

</details>

Was this luck? We trained with seed 0 again: with 1, 4, 6, 8 and 12 threads, and twice with NumPy told to calculate as on an older processor. The seven runs ended with six different sets of weights. And all seven networks gave the same 10,000 answers, with the same 200 mistakes.

![A chart over a scale of correct test pictures. In the upper row, the dots of seven runs with seed 0 on different settings of the computer all stand at 9,800. In the lower row, the dots of ten seeds are spread from 9,786 to 9,814.](diagrams/02-what-moves-the-result.svg)

*Seven ways to compute the same seed, and ten different seeds.*

So the network was sound, and our promise was not. Our tool for checking it was too strict as well. To compare networks, the program prints a **fingerprint**, a checksum of all the weights. Here it is, from [`model.py`](codebox), with a second one that we added:

```python
def _digest(arrays: Iterable[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()

# two methods of the network
def fingerprint(self) -> str:
    return _digest(self.weights().values())

def rounded_fingerprint(self) -> str:
    return _digest(np.round(a, ROUNDED_DECIMALS) + 0.0 for a in self.weights().values())
```

`_digest` makes one checksum out of all the arrays. If a single bit changes in a single weight, `fingerprint` is completely different. That is right for a file that you download, and too strict for numbers that have been rounded billions of times. So `rounded_fingerprint` first rounds each weight to 8 decimal places. (The `+ 0.0` turns −0.0 into 0.0. The two are equal, but their bytes are not.) All seven runs agree on this one, and another seed gives another one. It could still fail by bad luck, if a weight lies so close to a rounding border that a tiny difference pushes it across.

> **Watch out.** "It is reproducible, I have tried it twice" usually means: twice on the same computer. That is the easiest test there is. Try another one, or at least another number of threads.

Does this hold for every network? No. Ours calculates with 64 bits, and it is small and tame. With 32 bits, or in a training that jumps about, such differences may well grow. We have not tried that here. We have not tried a second computer either, because all seven runs were made on one laptop. But you now know how to find out.

## 5. What was wrong with it before

The threads were our latest discovery, but not our first. When we went through the old version of this project, three more things had to go.

**The numbers came from nowhere.** The old description promised "roughly 97 percent". It called 8 and 5 the hardest digits, and showed a sample output with a test loss of 0.0892. The documented run gives 98.00 percent, the 9 as the hardest digit, and 0.0628. Nobody had lied. Somebody had written the text at another time than the code, and no command connected the two. Now the accuracy, the loss and the table of digits stand in our report beside the command that prints them.

**The data came from wherever.** The old program fetched the digits while it was training, either through another library or from a server, and used what arrived. Now a separate command fetches them. [`data.py`](codebox) knows the size and the checksum of each file, and refuses everything else.

**The weights could do things.**

> **Find the mistake.** The old version stored the weights with Python's `pickle`. A colleague says: "Weights are just numbers. If somebody sends me a bad file, my network reads digits badly, and I notice that. What else could happen?"

<details>
<summary>Show the mistake</summary>

**A pickle is a list of instructions, and loading it carries them out.** They may build an array of numbers. They may just as well delete your files, before your program has seen a single weight. So the harm is done when the file is opened, and not when the network is used. We now store six plain arrays. The loader accepts no pickles inside them, and before it reads the numbers, it checks that names, types and shapes fit this network.

</details>

### A check that can fail

The test command has an option that makes it fail below a given accuracy. This is how it stood in our manual:

```bash
uv run --no-dev python -m mnist_from_scratch.evaluate --min-accuracy 0.98
```

This is useful, because a script can notice when a change has broken the network.

> **Predict first.** Our documented run gets exactly 9,800 of 10,000. Is 0.98 a good limit?
>
> - **A.** No. It sits on the result of a single seed, so a sound network from another seed can fail.
> - **B.** Yes. The project promises 98 percent, so whoever gets less has done something wrong.
> - **C.** No. It is too low, and with 0.99 the network would have to improve.

<details>
<summary>Check your prediction</summary>

**A.** Six of the ten seeds in [Section 3](#3-how-much-is-one-run-worth) end below 9,800, and nothing is wrong with those networks. An alarm that rings for healthy networks is soon switched off, and then it no longer rings for the sick ones either. So the limit is now 0.975, with room for the next seed. B takes one run for a law. And C sets a goal, which is another thing than a check.

</details>

## 6. What 98 percent does not say

All 10,000 test pictures were prepared in the same way as the training pictures. The digit is scaled to one size, and its centre of mass lies in the middle of the picture. Your own digit on a piece of paper does not know about that.

So we did something simple. We took the test digits and moved each of them a little: one pixel to the right, to the left, up and down, then two pixels, and so on up to six. After one or two pixels, a person would hardly notice.

> **Predict first.** The network reads 98 of 100 digits. How many does it still read if every digit is moved by three pixels, about a tenth of the picture?
>
> - **A.** About 97. It is still the same digit.
> - **B.** About 85. The digits near the edge suffer.
> - **C.** About 60.

<details>
<summary>Check your prediction</summary>

**C.** On average over the four directions, 60 of 100 are left. After one pixel it is 96, after two 84, and after four only 36. For a dense layer, a picture is a row of 784 separate numbers, and each has a weight of its own. If the digit moves, its strokes land on weights that were trained for other strokes. Nothing in the network knows that two neighbouring pixels are neighbours. At three pixels, nine of ten digits still lie completely in the picture, so the edge that B blames explains little.

</details>

![A line chart. The share of digits read correctly falls from 98 percent without a shift to 96, 84, 60, 36, 21 and 14 percent at one to six pixels. Below the line, the same drawn 9 is shown moved to the left by 0, 2, 3 and 4 pixels. The network reads 9, 9, 9 and 8, and at 3 pixels it is only 40 percent sure.](diagrams/03-how-far-may-a-digit-move.svg)

*Above, all 10,000 test digits. Below, one of our own, drawn as in the first figure.*

This is no fault in the code. It is what this kind of network can do, and the reason why the next series begins with a different kind of layer: [why pictures need convolutions](cnn-001).

> **Predict first.** A friend writes ten digits with a black pen on white paper, scales the photos to 28 × 28 pixels, and tries them. Not even one of the ten is right. "Worse than guessing," says the friend. What do you look at first?
>
> - **A.** The weights file. It must be broken.
> - **B.** Whether each digit lies exactly in the middle.
> - **C.** Which is the larger number in the picture, the paper or the ink.

<details>
<summary>Check your prediction</summary>

**C.** The pictures are the wrong way round. In MNIST the digit is light and the paper is dark, so paper is 0 and ink is close to 1. On the photo it is the other way. We turned all 10,000 test pictures into black on white, and the same good weights read 4 of 100 correctly. Guessing would give 10. A is easy to rule out: the same file still reads the test digits. B does harm, too, but digits that are three pixels off are still read in 60 of 100 cases, and not in none. The network did not hesitate, either: it was 79 percent sure on average. It has no way to say that it has never seen anything like this.

</details>

So for digits of your own, a good network is the smaller half of the work. The larger half is to cut, scale, centre and turn the picture as the training pictures were. If you want to see that done, look at the project [field-reader](cnn-p01) of the next series, which reads whole numbers from scanned forms.

## 7. Run it on your computer

You need [uv](https://docs.astral.sh/uv/), which brings Python along if you do not have it. [Download version 1.1.1](download), unpack it, and open a terminal in the folder `mnist-from-scratch`. Then:

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/download_mnist.py
uv run --no-dev python -m mnist_from_scratch.train
uv run --no-dev python -m mnist_from_scratch.evaluate
```

The second command fetches the digits, the third trains, and the last one prints the report. On our laptop, training took between one and a half and eight minutes, depending on what else was running. It ends like this:

```text
wrote weights to mnist_weights.npz
weights sha256 a38647f981b44e6b77d52938a2664af031836569e852cb1d0471a6a7a7dc47e5
rounded sha256 eed8c6827cd74ab5c748de72db2254553f19cbe8c2ac8981fedd6708dbb20db9
```

Compare the last two lines with yours:

| You get | It means |
|---|---|
| both lines the same | our network, bit for bit |
| only the rounded line the same | our network; your computer rounds in other places |
| neither, but 97.5 percent or more in the report | a sound network; you changed an option, your computer rounds more differently than any that we tried, or a weight has just crossed a rounding border |
| less than 97.5 percent after 20 epochs | something is different that should not be; compare the printed settings with ours |
| `error:` and a sentence | the command did not finish, and the sentence says what to do |

> **Watch out.** Without `--weights`, every training writes to `mnist_weights.npz` and replaces what was there, without asking. So give each experiment a name of its own. Otherwise the documented network is gone, and you have to train it again.

Now make it yours. Three things you can try without opening the code:

- **Another seed:** `--seed 7 --weights seed7.npz`. Do your hardest digits agree with ours?
- **Another batch size:** `--batch-size 32 --weights batch32.npz`. Think first: how many updates will that be, and will an epoch take longer?
- **Your own network against ours:** train it on the same 60,000 pictures, test it once on the same 10,000, and compare several seeds of yours with the table in [Section 3](#3-how-much-is-one-run-worth).

To see the moved digits of [Section 6](#6-what-98-percent-does-not-say) with your own network, run this:

```bash
uv run --no-dev python scripts/moved_digits.py --weights seed7.npz
```

> **Tip.** Want to change a setting and keep the better version? Then the test pictures are not yours to look at while you choose. Take the last 10,000 training pictures as validation data, as in [post 29](nn-029), and open the test set once, at the very end.

We tried these commands on Windows 10. We have not tried them on Linux or on a Mac.

### How we tested it

The download includes 228 tests, and they run without a network connection. They compare the backward pass of every class with measured slopes, replay a tiny training that was recorded before the code was rebuilt, and hand the loader damaged, wrong and dangerous files. They do not train the full network. They could not have found the matter with the threads either, because we always ran them with the same number.

## 8. What it does not do

- **It does not read your handwriting.** It reads the MNIST files. There is no command that takes a picture of yours, and the preparation is missing too.
- **It never says "I do not know".** Every picture gets one of ten answers, a photo of your cat included.
- **It is not the best network for MNIST.** A small convolutional network of the next series, with fewer than half the parameters, makes 128 mistakes where this one makes 200 ([post 12 there](cnn-012)).
- **It cannot continue a training.** The file holds the weights, but not the memory of Adam. Every run starts at the beginning.
- **It is no library.** The classes are written to be read.

The code is under the MIT licence, and the text and figures are under CC BY 4.0. The MNIST pictures are not in the download. They belong to Yann LeCun, Corinna Cortes and Christopher J. C. Burges, and are under CC BY-SA 3.0.

## Case file: the golden abacus

The school and its competition are invented. The numbers of our own network are those of this page.

A school holds a competition. Whose network, written without a framework, reads digits best? The prize is a golden abacus and a night at an observatory. Every team trains on the 60,000 pictures and hands in its weights and one number, the test accuracy. You are the jury, and there are three envelopes on your desk.

- **Team Heron:** "98.06 percent. That beats the well-known 98.00 from axonn.in."
- **Team Walnut:** "98.41 percent. We trained 60 versions, tested each of them, and hand in the best."
- **Team Lighthouse:** "98.29 percent on average over ten seeds, the lowest 98.18. We chose our settings on 10,000 training pictures that we had kept aside."

> **Case question 1.** Team Heron asks for a certificate that says "better than axonn.in". What do you write?
>
> - **A.** The certificate. 98.06 is more than 98.00.
> - **B.** No certificate yet. Six pictures in 10,000 are less than another seed can change.
> - **C.** No certificate, because a school team cannot beat a published result.

<details>
<summary>Check your answer</summary>

**B.** 98.06 percent are 9,806 pictures, six more than ours. Our own seeds lie further apart than that, and we did not improve anything between them. Ask Team Heron for several seeds, and compare them with several of ours. C is no argument at all: the result has to be judged, and not the people.

</details>

> **Case question 2.** Team Walnut has the highest number. Why do you still hesitate?
>
> - **A.** 60 versions are too few to find a really good one.
> - **B.** Their best version must have been trained on the test pictures.
> - **C.** They used the test pictures to choose, so the number of the winner is partly luck.

<details>
<summary>Check your answer</summary>

**C.** Suppose all 60 versions were equally good. Their numbers would still scatter, like those of our ten seeds, and the highest would look like progress. This is the paper plane of [post 29](nn-029): the longest of many throws says little about the next one. B goes too far. Nothing in the envelope says that they trained on the test pictures, and choosing by them is enough to spoil the number. To be fair to the team, let their network read digits that no one has seen yet.

</details>

> **Case question 3.** You repeat Team Lighthouse's training on the school's computer, with their code, their data and their first seed. The fingerprint is not the one that they handed in. The deputy head suspects cheating. What do you look at next?
>
> - **A.** Nothing more. The same seed must give the same fingerprint, so the weights are not from this training.
> - **B.** Their weights and yours, side by side: how large is the largest difference, and how many answers change?
> - **C.** Only the accuracy. If it is about the same, the weights come from this training.

<details>
<summary>Check your answer</summary>

**B.** The fingerprint only says that at least one bit is different. If the largest difference is in the 14th decimal place and no answer changes, the school's computer rounds in other places, and that is all. If the weights have nothing in common, something in the two trainings was different. Compare settings and versions before anybody says "cheating". A is the mistake that our own manual invited. C lets too much through: two different seeds have nearly the same accuracy, and completely different weights.

</details>

<details>
<summary>Close the case</summary>

You ask 20 teachers to write 50 digits each, and prepare them like the MNIST pictures. Nobody has seen these 1,000 digits. Team Lighthouse reads 962 of them correctly, Team Heron 949 and Team Walnut 951. You know by now that a few pictures prove nothing. But only Team Lighthouse had chosen without the test pictures and shown several seeds. Their weights and yours differ in the 14th decimal place, and no answer changes. So the abacus goes to them. All three lost points compared with the test set, and at the observatory that night they talked about nothing else.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Reading a weakness out of one run, and repairing it.
2. Calling a result reproducible after two runs on one computer.
3. Setting a limit exactly at your own best result.
4. Copying a number into a description by hand, where no command can check it.
5. Opening a weights file that may contain instructions.
6. Trying your own pictures without preparing them like the training pictures.
7. Choosing the best of many versions by the test set, and reporting that number.

## Further reading

- LeCun, Bottou, Bengio and Haffner, ["Gradient-based learning applied to document recognition"](https://doi.org/10.1109/5.726791) (1998): the paper that introduced MNIST. Section III tells how the digits were scaled and centred, and compares many methods.
- Goldberg, ["What every computer scientist should know about floating-point arithmetic"](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html) (1991): why the order of a sum matters. The first pages are enough for this project.
- NumPy, ["numpy.load"](https://numpy.org/doc/stable/reference/generated/numpy.load.html): the warning about pickled arrays, and the option that refuses them.

## What to read next

- **[Post 33 - Weight initialisation](nn-033):** the better start that this project does not use.
- **[Why CNNs: the limits of dense layers on images](cnn-001):** the first post of the next series, which begins where Section 6 ends.
