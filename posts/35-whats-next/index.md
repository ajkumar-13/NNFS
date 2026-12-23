# 35 - What to read after this series

> **TL;DR.** Convolution, transformer, diffusion: the names that wait after this series sound like new subjects. In this last post we ask of each one what it adds to the classes that you already have. Then you choose one.

![Three columns of cards. New layer types: convolutional layers, recurrent layers, and attention and transformers, each with what it adds, its paper and a from-scratch tutorial. New training infrastructure: normalisation, residual connections, learning-rate schedules, mixed precision and distributed training. New problem framings: self-supervised learning, transfer learning, reinforcement learning and diffusion models, closed by a note that the networks, losses and optimisers stay. Each card says what the addition brings and names a source.](diagrams/01-whats-next-map.svg)

*Sections 2 to 4 on one page.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The loop stays.** New layers bring a `forward` and a `backward`, and new optimisers answer the same three calls.
- **Three new layers share their weights.** Convolution reuses them at every place, recurrence at every timestep, and attention at every position. A shared weight sums the gradients of all its uses.
- **Attention does not know the order of its inputs.** It has to be told.
- **Depth alone can make a network worse, even on its training data.** Normalisation and residual connections help. Schedules, 16-bit numbers and several devices make training smoother or faster.
- **Labels can come from the data.** A text of a million words holds almost a million examples of "guess the next word".
- **Start from your data, and not from the newest name.** Unrelated columns are no reason for a new layer.

**Have ten minutes?** Read [Section 2](#2-new-layer-types) for the three layers, and [Section 7](#7-choosing-what-to-study-next) for the choice.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 31 - Dropout](nn-031), [Post 34 - Sigmoid and binary cross-entropy](nn-034).
>
> **Safe to skip?** Yes, if you can say what convolution, recurrence and attention each add to a dense layer, and which of them your own problem calls for.
>
> **After reading, you will be able to:**
>
> - Place convolutional networks, recurrent networks and transformers on a map of what each adds to a dense network.
> - Name the canonical paper and a from-scratch tutorial for each of the three architectures.
> - Choose what to study next from the kind of problem to be solved.

---

## 1. The question: what does everything after this series add?

You have learned to drive in a small old car, and today is your first lesson in a lorry. From the high seat, it looks like another trade: a second mirror under the first, a row of switches, a trailer as long as a house. Then your feet find the pedals. Clutch, brake, accelerator, in the old order. You pull out of the yard as you always have, and at the first corner the back wheels roll over the kerb.

The papers that you open next are such a lorry. The pedals are the four moves of a training step: forward, loss, backward, update. They stay. So we ask of each new name: **what does it add to what we have built, where is its kerb, and which one should you study first?**

<details>
<summary>Show what we have built, post by post</summary>

A stack of dense layers with a non-linearity between them is called a **multi-layer perceptron** (MLP). Around it, the series built:

- **Layers:** `Layer_Dense` ([post 04](nn-004)), ReLU and softmax ([post 06](nn-006)), the sigmoid (posts [17](nn-017) and [34](nn-034)), dropout ([post 31](nn-031)).
- **Losses:** categorical cross-entropy ([post 08](nn-008)), binary cross-entropy ([post 34](nn-034)), and mean squared error in the project [California housing regression](nn-p04).
- **Optimisers:** gradient descent, decay, momentum, AdaGrad, RMSProp and Adam (posts 22 to 27).
- **Generalisation:** the test pass ([post 28](nn-028)), validation and k-fold cross-validation ([post 29](nn-029)), L1 and L2 penalties ([post 30](nn-030)).
- **Practice:** mini-batches ([post 32](nn-032)), weight initialisation ([post 33](nn-033)), the gradient check (posts [10](nn-010), [16](nn-016) and [21](nn-021)).
- **Projects:** [MNIST from scratch](nn-p01), [binary classifier on two moons](nn-p02), [Fashion-MNIST with the same network](nn-p03) and [California housing regression](nn-p04).

</details>

Two agreements hold our code together. Every layer has a `forward` that stores its output and a `backward` that receives `dvalues` and stores `dinputs` ([post 16](nn-016)). Every optimiser answers the same three calls ([post 23](nn-023), Section 8). The loop of [post 22](nn-022) needs little else.

![A card for any layer on the left with forward, which stores its output, and backward, which receives dvalues and stores dinputs. In the middle, one step of the loop as five boxes: forward of every layer in order, backward of every layer, pre_update_params, update_params for every layer with parameters, and post_update_params, with arrows from each step to the method it calls. On the right, a card for any optimiser with the three calls. Below, three cards for what does change: a layer with shared weights sums gradient contributions, carried state, and training and evaluation modes.](diagrams/02-the-skeleton-is-fixed.svg)

*What stays, and in the bottom row the three kerbs.*

## 2. New layer types

A dense layer has a separate weight for every input position. What it learns at one position, it cannot use at another. Each layer below repairs this by using one set of weights again and again.

![Three panels. A 28 by 28 grid of pixels with one 5 by 5 filter shaded at two positions, and a table: a dense layer from 784 to 128 has 100,480 parameters, 8 filters of 5 by 5 have 208. Three recurrent steps, each input feeding its hidden state through W_x and each hidden state feeding the next through W_h, and a table: 4,800 parameters for 5 steps and for 500. A 6 by 6 grid of attention scores with one row shaded as one softmax, and a table: 100 positions give 10,000 scores, 1,000 give 1,000,000.](diagrams/03-weights-shared-across-positions.svg)

*A larger input needs no more parameters in any of the three. In attention, the scores multiply instead.*

### 2.1. Convolutional layers: the same weights at every place

To the first layer of our [MNIST project](nn-p01), two neighbouring pixels are two unrelated columns of $\mathbf{X}$. An edge learned in one corner has to be learned again in every other.

A **convolutional layer** is the neuron of [post 01](nn-001) on a walk. It takes the weighted sum of a small patch, adds a bias, and moves on with the same weights, its **filter**. The project's dense layer has $784 \cdot 128 + 128 = 100{,}480$ parameters. A layer of 8 filters of size $5 \times 5$ has $8 \cdot 25 + 8 = 208$, whatever the size of the image.

In the backward pass, such a weight reaches the loss along many paths, and its gradient is the sum over all of them ([post 11](nn-011)).

> **Watch out.** The first kerb. A `backward` that visits the positions in a loop has to *add up* the contributions. With `=` in place of `+=`, only the last position counts, and no error appears. A gradient check ([post 21](nn-021)) finds it.

**Start with** *Convolutional Neural Networks from Scratch*. It builds [the layer](cnn-004) and [its backward pass](cnn-006) on our classes, and lets a [LeNet-style network](cnn-011) [compete with our dense one](cnn-012). The canonical paper is by LeCun, Bottou, Bengio and Haffner (1998). Stanford's [CS231n](https://cs231n.github.io/) has good notes.

### 2.2. Recurrent layers: the same weights at every timestep

A sentence has no fixed length, and its fifth word means little without the first four. A **recurrent layer** reads one element $\mathbf{x}_t$ at a time, and leaves itself a note, the **hidden state** $\mathbf{h}_t$:

$$\mathbf{h}_t = \tanh(\mathbf{x}_t \mathbf{W}_x + \mathbf{h}_{t-1} \mathbf{W}_h + \mathbf{b})$$

This is a dense layer that also reads its own last output, followed by $\tanh$ ([post 06](nn-006)). With 10 features and 64 hidden units, it has $10 \cdot 64 + 64 \cdot 64 + 64 = 4{,}800$ parameters, for 5 steps and for 500.

On the way back, each step multiplies the gradient by the recurrent weights and a slope of $\tanh$. So over many steps, it tends to fade or to explode: the compounding of [post 33](nn-033), along time instead of depth. The **LSTM** (Hochreiter and Schmidhuber, 1997) therefore carries a second state that changes mainly by addition, with sigmoid **gates** that decide what enters and leaves. This reduces the fading, and does not abolish it.

> **Watch out.** The second kerb: the state outlives the sequence. Reset it between two unrelated sequences, or the second one starts with the memory of the first.

**Start with** Olah's essay [*Understanding LSTM Networks*](https://colah.github.io/posts/2015-08-Understanding-LSTMs/). Then *Recurrent Neural Networks from Scratch* builds [the cell](rnn-004), [backpropagation through time](rnn-007), [the LSTM](rnn-013) and the lighter [GRU](rnn-016). Karpathy's [`min-char-rnn`](https://gist.github.com/karpathy/d4dee566867f8291f086) is a whole network in 112 lines of NumPy, with the AdaGrad of [post 25](nn-025).

### 2.3. Attention and transformers: every position reads every other

In a recurrent layer, a message from word 1 to word 50 passes through 49 hands. **Attention** lets word 50 ask directly. Each position sends out a **query**, and offers a **key** and a **value**. The better a key fits the query, the more of its value is read:

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d_k}}\right) \mathbf{V}$$

You know every part. $\mathbf{Q}$, $\mathbf{K}$ and $\mathbf{V}$ come from three dense layers, one row per position. $\mathbf{Q} \mathbf{K}^\top$ is a matrix product with one score per pair of positions, and $d_k$ is the width of a key. The softmax of [post 06](nn-006) turns each row of scores into weights that sum to 1.

> **Predict first.** One such layer reads "Anna teases Ben", one vector per word and nothing else. Then it reads "Ben teases Anna". Every word may read all three. How does the output at "teases" change?
>
> - **A.** Anna and Ben trade their influence, because the first word gets more weight
> - **B.** Not at all, because the same values are averaged with the same weights
> - **C.** A little, because the softmax depends on the order of the scores in a row

<details>
<summary>Check your prediction</summary>

**B.** The query of "teases" meets the same three keys in another order, so scores, weights and sum stay the same. The layer cannot tell who teases whom. Transformers therefore add the position of each word as an extra input.

</details>

Bahdanau, Cho and Bengio (2015) added attention to a recurrent translator. The **transformer** (Vaswani et al., 2017) dropped the recurrence, and kept attention, dense layers, and two parts of [Section 3](#3-new-training-infrastructure). The price is the table of scores: 100 positions give 10,000 scores and 1,000 give 1,000,000.

**Start with** Alammar's [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/), then read Vaswani et al., *Attention Is All You Need*. To build one, follow Karpathy's lecture [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY), or our own path.

<details>
<summary>Show our own path to the transformer</summary>

*Recurrent Neural Networks from Scratch* first gives [attention to a translator](rnn-030) and then builds [the transformer block](rnn-032). The *Transformer Series* starts again from [the idea of attention](tf-001), and trains [a small GPT](tf-016) on Shakespeare.

</details>

## 3. New training infrastructure

These five make training better or faster. The names of the first three lead to *Convolutional Neural Networks from Scratch*, and those of the last two to the *Transformer Series*.

### 3.1. Normalisation

[Post 33](nn-033) gave the activations a sensible size at the start, and nothing keeps it there. **[Batch normalisation](cnn-014)** (Ioffe and Szegedy, 2015) restores it on every training pass: it subtracts the mean of each feature over the mini-batch, divides by the standard deviation, and applies a learned scale and shift.

In evaluation, it uses averages stored during training, because a prediction should not depend on who else is in the batch. This is the third kerb, known from [dropout](nn-031): a layer with two modes, and a loop that has to say which one is on. **Layer normalisation** (Ba, Kiros and Hinton, 2016) avoids it, by averaging over the features of each sample. Transformers use that form.

> **Good to know.** The paper explained the benefit by less "internal covariate shift", the drifting inputs of each layer. Santurkar et al. (2018) tested this, found little support, and argued that the loss surface becomes smoother.

### 3.2. Residual connections

> **Predict first.** He, Zhang, Ren and Sun (2016) trained two plain convolutional networks on the small photos of CIFAR-10, one with 20 layers and one with 56. The deeper one was worse on the test images. How did it do on its own *training* images?
>
> - **A.** Worse there too, because the extra layers made it harder to train
> - **B.** Better, because a larger network fits its training images more closely
> - **C.** About the same, because 20 layers already fit all there is to fit

<details>
<summary>Check your prediction</summary>

**A.** With the overfitting of [post 28](nn-028), B would be right. Here the deeper network did not even match the other on its own training images.

</details>

The remedy is a plus sign. A **[residual connection](cnn-015)** adds the input of a block to its output, whatever the layers $F$ inside it do:

$$\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$$

A block with nothing to say only has to learn $F = 0$. In the backward pass, `dinputs` is the gradient through $F$ *plus* `dvalues`, unchanged, so the gradient has a way around every block. On ImageNet, the authors trained such networks with up to 152 layers. Transformers use the same trick.

### 3.3. Learning-rate schedules beyond $1/(1 + d \cdot t)$

[A schedule](cnn-017) is another formula in `pre_update_params` ([post 23](nn-023)), and the rest of the optimiser never notices. **Cosine decay** (Loshchilov and Hutter, 2017) falls slowly, then fast, then slowly again. **Warmup** first raises the rate from near zero, over 4,000 updates in the transformer paper. **One-cycle** (Smith, 2018) climbs to a peak, and ends below its start.

<details>
<summary>Show the cosine, next to our own schedule</summary>

From a rate of $\alpha_0$ down to a floor $\alpha_{\min}$ in $T$ updates, the cosine is

$$\alpha_t = \alpha_{\min} + \tfrac{1}{2}(\alpha_0 - \alpha_{\min})(1 + \cos(\pi t / T))$$

Take $\alpha_0 = 1$, a floor of 0 and $T = 10{,}000$. Halfway, the cosine is at 0.5, and the schedule of post 23 with $d = 10^{-3}$ is at $1/6 = 0.167$. At the end, the cosine is at 0 and ours at $1/11 = 0.091$. The paper also restarts the wave at intervals.

</details>

### 3.4. Mixed precision

Floats of 16 bits take half the memory of our float32, and suitable hardware is faster with them, but they lose small numbers. So **[mixed-precision training](tf-044)** (Micikevicius et al., 2018) runs the forward and backward passes in 16 bits, and protects the small numbers in two ways.

<details>
<summary>Show the two protections</summary>

It keeps a float32 copy of the weights for the update. And it multiplies the loss by a constant, so that small gradients do not round to zero. In PyTorch, it is a switch, [`torch.autocast`](https://docs.pytorch.org/docs/stable/amp.html) with a gradient scaler.

</details>

### 3.5. Distributed training

In **[data-parallel](tf-045)** training, every device holds a copy of the model and takes its share of the batch, and the gradients are averaged before one common update: the mini-batch of [post 32](nn-032), computed in pieces. **Model-parallel** training splits the model itself. PyTorch's `DistributedDataParallel` does the first.

## 4. New problem framings

So far, somebody has always supplied the right answers, which is **supervised learning**. Now the targets come from somewhere else, and the networks, losses and optimisers stay.

### 4.1. Self-supervised learning

> **Predict first.** A network is to guess each word of a text from the words before it, with the cross-entropy of [post 08](nn-008) and one class per word of the vocabulary. The text has a million words, and nobody has labelled it. How many training examples does it hold?
>
> - **A.** None, because cross-entropy needs labels
> - **B.** One per sentence, because a sentence is the smallest complete thought
> - **C.** Almost a million, because nearly every word is the answer to a question

<details>
<summary>Check your prediction</summary>

**C.** Each word after the first is the label for the words before it. So the training set can be far larger than any that people label by hand.

</details>

This is **self-supervised** learning. GPT-2 guesses the next word (Radford et al., 2019), BERT words that were hidden (Devlin et al., 2019), and masked autoencoders the hidden patches of an image (He et al., 2022). **Start with** the GPT lecture from Section 2.3.

### 4.2. Transfer learning and fine-tuning

First weights need not be random. They can come from a network that has learned a related task, and **fine-tuning** goes on from there with your own small labelled set. A method called LoRA (Hu et al., 2022) makes this cheap even for very large networks. **Start with** a pretrained network in a framework, and then [write LoRA yourself](tf-052) with the *Transformer Series*.

<details>
<summary>Show how LoRA saves 98 percent</summary>

**LoRA** freezes a weight matrix, and trains a correction that is the product of two thin matrices. For a $1{,}000 \times 1{,}000$ matrix and a thin side of 8, it trains $8 \cdot (1{,}000 + 1{,}000) = 16{,}000$ numbers in place of a million, or 1.6 percent.

</details>

### 4.3. Reinforcement learning

An **agent** acts, receives a **reward** now and then, and is never told which action was right.

<details>
<summary>Show the two families of methods</summary>

**Value-based** methods learn to predict the reward to come, a regression whose target the network partly makes up itself. Mnih et al. (2013) played Atari games this way, from the pixels.

**Policy-gradient** methods (Williams, 1992) make rewarded actions more likely. In code, that is the cross-entropy gradient of [post 19](nn-019), with the chosen action as the label, and each sample weighted by the reward that followed.

</details>

**Start with** OpenAI's short course [*Spinning Up in Deep RL*](https://spinningup.openai.com/en/latest/), or the standard textbook, Sutton and Barto's [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (2nd edition, 2018).

### 4.4. Diffusion models

How do you teach a network to paint? You teach it to clean. A **diffusion model** gets images with noise on them, and learns to predict the noise. In the simplified form of [Ho, Jain and Abbeel](https://arxiv.org/abs/2006.11239) (2020), the loss is the mean squared error of our housing project. To make a new image, the network starts from pure noise, and removes it step by step.

**Start with** Weng's essay [*What are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/).

## 5. Three books

- **To go on from here:** Goodfellow, Bengio and Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (MIT Press, 2016). You know much of chapters 6 to 8, and 9 and 10 come next, on convolution and sequences. It is older than the transformer.
- **To run code while you read:** Zhang, Lipton, Li and Smola, [*Dive into Deep Learning*](https://d2l.ai/) (Cambridge University Press, 2023). The free online version is moving on to a second edition.
- **To see newer theory:** Bishop and Bishop, [*Deep Learning: Foundations and Concepts*](https://www.bishopbook.com/) (Springer, 2024), with transformers and diffusion.

<details>
<summary>Show a fourth, for a practical start</summary>

Howard and Gugger, [*Deep Learning for Coders with fastai and PyTorch*](https://github.com/fastai/fastbook) (O'Reilly, 2020), starts from working models, and opens them up later.

</details>

> **Tip.** Read the explainer before the paper, and about recurrence before attention. Papers assume that you know what came before them.

## 6. Three frameworks

A framework has what we wrote by hand, and one thing that we did not write: **automatic differentiation**. It records the forward pass, and works out every `backward` by itself. Karpathy's lectures [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) begin by building a tiny one, [`micrograd`](https://github.com/karpathy/micrograd).

**PyTorch** (Paszke et al., 2019) is the usual first choice, and one framework is enough to begin with. `torch.nn.Linear` is `Layer_Dense`, stored with one row per neuron as in posts 01 to 03. `torch.nn.CrossEntropyLoss` takes logits, like the combined class of [post 19](nn-019). `loss.backward()` replaces our `backward` calls, and `optimizer.step()` our update calls.

> **Watch out.** A port will not repeat our numbers, because the defaults differ. `torch.nn.Linear` draws weights *and* biases from a uniform distribution scaled by the number of inputs, where we began with `0.01 * randn` and zeros. Adam's `eps` is $10^{-8}$ there and $10^{-7}$ here. Compare several seeds on each side.

<details>
<summary>Show two other frameworks, JAX and TensorFlow</summary>

- **JAX** looks like NumPy, and transforms functions: `grad` returns the gradient of one, `jit` compiles it, and `vmap` adds a batch axis.
- **TensorFlow** is widely deployed. **Keras**, long its layer interface, now also runs on JAX and PyTorch.

</details>

> **Find the mistake.** A colleague rebuilds the spiral network in PyTorch: `Linear(2, 64)`, `ReLU()`, `Linear(64, 3)`, `Softmax(dim=1)`, and `CrossEntropyLoss()(model(X), y)` as the loss. Nothing fails, and the network learns. But the loss stays above 0.55, however long it trains. "The learning rate must be too high," says the colleague.

<details>
<summary>Show the mistake</summary>

**The softmax is applied twice.** `CrossEntropyLoss` takes logits and does its own softmax, and here it receives probabilities. The best ones for three classes are $(1, 0, 0)$. The second softmax turns them into $e / (e + 2) = 0.576$ for the right class, which costs $-\log 0.576 = 0.55$ at any learning rate. Remove the last layer.

</details>

## 7. Choosing what to study next

Ask what a dense layer would miss in your data. The table gives first guesses, to be tested against a dense network.

| Your problem | What it needs beyond this series | Start with |
|---|---|---|
| Rows of unrelated features | nothing new in the layers | [California housing](nn-p04) |
| Images, spectrograms, other grids | weights shared over positions | [Section 2.1](#21-convolutional-layers-the-same-weights-at-every-place) |
| Sequences read in order | weights shared over time, a hidden state | [Section 2.2](#22-recurrent-layers-the-same-weights-at-every-timestep) |
| Long text, language models | attention | Section 2.2, then [2.3](#23-attention-and-transformers-every-position-reads-every-other) |
| Few labels, a related large dataset | a pretrained network | [Section 4.2](#42-transfer-learning-and-fine-tuning) |
| Decisions with delayed reward | no labels; reward-weighted gradients | [Section 4.3](#43-reinforcement-learning) |
| Generating images or audio | a denoising objective | [Section 4.4](#44-diffusion-models) |

<details>
<summary>No problem in mind? Show an order that works</summary>

One device and one framework carry you through all six steps.

1. Rebuild [MNIST from scratch](nn-p01) in PyTorch, and compare several seeds with the published result.
2. Follow *Convolutional Neural Networks from Scratch* as far as [its MNIST network](cnn-012), which is measured against the same project.
3. Follow *Recurrent Neural Networks from Scratch* through [backpropagation through time](rnn-007) and [vanishing gradients](rnn-008) to [its LSTM](rnn-013).
4. Read Alammar, then Vaswani et al., then write the model along with Karpathy.
5. Read the papers on batch normalisation and residual connections, beside [the post on the first](cnn-014) and [the post on the second](cnn-015).
6. Pick one framing from Section 4, and make something small with it.

</details>

> **Tip.** A table with one run per method is one throw of the dice. On the spiral, Adam was the best of six optimisers on seed 0, and on none of the four other seeds ([post 27](nn-027), Section 7).

## Case file: the cupboard on the night train

The train and its caterer are invented. The numbers come from small training runs on made-up nights.

How many suppers should a night train load? The caterer's file holds 1,100 nights with five columns: passengers, share of sleeping berths, hour of departure, temperature, and weekend or not. You fit a straight line and a dense network on 900 nights, and then again with the sales of the last seven nights as seven more columns. Mean error on the other 200 nights, in portions:

| Model | Five columns | With the last seven nights |
|---|:---:|:---:|
| straight line | 11.3 | 11.5 |
| dense network | 6.8 | 10.7 |

> **Case question 1.** What do you build next for the suppers?
>
> - **A.** A recurrent layer, because the nights follow one another in time
> - **B.** No new layer, because the past sales have helped neither model
> - **C.** A convolutional layer over seven nights, because the week repeats itself

<details>
<summary>Check your answer</summary>

**B.** Rows with dates are not yet a sequence. What counts is whether the past knows something that tonight's columns do not, and here it only made the dense network worse. Layers A and C would only read more of that past.

</details>

The second task is the cold cupboard. A lamp should burn as long as its door is open. The door clicks in one way when it opens and in another when it closes, and a microphone turns each second into two numbers, one for each click. (Nobody may drill holes for a switch.)

A dense network reads the last 20 seconds. If they hold a click, it is right in 97 percent of the seconds. If the last click is older, it is right in 51 percent. The door is open about half of the time, and can stay as it is for an hour.

> **Case question 2.** Which change can keep the lamp right, however long the door stays as it is?
>
> - **A.** A window of 60 seconds, because it holds more clicks than one of 20
> - **B.** A convolutional layer over the 20 seconds, because a click can fall anywhere in them
> - **C.** A recurrent layer, because its state can hold on to the last click

<details>
<summary>Check your answer</summary>

**C.** The network hears the clicks well enough, and guesses once the click has left the window. Plan B still looks only inside it. Plan A moves its edge to 60 seconds, for a door that can stay open for an hour. A state has no such edge.

</details>

<details>
<summary>Close the case</summary>

The suppers keep their dense network. For the lamp, we tried a plain recurrent layer with 8 units. We trained it on snippets of one minute with many clicks, and tested it on nights of six hours. In four of five runs, each with new noise and new weights, it was right in 97 to 98 percent of the seconds, and in one run in 86. So train it more than once. Its state is reset before each journey, because last night's door says nothing about tonight's.

What the lamp lacks is memory, and here one remembered bit is enough. "The last loud click decides" is a rule of two lines, and on such nights it was right in more than 97 percent of the seconds. If you can write the rule down, use the rule. A recurrent layer is for memories that nobody can write down.

If you suspect that older sales matter, test them with one more column before you build a layer. We repeated the suppers with ten made-up caterers. The last seven nights made the error of the dense network larger every time, by 2.4 to 4.3 portions.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Assigning the gradient of a shared weight where it should be summed.
2. Forgetting the mode of a layer, or the state of the last sequence.
3. Feeding probabilities to a loss that wants logits.
4. Expecting a framework to repeat our numbers.
5. Choosing the newest architecture before asking what the data need.

## Further reading

The canonical papers of the three architectures:

- LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P., *["Gradient-Based Learning Applied to Document Recognition"](https://doi.org/10.1109/5.726791)* (Proceedings of the IEEE, 1998).
- Hochreiter, S. and Schmidhuber, J., *["Long Short-Term Memory"](https://doi.org/10.1162/neco.1997.9.8.1735)* (Neural Computation, 1997).
- Vaswani, A., et al., *["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)* (NeurIPS, 2017).

<details>
<summary>Show the other papers of Sections 2 to 6</summary>

- Hochreiter, S., *Untersuchungen zu dynamischen neuronalen Netzen* (diploma thesis, TU Munich, 1991), and Bengio, Y., Simard, P., and Frasconi, P., *["Learning Long-Term Dependencies with Gradient Descent is Difficult"](https://doi.org/10.1109/72.279181)* (IEEE Transactions on Neural Networks, 1994). Why gradients fade over many steps.
- Gers, F. A., Schmidhuber, J., and Cummins, F., *["Learning to Forget: Continual Prediction with LSTM"](https://doi.org/10.1162/089976600300015015)* (Neural Computation, 2000). It added the forget gate of today's LSTM.
- Bahdanau, D., Cho, K., and Bengio, Y., *["Neural Machine Translation by Jointly Learning to Align and Translate"](https://arxiv.org/abs/1409.0473)* (ICLR, 2015). Attention before the transformer.
- Cho, K., et al., *["Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"](https://arxiv.org/abs/1406.1078)* (EMNLP, 2014). The GRU.
- Ioffe, S. and Szegedy, C., *["Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift"](https://proceedings.mlr.press/v37/ioffe15.html)* (ICML, 2015).
- Santurkar, S., Tsipras, D., Ilyas, A., and Madry, A., *["How Does Batch Normalization Help Optimization?"](https://arxiv.org/abs/1805.11604)* (NeurIPS, 2018).
- Ba, J. L., Kiros, J. R., and Hinton, G. E., *["Layer Normalization"](https://arxiv.org/abs/1607.06450)* (2016).
- He, K., Zhang, X., Ren, S., and Sun, J., *["Deep Residual Learning for Image Recognition"](https://arxiv.org/abs/1512.03385)* (CVPR, 2016).
- Loshchilov, I. and Hutter, F., *["SGDR: Stochastic Gradient Descent with Warm Restarts"](https://arxiv.org/abs/1608.03983)* (ICLR, 2017). Cosine decay.
- Smith, L. N., *["A Disciplined Approach to Neural Network Hyper-Parameters"](https://arxiv.org/abs/1803.09820)* (2018). The one-cycle policy.
- Micikevicius, P., et al., *["Mixed Precision Training"](https://arxiv.org/abs/1710.03740)* (ICLR, 2018).
- Radford, A., et al., *["Language Models are Unsupervised Multitask Learners"](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)* (OpenAI, 2019). The GPT-2 report.
- Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K., *["BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"](https://arxiv.org/abs/1810.04805)* (NAACL, 2019).
- He, K., et al., *["Masked Autoencoders Are Scalable Vision Learners"](https://arxiv.org/abs/2111.06377)* (CVPR, 2022).
- Hu, E. J., et al., *["LoRA: Low-Rank Adaptation of Large Language Models"](https://arxiv.org/abs/2106.09685)* (ICLR, 2022).
- Williams, R. J., *["Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning"](https://doi.org/10.1007/BF00992696)* (Machine Learning, 1992). Policy gradients.
- Mnih, V., et al., *["Playing Atari with Deep Reinforcement Learning"](https://arxiv.org/abs/1312.5602)* (NeurIPS Deep Learning Workshop, 2013).
- Sohl-Dickstein, J., et al., *["Deep Unsupervised Learning using Nonequilibrium Thermodynamics"](https://arxiv.org/abs/1503.03585)* (ICML, 2015). The origin of diffusion models.
- Paszke, A., et al., *["PyTorch: An Imperative Style, High-Performance Deep Learning Library"](https://arxiv.org/abs/1912.01703)* (NeurIPS, 2019).
- Karpathy, A., [*The Unreasonable Effectiveness of Recurrent Neural Networks*](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) (2015). The essay around `min-char-rnn`.

</details>

## What to read next

The series began with a weighted sum and a bias ([post 01](nn-001)). It ends with a network that reads handwriting, and a loop that you know line by line. It is the same loop in the lorry. Mind the corners.

- **[Why CNNs: the limits of dense layers on images, in *Convolutional Neural Networks from Scratch*](cnn-001):** if your data are pictures.
- **[Why not just use a feedforward network?, in *Recurrent Neural Networks from Scratch*](rnn-001):** if your data have an order.
