# Case: the gooseberry jam

> **The case.** At the jam show of a village, a small network scores eight jams every evening. Four evenings have passed, and each time the jar in place five has won. You find out what is special about this place. Then you decide which repair may go in, and what the note on the door may say.

![At the top a wooden rack with eight numbered places, and a jar of jam in each. Below it, three cards joined by arrows: a probe takes two readings from every jar, a network scores all eight jars in one pass, and a scoreboard shows one score for each place. The highest score wins the evening.](diagrams/01-rack-and-scores.svg)

*The rack in the village hall, and the way from a jar to its score.*

> **Before you start.** The show, its people and its jams are invented. What the network does with them is computed: we trained the classes of [post 31](nn-031) on 300 made-up jars, and all scores and counts below come from these runs. We picked a week that is easy to follow. At the end you will read how typical it is.
>
> **You need:** [post 28](nn-028), [post 29](nn-029) and [post 31](nn-031).
>
> **How it works:** nine questions. Answer each one before you open it, because the next part of the story gives the answer away.

---

## 1. Fifty euros for place five

It is Friday morning. On the door of the village hall hangs a slip of paper: "50 euros for place five on Saturday. Ask at the bakery."

The jam show has a new judge this year. A probe is dipped into each jar and gives two numbers from 0 to 1, for fruit and for firmness. A small network turns them into a score. It has learned from 300 jars of earlier shows, which the old judges had called plain, good or gold. The score is 100 times the probability of "gold".

From Monday to Thursday, eight cooks drew a number from a cloth bag every evening. The number was their place in the rack. The highest score of the evening goes to the final on Saturday.

| Evening | Winner | Place | Score |
|---|---|:---:|:---:|
| Monday | raspberry | 5 | 99 |
| Tuesday | blackcurrant | 5 | 99 |
| Wednesday | apricot | 5 | 99 |
| Thursday | quince | 5 | 98 |

And then there is the gooseberry jam. The old judges gave it gold six years in a row. On Tuesday it stood in place eight, got 69, and came sixth. Its cook has not said a word since.

Others say a lot. The person who holds the bag was seen having tea with Thursday's winner.

First, you take care of the people. The slip comes off the door, because places are not for sale. No name goes on any list of suspects. And the final has to wait until you know more.

| Suspect | What would have happened |
|---|---|
| Chance | Somebody has to win, and it was the same place four times |
| The draw | The best jams were steered into place five |
| The probe | It reads too high at place five |
| The program | Something goes wrong between the readings and the scores |

> **Case question 1.** On Monday, place five won, and nobody thought anything of it. Suppose that all eight places have the same chance. How likely is it that Monday's place also wins the next three evenings?
>
> - **A.** 1 in 8
> - **B.** 1 in 512
> - **C.** 1 in 4,096

<details>
<summary>Check your answer</summary>

**B.** Each of the three evenings has a chance of 1 in 8, and $8 \cdot 8 \cdot 8 = 512$. Answer C counts Monday too. But some place had to win on Monday, and only then did five become "the" place. So chance is a poor explanation. It is not ruled out yet.

</details>

## 2. Eight glasses of strawberry jam

You have the hall to yourself until noon.

> **Case question 2.** Which test do you run?
>
> - **A.** Score Thursday's eight jams once more, each in its old place
> - **B.** Taste the four winners, to see whether they deserve it
> - **C.** Put the same jam into all eight places

<details>
<summary>Check your answer</summary>

**C.** Now only the place differs. Test A changes nothing, so it cannot tell a strong jam from a strong place. As for test B, a good jam in place five does not explain why place five wins.

</details>

You stir one big jar of strawberry jam, fill eight glasses, and put them into the rack. The probe reads the same in every glass: fruit 0.70, firmness 0.40. You press the button twice.

| Place | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| First pass | 71 | 70 | 83 | 80 | **94** | 80 | 52 | 52 |
| Second pass | 71 | 70 | 83 | 80 | **94** | 80 | 52 | 52 |

It is the same jam in every glass, and between place five and place eight lie 42 points.

> **Case question 3.** What may you cross off now?
>
> - **A.** Only the draw, because nobody drew a number this morning
> - **B.** Chance, the draw and the probe as causes of this difference
> - **C.** The draw and the probe, but not chance, because two passes are too few

<details>
<summary>Check your answer</summary>

**B.** The jam is the same, so it does not matter who stands where. The readings are the same, so the probe is not the cause. And if each pass brought new luck, the eight scores would not come back exactly. The difference arises after the readings, in the program.

</details>

The person with the bag may finish their tea in peace. But what can a network have against place eight?

## 3. Five steps

You call the builder of the program, and ask what happens after the button is pressed:

1. The random seed is set to 11.
2. The readings of the eight jars become one batch, one row for each place.
3. The batch goes through the first dense layer with its 32 neurons, a ReLU, and a dropout layer with a drop rate of 0.5.
4. The second dense layer and the softmax follow.
5. The board shows 100 times the probability of "gold" for each place.

> **Find the mistake.** "All eight rows go through the same weights," says the builder. "The network does not know what a place is. And don't look at the dropout. A dropout mask is random, so it would give you new scores each time. You got the same ones twice."

<details>
<summary>Show the mistake</summary>

**Step 1 makes the random mask come back.** A seed starts the stream of random numbers again from the same point, as in post 28. So every pass draws the very same mask. The mask is still there. It has only stopped moving.

The first half of the argument has a hole too. The weights are the same for all rows, but the mask is not: every row gets a pattern of its own.

</details>

The builder goes quiet for a moment, and then remembers the rehearsal. The scores had jumped about. The same jar got 71 and then 90. "That looked bad, so I put in the seed. After that, the scores stood still."

> **Case question 4.** By the rule of post 31, a network with a mask on 32 neurons contains $2^{32}$ thinned networks. How many of them scored the 32 jars of the four evenings?
>
> - **A.** At most 8
> - **B.** At most 32
> - **C.** Any number up to $2^{32}$

<details>
<summary>Check your answer</summary>

**A.** The mask has one row for each place, and it is the same mask every evening. So each place has its own thinned network, all week. Answer B would be right without step 1, because then every jar would get a fresh pattern.

</details>

So the eight jams of an evening never had the same judge. Place five has a kind one, and places seven and eight have strict ones.

> **Good to know.** It is not only a matter of how many neurons are left. In place five, 20 of the 32 stay on, and in place seven 17. Those 17 give our strawberry jam 52 points, and the 17 of place four give it 80. What counts is *which* neurons are missing.

## 4. One switch

So far, this is a theory. It needs a test that could prove it wrong. The dropout layer has a switch for training and evaluation, and in the hall it stands on training. The builder changes this switch and nothing else. Step 1 stays.

> **Case question 5.** If the mask is the culprit, what do the eight glasses of strawberry jam show now?
>
> - **A.** Eight equal scores
> - **B.** Scores that differ from place to place, the same ones in every pass
> - **C.** Scores that differ from place to place, and change with every pass

<details>
<summary>Check your answer</summary>

**A.** With the mask off, the layer copies its input, and all eight rows meet the same full network. Equal readings must then give equal scores. B is what you saw this morning. C is what you would see if you removed the seed and left the mask on, as in the rehearsal.

</details>

To be thorough, you try both changes, one at a time:

| Place | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Mask on, no seed, first pass | 68 | 68 | 70 | 88 | 70 | 73 | 88 | 67 |
| Mask on, no seed, second pass | 83 | 54 | 94 | 71 | 81 | 89 | 71 | 94 |
| Mask off, seed as before | 81 | 81 | 81 | 81 | 81 | 81 | 81 | 81 |

That settles it. But how does a mask get into a village hall? The builder had made the hall program out of the training script. They took out the backward pass and the optimiser, and forgot the switch.

The readings of all four evenings are stored. You score Tuesday again, with the mask off:

| Tuesday, place | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| In the hall | 81 | 47 | 90 | 74 | **99** | 86 | 62 | 69 |
| Mask off | 91 | 63 | 89 | 77 | 93 | 88 | 92 | **98** |

The gooseberry jam goes from sixth place to first.

## 5. Four jars too few

"There was a test, and I did not take it seriously," says the builder. There are 96 jars of earlier shows that were not used in the training. In the workshop, a separate test program got 87 of them right. Then the hall program was given the same jars, in racks of eight. It got 83.

> **Find the mistake.** "I even worked out the noise," says the builder. "With 96 jars, an accuracy of 90 percent scatters by about 3 points, which is 3 jars. So 83 instead of 87 was a bit of bad luck."

<details>
<summary>Show the mistake</summary>

**Bad luck needs other jars.** The 3 points say how much the accuracy would change from one set of 96 jars to another. Here, both programs got the same jars, and both were meant to do the same calculation with the same weights. So they should agree on every single jar. Four different verdicts are not noise. They are four questions that nobody asked.

</details>

The totals looked similar, and so nobody compared the lists.

## 6. Three repairs

By noon, three proposals lie on the table.

> **Case question 6.** Which one do you sign?
>
> - **A.** Try the seeds from 1 to 50 on the 96 jars, and keep the one that gets the most right
> - **B.** Keep the program, but let every jar pass through all eight places, and show its average score
> - **C.** Switch the mask off in the hall, and take the seed out as well

<details>
<summary>Check your answer</summary>

**C.** One pass, and every jar meets the full network, the one that was tested in the workshop. Nothing random is left, so nothing needs a seed.

A sounds best on paper. Seed 28 gets 89 of the 96 jars right, two more than the workshop program. But it is the winner among fifty, like the paper plane in post 29. It was partly lucky with these jars, and it still gives every place its own judge.

B is fair, because every jam meets the same eight judges. It would even have named the same four winners as C. But it needs eight passes to imitate what the full network does in one. And its scores still depend on the eight patterns of seed 11: our strawberry jam would get 73 instead of 81.

</details>

We checked the plans on more jars than any village can cook. The first column counts 20,000 new made-up jars. The second counts 1,000 made-up evenings with eight strong jams each, all above 50 without the mask. If all places are alike, each should win about 125 of them.

| Program | New jars right | Evenings won by the strongest place |
|---|:---:|:---:|
| As it was, seed 11 | 84.5% | 665 (place 5) |
| A: seed 28, the best of fifty | 85.2% | 494 (place 3) |
| B: through all eight places | 87.1% | 144 (place 4) |
| C: mask off | 87.3% | 146 (place 4) |

So plan A only moves the lucky place, and somebody would soon offer 50 euros for place three. With B and C, the places are as even as chance allows.

## 7. A note on the door

The builder switches the mask off and removes the seed. The new hall program now agrees with the workshop on all 96 jars, one by one.

Then you score all 32 jams of the week again. On none of the four evenings does place five come first. Its jams drop to 95, 93, 91 and 89. These are still good jams, and their cooks have done nothing wrong. So nine jams go to the final: the four that came first on the board, the four that come first now, and Thursday's new second, which is only 0.1 points behind.

At six o'clock, people want to read something on the door.

> **Case question 7.** Which sentence may go on the note?
>
> - **A.** "The gooseberry jam is the best jam of Tuesday, and the network is 98 percent sure of it"
> - **B.** "Our program favoured place five. Without this fault, the gooseberry jam has Tuesday's highest score"
> - **C.** "Place five was given weaker jams, which won only because of a fault"

<details>
<summary>Check your answer</summary>

**B.** It says what you know, and no more. The 98 is the network's own estimate of how likely the old judges were to say "gold". It does not compare the jam with the seven others, whose scores go up to 93. And as for C, the jams in place five came second to fifth without the mask. Nobody gave them anything weak.

</details>

## 8. The case is closed

<details>
<summary>Close the case</summary>

The hall program was made from the training script, and its dropout mask was still on. At the rehearsal the scores jumped, and the builder stopped that with a seed. From then on, the same mask came back in every pass. Each place had its own thinned network for the whole week, and the one in place five was generous.

| Suspect | Verdict | What decided it |
|---|---|---|
| Chance | not the cause, but it helped | eight equal glasses, twice the same eight scores. Four wins in a row still needed some luck |
| The draw | nothing points to it | place five also won when every glass held the same jam |
| The probe | innocent | equal readings, and scores from 52 to 94 |
| The program | guilty | with the mask off, the difference between the places was gone |

You sign the switch, and the seed goes. On Saturday the nine finalists stand on a table without numbers, and three of the old judges taste them with their eyes closed. The network may show its scores afterwards.

**What you still do not know.** You do not know which jam is the best. The network has only learned what the old judges said about fruit and firmness, and it disagrees with them on 9 of 96 jars. And nobody should build a prize on a lead of 0.1 points, as on Thursday.

**How typical is this week?** Place five does not win every evening in our runs, only about two out of three. All four evenings went to it in about one week out of five. We also picked a week in which a very good jam falls far, and place five never comes first without the mask. That happens in only about 3 weeks out of 100. Seed 11 is a strong case too: over fifty seeds, the luckiest place typically won about half of the evenings.

We trained nine more networks and gave them the same hall program. The lucky place was not always five. But every one of them had such a place, which won between 28 and 69 percent of the evenings. And all nine got fewer new jars right with the mask than without it.

</details>

A result that comes back exactly is not always a right one. The seed did not repair anything here. It took away the only sign that something was wrong. So when a program gives different answers to the same question, do not make it stand still. Ask first why it moves.

## What to read next

- [Post 31 - Dropout](nn-031), if the builder convinced you in Section 3. Its Section 5 shows that every sample gets its own mask, and its Section 7 explains the switch.
- [Post 29 - Validation and hyperparameter tuning](nn-029), if you liked the fifty seeds. Its Section 2 measures how much too good the winner looks.
- [Post 32 - Mini-batching](nn-032) opens Part VIII. It cuts the training set into small batches, and asks what that does to the updates.
