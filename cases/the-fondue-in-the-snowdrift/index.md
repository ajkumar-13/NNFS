# Case: the fondue in the snowdrift

> **The case.** At the start of a toboggan run, a board with four lamps warns the riders. On the worst evening of the week not one lamp burns, and a pot of fondue ends up in the snow. You find out why the board stayed dark. Then you decide which repair may go in.

![On the left the toboggan run: it starts at the hut at the top, where the board stands, and winds down to the village. Instruments stand beside the run. On the right, an arrow leads from the instruments, with six readings every ten minutes, to the network, which learned from last winter's notes, and from there to the board with four lamps: ice, fog, wind and deer.](diagrams/01-run-and-board.svg)

*The run, and the way from the instruments to the board.*

> **Before you start.** The run, its people and all readings are invented. What the network does with them is computed: we trained networks built from the classes of [post 34](nn-034) on 3,000 made-up notes, the repaired one with a sigmoid and a loss for each lamp. All outputs, losses and counts below come from these runs.
>
> **You need:** [post 06](nn-006), [post 32](nn-032), [post 33](nn-033), [post 34](nn-034) and [post 35](nn-035).
>
> **How it works:** eight questions. Answer each one before you open it, because the next part of the story gives the answer away.

---

## 1. Dinner is late

On Friday at seven, the kitchen helper of the mountain hut ties a pot of cheese fondue to a sledge. Twelve guests are waiting for it in the village. The helper looks at the board beside the start. No lamp burns, so the run is good.

At the first bend there is fog. At the second there is ice. At the third, a gust takes the sledge sideways, and the evening ends in a snowdrift.

The helper is unhurt, and has cheese in both boots. The pot turns up on Saturday, upside down and frozen solid.

First, you close the run until the case is solved. Then you look at the board. Each of its four lamps comes with a rule for the riders:

- **Ice:** put the brake chains on.
- **Fog:** ride only behind a guide.
- **Wind:** stay in the hut.
- **Deer:** ride at walking pace.

Last winter, a guard went up and down the run, wrote a note every ten minutes, and rang a bell when all was well. This winter, a network does the warning. It learned from last winter's 3,000 notes and the readings of six instruments, and a lamp burns if its output is above 0.5. The guard still writes notes, but they are read the next morning.

| Suspect | What would have happened |
|---|---|
| The lamps | A bulb or a wire has failed |
| The instruments | Frost covered them, and they reported a fine evening |
| The small batches | The network learned from 32 notes at a time, and evenings like Friday are rare |
| The way to the board | Something goes wrong between the readings and the lamps |

This is the week, always at seven in the evening:

| Evening | The guard's note | Lamps that burned |
|---|---|---|
| Monday | all clear | none |
| Tuesday | ice | ice |
| Wednesday | fog, ice | fog |
| Thursday | wind | wind |
| Friday | fog, ice, wind | none |

On Saturday morning you press the test button. All four lamps light up.

> **Case question 1.** Which suspect can you cross out?
>
> - **A.** The instruments, because they were right on Tuesday and Thursday
> - **B.** The lamps, because each lamp that Friday needed has burned this week, and still does
> - **C.** None, because a board that fails once can fail anywhere

<details>
<summary>Check your answer</summary>

**B.** Ice burned on Tuesday, fog on Wednesday and wind on Thursday, and the test button lights them all. A broken bulb does not mend itself. Answer A goes too far: frost could have covered the instruments on Friday alone.

</details>

And have you seen Wednesday? There was ice on the run, and only the fog lamp burned. Nobody complained, because a guide went ahead and everybody rode slowly.

## 2. A lesson in small portions

The program keeps its readings. Here are Friday's, on a scale from 0 to 1: melting at noon 0.81, frost in the evening 0.93, haze 0.88, damp 0.84, wind 0.79, movement 0.19. Snow that melts at noon and freezes in the evening turns to ice. Damp haze is fog. So the instruments felt it all, just as the guard did. They are innocent.

The programmer has a theory. "I trained with batches of 32. Only 200 of the 3,000 notes have three dangers. That makes about two per batch, and one batch in nine has none at all. The network hardly ever practised such an evening."

> **Case question 2.** Which experiment tells you whether the small batches are to blame?
>
> - **A.** The same number of updates again, each with all 3,000 notes
> - **B.** The same number of epochs again, with batches of 8
> - **C.** The same batches again, with all notes with three dangers moved to the end

<details>
<summary>Check your answer</summary>

**A.** With the full batch, every update sees all 200 of these notes, and none can be missed. If the board still fails, the batches did not cause it. B makes each gradient rougher and changes the number of updates too. C takes the shuffle away, and brings a new fault instead of testing the old one.

</details>

You run it, with 3,760 updates each. Then you count the boards that are completely right: every danger lit, and nothing else. These are the training notes, which both networks have seen:

| Dangers in the note | Notes | Right, batches of 32 | Right, full batch |
|:---:|:---:|:---:|:---:|
| 0 | 1,500 | 1,500 | 1,496 |
| 1 | 900 | 842 | 898 |
| 2 | 400 | **0** | **0** |
| 3 | 200 | **0** | **0** |

On Friday's readings, the full-batch network leaves the board dark as well. The small batches are innocent.

But look at the zeros. Not one of 600 boards is right. That looks less like bad luck than like a rule.

## 3. A cake for five

You ask for the numbers behind the lamps. The network has five outputs, one for "clear" and one for each danger:

| Evening | clear | ice | fog | wind | deer |
|---|:---:|:---:|:---:|:---:|:---:|
| Monday | 0.999 | 0.001 | 0.000 | 0.000 | 0.000 |
| Tuesday | 0.051 | 0.949 | 0.000 | 0.000 | 0.000 |
| Wednesday | 0.009 | 0.141 | 0.850 | 0.000 | 0.000 |
| Thursday | 0.010 | 0.001 | 0.000 | 0.988 | 0.001 |
| Friday | 0.001 | 0.307 | 0.457 | 0.235 | 0.001 |

"There you are," says the programmer. "On Friday it was not sure about anything. It needs more training."

No output on Friday was above 0.5. So no lamp was even told to burn.

Now add up any row, and you get 1, apart from rounding. The last step is a softmax. As in [post 06](nn-006), it shares out one cake among all five outputs.

> **Case question 3.** Imagine that the training had gone perfectly, and the network recognised all three dangers on Friday. How many lamps could burn at most?
>
> - **A.** Three, because it recognised all three
> - **B.** One, because only one output can be above a half
> - **C.** None, because each danger gets exactly a third

<details>
<summary>Check your answer</summary>

**B.** Two lamps would need more than half of the cake each, and there is only one cake. C describes a fair division, but nothing forces the softmax to be fair. On Wednesday, fog took 0.850, and only 0.150 was left for all the others.

More training cannot change this. And the network was not blind on Friday: "clear" and deer got 0.001 each. It noticed very well that something was wrong, and even what.

</details>

So the board has a strange habit. A single danger gets nearly the whole cake, and its lamp burns. Three dangers have to share, and perhaps no lamp burns at all. **The worse the evening, the darker the board can get.**

One thing is still odd. Why these shares? The frost was the highest reading on Friday, and ice got only 0.307.

## 4. The first word

On many evenings, the guard had written down several dangers. You ask the programmer how the notes became a training file:

| The guard's note | In the training file |
|---|---|
| "All clear." | clear |
| "Ice below the hut." | ice |
| "Fog, then ice, and gusts at the third bend." | fog |

"Softmax wants one right answer per row," says the programmer. "So I took the first word."

You go back to the guard's notes from last winter. Of the notes with ice, fog and wind together, 116 in all, 49 begin with fog, 35 with ice and 32 with wind.

> **Case question 4.** What do Friday's outputs of 0.307, 0.457 and 0.235 tell you?
>
> - **A.** How strong the ice, the fog and the wind were
> - **B.** How sure the network was that there was ice, fog and wind
> - **C.** How often the guard writes each of these words first on such an evening

<details>
<summary>Check your answer</summary>

**C.** Divide by 116: ice comes first in 0.30 of the notes, fog in 0.42 and wind in 0.28. Friday's outputs are near that. The match is not always so good: in other made-up winters, fog got up to 0.82. But "which word comes first?" is the only question that this file could teach. The guard sees fog from far away, and notices ice only when standing on it. Answer B would be the right reading if every danger had had its own yes or no.

</details>

The programmer has gone quiet. "So it learned exactly what I gave it."

## 5. Four repairs

The run master wants the lights on by Sunday evening, and has an idea that costs nothing.

> **Find the mistake.** "Lower the limit from 0.5 to 0.2. Friday had 0.307, 0.457 and 0.235, so all three lamps would have burned. Problem solved."

<details>
<summary>Show the mistake</summary>

**It solves Friday, and not the problem.** With a limit of 0.2, there is room for several lamps. But the shares are uneven, and nothing in the training makes each danger's share large enough. On Wednesday, ice had 0.141, and its lamp would stay dark even now.

You try it on 1,000 notes from the winter before last, which no network has trained on. The idea does help: a dangerous evening hardly ever leaves the whole board dark. But of the 100 notes with three dangers, only 19 get all their lamps. In 90 of all 1,000 notes there is ice, and the ice lamp stays dark. And 19 boards show a danger that is not there, where the old limit had none. An even lower limit would light more false lamps.

</details>

The programmer has three better ideas. Each needs a new training run.

> **Case question 5.** Which plan do you sign?
>
> - **A.** A new exit: four outputs, each with its own sigmoid and its own binary cross-entropy. The training file stays
> - **B.** A new file: every danger in the note counts, with an equal share of the label, such as a third each. The softmax stays
> - **C.** Both: the four sigmoids, and a file that says yes or no to each of the four dangers

<details>
<summary>Check your answer</summary>

**C.** Four questions need four separate answers, and the sigmoids give them. But they also need four separate labels. That is why A fails, although its exit is right: the file still says "fog" on an evening with fog, ice and wind, which now means "no ice" and "no wind". So the sigmoids learn the first word once more. B has the full notes and still only one cake. Its best answer to Friday is a third for each, and that is below 0.5.

Could B work together with the limit of 0.2? On paper, yes. We tried it. It got 131 of 200 boards with two dangers right, and 20 of 100 with three. On Friday's readings, the wind lamp stayed dark.

</details>

Here is every version on the 1,000 notes from the winter before last. It counts the boards that are completely right:

| Version | No danger (400) | One (300) | Two (200) | Three (100) | Lamps on Friday |
|---|:---:|:---:|:---:|:---:|---|
| As it was | 400 | 286 | 0 | 0 | none |
| Limit 0.2 | 383 | 298 | 109 | 19 | ice, fog, wind |
| New exit only | 400 | 291 | 32 | 0 | none |
| New file only | 400 | 290 | 0 | 0 | none |
| Both | 400 | 293 | 194 | 97 | ice, fog, wind |

With the new exit alone, Friday's outputs were 0.372, 0.416 and 0.202. That is nearly the old answer.

We repeated this with nine more made-up winters. As it was, the board never showed two dangers correctly. With both changes, it got at least 188 of the 200 notes with two dangers right, and 90 of the 100 with three. But Friday was not always dark in the old version: in eight of the ten winters one lamp burned, and two were missing.

## 6. A bad start?

On Sunday at noon, the programmer comes back with a worried face and two lines from the log:

| | Loss before the first update | Loss at the end |
|---|:---:|:---:|
| Old network | 1.609 | 0.328 |
| New network | 2.772 | 0.047 |

> **Find the mistake.** "The new one starts much worse. I must have drawn bad weights. Let me draw again until it starts below 1.6."

<details>
<summary>Show the mistake</summary>

**Both start at the same place: they know nothing.** With small first weights, an untrained softmax gives each of its five classes a fifth, and that costs $\ln 5 = 1.609$. An untrained sigmoid says 0.5, and that costs $\ln 2 = 0.693$. The new network answers four such questions, and their losses are added: $4 \cdot 0.693 = 2.772$. Another draw would start there too.

The two losses at the end cannot be compared either, because they grade different answers. The table of lamps can.

</details>

One thing is left. Of the 1,000 notes, 600 have at least one danger. The old board was completely dark in 49 of them, and the new one in 6. The run master wants a notice for the riders beside the board.

> **Case question 6.** What may it say?
>
> - **A.** "No lamp: the board has found none of its four dangers. Wait for the guard's bell."
> - **B.** "No lamp: the run is safe."
> - **C.** "No lamp: the board is out of order. Do not ride."

<details>
<summary>Check your answer</summary>

**A.** It says what the board knows, and no more. B is what the helper believed on Friday. The new board is still dark in 6 dangerous notes out of 600, and it has never heard of a fallen tree. C would close the run on every fine evening. The bell is last winter's habit: the guard looks at the run first, and rings if all is well.

</details>

## 7. The case is closed

<details>
<summary>Close the case</summary>

On Friday there were three dangers, and the network recognised them. But its softmax had to share one total among them, and this time no output got more than half. The training file had the same fault: it kept the first word of each note and threw the others away. Nobody noticed, because with one danger the board was nearly always right. On Wednesday a lamp was missing, but another one burned.

| Suspect | Verdict | What decided it |
|---|---|---|
| The lamps | innocent | they pass the test, and on Friday no output was above 0.5 |
| The instruments | innocent | Friday's readings agree with the guard |
| The small batches | innocent | the full batch got 0 of 600 as well |
| The way to the board | guilty, together with the training file | the outputs add up to 1, and the file kept only the first words |

You sign the four sigmoids and the new file, together with the notice and the guard's bell. A small white lamp now shows that the board has power, so that dark no longer means two things. On Sunday evening the fondue travels down again, behind the guard, with a lid that screws on.

**What you still do not know.** Four dangers never came together in any of the notes, so nobody has tested that. The limit of 0.5 deserves a second look for ice, because a missed warning costs more than a needless brake chain. And perhaps the hut needs no network at all. We wrote four rules by hand, such as "melting at noon and frost in the evening means ice", and they got all 1,000 notes right. That is no surprise, because we made up the readings with clear gaps. Whether the real mountain is so tidy, a winter of notes could tell.

</details>

A network answers the question that its last layer and its labels ask. So before you blame the training, say that question out loud. "Which of these is it?" sounds much like "Which of these are there?" The difference is a pot of fondue.

## What to read next

- [Post 34 - Sigmoid and binary cross-entropy](nn-034), if you chose another plan in question 5. The table at the end of its Section 7 says which exit fits which task.
- [Post 33 - Weight initialisation](nn-033), if the first losses worried you too. Its Section 7 shows how to read them.
- [Post 35 - What to read after this series](nn-035), if you want to choose your own next step. Its Section 7 starts from the data, and its case file has another place where a rule of two lines is enough.
