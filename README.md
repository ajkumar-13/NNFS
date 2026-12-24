# Neural Networks from Scratch

A series of 35 posts that builds a neural network by hand in Python and NumPy, with no framework and no automatic differentiation. Every piece of a multi-layer perceptron is written from first principles: the neuron and the dense layer, the forward pass, ReLU and softmax, categorical cross-entropy, the calculus that backpropagation needs, the backward pass of every component, six optimisers from plain gradient descent to Adam, generalisation and validation, L1 and L2 penalties, dropout, mini-batching, weight initialisation, and the sigmoid with binary cross-entropy. Four projects then put the same classes to work on real data.

It is the entry point of the family's neural-network series: *Convolutional Neural Networks from Scratch* and *Recurrent Neural Networks from Scratch* both start where this one ends.

## What you will build

- `Layer_Dense`, `Activation_ReLU`, and `Activation_Softmax`, each with a forward and a backward pass, and the loss classes that score them.
- `Activation_Softmax_Loss_CategoricalCrossentropy`, whose backward pass reduces to $(\hat{\mathbf{y}} - \mathbf{y})/N$, derived step by step from the chain rule.
- Six optimisers on one shared contract: gradient descent, learning-rate decay, momentum, AdaGrad, RMSProp, and Adam.
- L1 and L2 regularisation and `Layer_Dropout`, with the switch between training and evaluation in place.
- A mini-batch training loop, He and Glorot initialisation, and a sigmoid output with binary cross-entropy for two-class problems.

## The posts

### Part I - Foundations

After this part you can code a neuron and a layer, predict the shape of any `np.dot`, and apply NumPy's reduction and broadcasting rules without running the code.

1. [Neurons and layers](nn-001)
2. [NumPy and the dot product](nn-002)
3. [Stacking layers and the forward pass](nn-003)
4. [The Dense layer class and spiral data](nn-004)
5. [Array summation, keepdims, and broadcasting](nn-005)

### Part II - Activations and forward pass

After this part you have a complete forward pass from inputs to class probabilities.

6. [Activation functions: ReLU and Softmax](nn-006)
7. [Coding the complete forward pass](nn-007)

### Part III - Loss and optimisation

After this part you can score a batch with cross-entropy and accuracy, and say why random search cannot train a network.

8. [Loss: categorical cross-entropy](nn-008)
9. [Introduction to optimisation](nn-009)

### Part IV - Calculus for backpropagation

After this part you can differentiate the functions a network uses, read a gradient component by component, and apply the chain rule to a composition of any depth. No calculus is assumed before it.

10. [Derivatives, partial derivatives, and gradients](nn-010)
11. [The chain rule](nn-011)

### Part V - Backpropagation

After this part every component has a backward pass, and you can derive the three dense-layer gradients and the combined softmax and cross-entropy gradient yourself.

12. [Backpropagation through a single neuron](nn-012)
13. [Backpropagation through a layer of neurons](nn-013)
14. [Matrices in backpropagation](nn-014)
15. [Gradients with respect to inputs](nn-015)
16. [Coding backpropagation](nn-016)
17. [Backpropagation through activation functions](nn-017)
18. [Backpropagation through the loss function](nn-018)
19. [Softmax derivatives and the combined backward pass](nn-019)
20. [Assembling full backpropagation](nn-020)
21. [Coding the full backpropagation](nn-021)

### Part VI - Optimisers

After this part you have six optimisers and can say what each one fixes in the one before it.

22. [Gradient-descent optimiser](nn-022)
23. [Learning-rate decay](nn-023)
24. [Momentum](nn-024)
25. [AdaGrad](nn-025)
26. [RMSProp](nn-026)
27. [Adam](nn-027)

### Part VII - Generalisation and regularisation

After this part you can measure the gap between training and test performance, choose hyperparameters without touching the test set, and add L1, L2, or dropout and measure what each does to the gap.

28. [Generalisation and testing](nn-028)
29. [Validation and hyperparameter tuning](nn-029)
30. [L1 and L2 regularisation](nn-030)
31. [Dropout](nn-031)

### Part VIII - Practical training and extensions

After this part you train with mini-batches, initialise for the activation you use, solve two-class problems, and know what convolution, recurrence, attention, and normalisation each add to this stack.

32. [Mini-batching](nn-032)
33. [Weight initialisation](nn-033)
34. [Sigmoid and binary cross-entropy](nn-034)
35. [What to read after this series](nn-035)

## The projects

- [MNIST from scratch](nn-p01): handwritten digits with a two-hidden-layer network, Adam, L2, dropout, and mini-batches; from seed 0 it classifies 9,800 of the 10,000 test images correctly, 98.00 percent.
- [Binary classifier on two moons](nn-p02): sigmoid and binary cross-entropy on a two-dimensional problem whose decision boundary can be drawn; from seed 0 it classifies all 200 held-out points correctly at noise 0.1.
- [Fashion-MNIST with the same network](nn-p03): the MNIST network, unchanged, on clothing images, and where it fails; from seed 0 it reaches 87.12 percent, 8,712 of the 10,000 test images.
- [California housing regression](nn-p04): the first regression, with mean squared error and a standardised target; from seed 0 it reaches $R^2 = 0.8231$ on the test fold, with an RMSE of 49,222 dollars.

## Before you start

You need to be able to write a Python list, call a function, and use a `for` loop. Nothing else is assumed: NumPy is introduced from its first function, and the calculus (derivatives, partial derivatives, the chain rule) is taught in Part IV from zero. Readers who already use a framework can start at Part II, but should not skip Part V. Everything runs on a laptop CPU.

## How a post is organised

Each post opens with a short summary, the prerequisites, and what you will be able to do afterwards, and then with a scene from everyday life that leads to its question. If you are in a hurry, a panel at the top gives you the whole post in one minute. The numbered sections go from the question to the code, and trace the shape of each array before the code that produces it. Problems and tips stand at the step where they matter, and questions along the way let you predict a result or find a mistake. Longer output and side matters wait behind a click. Each post closes with a short case to solve, the common pitfalls, further reading, and what to read next. The series website shows a bank of further questions beside each post, with hints and worked explanations.

## What is measured

- From post 04 to post 31 every network is run on the same data: the spiral dataset, three classes of 100 points in two dimensions, from the `nnfs` package with its fixed seed. Post 09 adds the package's vertical dataset once, as an easy contrast.
- Part VI trains all six optimisers on one setup (the spiral data, a $2 \to 64 \to 3$ network, 10,001 epochs, the same initial weights), so the rows of its comparison differ only in the optimiser. On the documented seed plain gradient descent ends at 64.7 percent training accuracy, momentum at 95.7, AdaGrad at 84.0, RMSProp at 90.0, and Adam at 96.3; other seeds order the optimisers differently, and over ten seeds no ranking of the last four holds ([post 27](nn-027)).
- Part VII measures each regulariser by the gap between training accuracy and accuracy on a fresh draw from the same spiral generator.
- Each project's README reports the test result its documented run prints.

## The code

Pure Python and NumPy, plus the `nnfs` package, which supplies `spiral_data` and a fixed seed. There is no library to install: the classes are written in the posts, and each project carries its own copy in `src/<package>/nn.py`.

```text
posts/NN-slug/   the post (index.md), its figures, and the scripts it runs (snippets/)
projects/        four applied projects, each a package under src/ with tests, docs, and a locked environment
poster/          the whole series on one page, light and dark
```

The [poster](poster/one-page-of-neural-networks-from-scratch.svg) sets out the series in eight panels on one A2 sheet.

Every script a post names opens in that post's code panel: press Run and it prints the numbers the post quotes. Everything runs on a laptop CPU. The projects use a locked environment with Python 3.13 and NumPy 2.3.5, the only third-party package a project imports. Nothing is downloaded implicitly: the MNIST, Fashion-MNIST, and California housing projects each fetch their data with one script, which keeps a file only if its SHA-256 is the expected one, and the two-moons data are generated. No project uses scikit-learn. Each project's README gives its own commands.
