"""One neuron with three inputs, with every product written out.

Each input is multiplied by the weight at the same position. The bias is added once, at the end.
"""
inputs = [1, 2, 3]
weights = [0.2, 0.8, -0.5]
bias = 2

output = (inputs[0] * weights[0]
          + inputs[1] * weights[1]
          + inputs[2] * weights[2]
          + bias)

print(output)
