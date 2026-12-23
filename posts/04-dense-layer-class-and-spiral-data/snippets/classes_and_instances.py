"""One class, two instances, and what self refers to.

Both dogs come from the same class. Look at the second line of the output: one dog has a new name, and
the other one keeps its own.
"""


class Dog:
    def __init__(self, name):
        self.name = name

a = Dog("Buddy")    # __init__ runs with self = a, name = "Buddy"
b = Dog("Lucy")     # __init__ runs again with self = b, name = "Lucy"
print(a.name, b.name)   # "Buddy Lucy"

a.name = "Rex"          # change one instance
print(a.name, b.name)   # "Rex Lucy": b is untouched
