import math

# Basic continuous Gaussian evaluation function: exp(-pi * x^2 / s^2)
def rho_s(x, s):
    return math.exp(-math.pi * (x ** 2) / (s ** 2))

# Discrete Gaussian weight of x given standard deviation s and center c
def discrete_gaussian_probability(x, s, c):
    return rho_s(x - c, s)

def normalize(probabilities):
    total = sum(probabilities)
    # Avoid crashing on division by zero if all probabilities are tiny
    if total == 0.0:
        return [0.0] * len(probabilities)
    return [p / total for p in probabilities]

# Tail bound equation exp(-pi * B^2 / s^2) from step 1
def gaussian_tail_bound(B, s):
    return math.exp(-math.pi * (B ** 2) / (s ** 2))