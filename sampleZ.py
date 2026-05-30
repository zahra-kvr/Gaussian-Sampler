import math
from utils import randomized_round

class SamplerZ:
    """
    Final integrated sampler linking SampleI, SampleC, and randomized rounding.
    """
    def __init__(self, sampler_i, sampler_c, max_depth, s_bar, s_max, k, b=2):
        self.sampler_i = sampler_i
        self.sampler_c = sampler_c
        self.max_depth = max_depth
        self.s_bar = s_bar   # Variance parameters generated from SampleI(max_depth)
        self.s_max = s_max   # Variance parameters of SampleC
        self.k = k           # Digits precision
        self.b = b           # Base size
        self.precision = b ** k

    def sample(self, c, s):
        x = self.sampler_i.sample(self.max_depth)

        # K = sqrt((s^2 - s_bar^2) / s_max^2)
        # Using max(0, val) to ensure float precision differences don't yield a negative value
        val = (s**2 - self.s_bar**2) / (self.s_max**2)
        K = math.sqrt(max(0.0, val))

        c_prime = randomized_round(c + K * x, self.precision)
        y = self.sampler_c.sample(c_prime, self.k)
        return y