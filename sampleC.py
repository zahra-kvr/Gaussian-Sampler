import math

class SamplerC:
    """
    Implements recursive coset sampling to support arbitrary centers.
    """
    def __init__(self, base_sampler, b=2):
        self.base_sampler = base_sampler
        self.b = b

    def sample(self, c, k):
        # Base case
        if k == 0:
            return 0.0

        # digit = kth base-b digit of center
        digit = (self.b ** (k - 1)) * c

        # Sample from base using digit as center
        sample_b = self.base_sampler.sample(digit)
        g = (self.b ** (-k + 1)) * sample_b

        remainder = c - g
        return g + self.sample(remainder, k - 1)