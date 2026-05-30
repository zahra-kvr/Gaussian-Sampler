import math
import random
from gaussian import normalize

class BaseSampler:
    """
    Standard base sampler using inverse transform sampling (CDF lookup).
    """
    def __init__(self, s0, B, center=0.0):
        self.s0 = s0
        self.B = B
        self.center = center
        
        # We must center our support search around the rounded center.
        # Otherwise, if center is far from 0, the support bounds [-B, B] 
        # won't capture any non-negligible probability density.
        c_round = int(round(center))
        self.support = list(range(c_round - B, c_round + B + 1))
        
        # Precompute the probabilities for our target center
        self.p = []
        for x in self.support:
            prob = math.exp(-math.pi * ((x - self.center) ** 2) / (self.s0 ** 2))
            self.p.append(prob)
            
        self.p = normalize(self.p)
        
        # Build the cumulative distribution table
        self.cdf = []
        current_sum = 0.0
        for prob in self.p:
            current_sum += prob
            self.cdf.append(current_sum)
            
    def sample(self):
        u = random.random()
        for i, val in enumerate(self.cdf):
            if val >= u:
                return self.support[i]
        # Fallback return to catch potential float precision edge cases
        return self.support[-1]


class BufferedBaseSampler:
    """
    Implements the Offline/Online split described in Step 8.
    Buffers precomputed samples to keep online sampling fast.
    """
    def __init__(self, s0, B, buffer_size=10000):
        self.s0 = s0
        self.B = B
        self.buffer_size = buffer_size
        self.buffers = {}
        self.samplers = {}

    def get_sampler_key(self, center):
        # We round centers slightly to prevent floating point key issues in dictionary lookup
        key = round(float(center), 6)
        if key not in self.samplers:
            self.samplers[key] = BaseSampler(self.s0, self.B, center=key)
            self.buffers[key] = []
        return key

    def precompute(self, centers):
        # Offline Phase: warm up buffers with a cache of samples
        for c in centers:
            key = self.get_sampler_key(c)
            self.buffers[key] = [self.samplers[key].sample() for _ in range(self.buffer_size)]

    def sample(self, center):
        # Online Phase: draw a sample from buffer, or generate one on-the-fly if empty
        key = self.get_sampler_key(center)
        if not self.buffers[key]:
            self.buffers[key] = [self.samplers[key].sample() for _ in range(self.buffer_size)]
        return self.buffers[key].pop()