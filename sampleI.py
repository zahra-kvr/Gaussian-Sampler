import math

class SamplerI:
    """
    Implements the SampleI algorithm for scaling up variance using recursive convolution.
    """
    def __init__(self, base_sampler, max_depth, s0, eta=0.9):
        self.base_sampler = base_sampler
        self.max_depth = max_depth
        self.s0 = s0
        self.eta = eta
        
        # Arrays to hold precomputed standard deviation values and convolution coefficients
        self.s = [0.0] * (max_depth + 1)
        self.z = [0] * (max_depth + 1)
        
        self.s[0] = s0
        for i in range(1, max_depth + 1):
            # z[i] is floor(s[i-1] / (sqrt(2)*eta))
            self.z[i] = math.floor(self.s[i-1] / (math.sqrt(2) * self.eta))
            if self.z[i] < 1:
                self.z[i] = 1 # Avoid crash if standard deviation becomes too small
                
            # s[i]^2 = (z[i]^2 + max(z[i]-1, 1)^2) * s[i-1]^2
            term_max = max(self.z[i] - 1, 1)
            self.s[i] = math.sqrt((self.z[i]**2 + term_max**2) * (self.s[i-1]**2))

    def sample(self, i):
        # Base case
        if i == 0:
            return self.base_sampler.sample(0.0)
            
        x1 = self.sample(i - 1)
        x2 = self.sample(i - 1)
        
        # Convolution step: y = z_i * x1 + max(1, z_i - 1) * x2
        y = self.z[i] * x1 + max(1, self.z[i] - 1) * x2
        return y