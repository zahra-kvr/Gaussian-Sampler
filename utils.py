import math
import random

def randomized_round(c, precision):
    # Scale center parameter to map digits to fractional boundaries
    scaled = c * precision
    lower_scaled = math.floor(scaled)
    upper_scaled = math.ceil(scaled)
    
    # If the center lies exactly on a boundary, skip the randomized step
    if lower_scaled == upper_scaled:
        return lower_scaled / precision
        
    lower = lower_scaled / precision
    upper = upper_scaled / precision
    
    # Linear interpolation for probability weight
    p = (c - lower) / (upper - lower)
    
    if random.random() < p:
        return upper
    else:
        return lower