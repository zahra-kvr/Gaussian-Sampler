import math
from collections import Counter

def total_variation(P, Q):
    # Sum over both support domains
    keys = set(P.keys()).union(set(Q.keys()))
    tv = 0.0
    for x in keys:
        tv += abs(P.get(x, 0.0) - Q.get(x, 0.0))
    return tv / 2.0

def max_log_distance(P, Q):
    max_val = 0.0
    keys = set(P.keys()).union(set(Q.keys()))
    for x in keys:
        p_x = P.get(x, 0.0)
        q_x = Q.get(x, 0.0)
        if p_x > 0.0 and q_x > 0.0:
            val = abs(math.log(p_x / q_x))
            if val > max_val:
                max_val = val
    return max_val

def kl_divergence(P, Q):
    kl = 0.0
    for x, p_x in P.items():
        if p_x > 0.0:
            q_x = Q.get(x, 0.0)
            if q_x > 0.0:
                kl += p_x * math.log(p_x / q_x)
    return kl

def empirical_distribution(samples):
    counts = Counter(samples)
    total = len(samples)
    return {x: counts[x] / total for x in counts}