import time
import random
import math
import numpy as np
from sampleB import BaseSampler, BufferedBaseSampler
from sampleI import SamplerI
from sampleC import SamplerC
from sampleZ import SamplerZ
from metrics import empirical_distribution, total_variation, max_log_distance, kl_divergence
import plots

def run_experiment_1():
    print("\n--- Running Experiment 1: Base Sampler Validation ---")
    s0, B, c, N = 3.0, 12, 0.0, 50000
    
    sampler = BaseSampler(s0, B, c)
    samples = [sampler.sample() for _ in range(N)]
    emp = empirical_distribution(samples)
    
    support = list(range(-B, B + 1))
    theo_raw = {x: math.exp(-math.pi * ((x - c) ** 2) / (s0 ** 2)) for x in support}
    total = sum(theo_raw.values())
    theo = {x: p / total for x, p in theo_raw.items()}
    
    tv = total_variation(emp, theo)
    mld = max_log_distance(emp, theo)
    kl = kl_divergence(emp, theo)
    
    print(f"  TV Distance: {tv:.5f}")
    print(f"  Max-Log Distance: {mld:.5f}")
    print(f"  KL Divergence: {kl:.5e}")
    
    plots.plot_exp1(samples, theo, support)

def run_experiment_2():
    print("\n--- Running Experiment 2: Variance Growth vs Depth ---")
    s0, B, eta, max_depth, N = 1.5, 6, 0.9, 3, 10000
    
    # Pre-buffering samples for the recursions to run faster
    buf_base = BufferedBaseSampler(s0, B, buffer_size=30000)
    sampler_i = SamplerI(buf_base, max_depth, s0, eta)
    
    depths = list(range(max_depth + 1))
    emp_vars, theo_vars = [], []
    
    for d in depths:
        samples = [sampler_i.sample(d) for _ in range(N)]
        emp_v = np.var(samples)
        emp_vars.append(emp_v)
        
        # Theoretical Variance = s_i^2 / (2 * pi)
        theo_v = (sampler_i.s[d] ** 2) / (2 * math.pi)
        theo_vars.append(theo_v)
        print(f"  Depth {d}: s_i = {sampler_i.s[d]:.3f} | Empirical Var = {emp_v:.4f}, Theoretical Var = {theo_v:.4f}")
        
    plots.plot_exp2(depths, emp_vars, theo_vars)

def run_experiment_3():
    print("\n--- Running Experiment 3: Max-Log Distance vs Depth ---")
    s0, B, eta, max_depth, N = 1.5, 6, 0.9, 3, 15000
    
    buf_base = BufferedBaseSampler(s0, B, buffer_size=40000)
    sampler_i = SamplerI(buf_base, max_depth, s0, eta)
    
    depths = list(range(max_depth + 1))
    mlds = []
    
    for d in depths:
        samples = [sampler_i.sample(d) for _ in range(N)]
        emp = empirical_distribution(samples)
        
        s_i = sampler_i.s[d]
        b_range = int(math.ceil(4 * s_i))
        support = list(range(-b_range, b_range + 1))
        
        theo_raw = {x: math.exp(-math.pi * (x**2) / (s_i**2)) for x in support}
        total = sum(theo_raw.values())
        theo = {x: p / total for x, p in theo_raw.items()}
        
        mld = max_log_distance(emp, theo)
        mlds.append(mld)
        print(f"  Depth {d}: Max-Log Distance = {mld:.4f}")
        
    plots.plot_exp3(depths, mlds)

def run_experiment_4():
    print("\n--- Running Experiment 4: Multi-Center Histograms ---")
    s0, B, b, k, N = 1.5, 6, 2, 4, 15000
    
    buf_base = BufferedBaseSampler(s0, B, buffer_size=40000)
    buf_base.precompute([0.0, 1.0]) # Warm up common base binary digits
    
    sampler_c = SamplerC(buf_base, b)
    centers = [0.0, 0.25, 0.5, 0.75]
    centers_data = {}
    
    for c in centers:
        samples = [sampler_c.sample(c, k) for _ in range(N)]
        centers_data[c] = samples
        print(f"  Center {c}: sample mean is {np.mean(samples):.4f}")
        
    plots.plot_exp4(centers_data)

def run_experiment_5():
    print("\n--- Running Experiment 5: Timing Analysis of SampleZ ---")
    s0, B, eta, max_depth, b, k, N = 1.5, 6, 0.9, 3, 2, 4, 5000
    
    buf_base = BufferedBaseSampler(s0, B, buffer_size=50000)
    buf_base.precompute([0.0, 1.0])
    
    sampler_i = SamplerI(buf_base, max_depth, s0, eta)
    sampler_c = SamplerC(buf_base, b)
    
    s_bar = sampler_i.s[max_depth]
    s_max = s0 * math.sqrt(4.0 / 3.0) # Base-2 standard deviation scaling limit
    
    sampler_z = SamplerZ(sampler_i, sampler_c, max_depth, s_bar, s_max, k, b)
    runtimes = []
    
    for _ in range(N):
        # Generate random inputs to test execution speed variance
        c = random.uniform(-4.0, 4.0)
        s = random.uniform(s_bar + 0.5, s_bar + 10.0)
        
        t0 = time.perf_counter()
        _ = sampler_z.sample(c, s)
        t1 = time.perf_counter()
        runtimes.append(t1 - t0)
        
    print(f"  Runtimes: Mean = {np.mean(runtimes):.6e}s, Std Dev = {np.std(runtimes):.6e}s")
    plots.plot_exp5(runtimes)

def run_experiment_6():
    print("\n--- Running Experiment 6: Truncation Error Analysis ---")
    s0, c, N = 3.0, 0.0, 30000
    
    # High truncation bound acts as accurate reference distribution
    ref_sampler = BaseSampler(s0, B=25, center=c)
    ref_samples = [ref_sampler.sample() for _ in range(N)]
    ref_dist = empirical_distribution(ref_samples)
    
    bounds = list(range(1, 11))
    tvs, max_logs = [], []
    
    for B in bounds:
        sampler = BaseSampler(s0, B, c)
        samples = [sampler.sample() for _ in range(N)]
        emp = empirical_distribution(samples)
        
        tv = total_variation(emp, ref_dist)
        mld = max_log_distance(emp, ref_dist)
        tvs.append(tv)
        max_logs.append(mld)
        print(f"  B = {B}: TV = {tv:.5f}, Max-Log = {mld:.5f}")
        
    plots.plot_exp6(bounds, tvs, max_logs)