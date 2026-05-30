# Micciancio-Walter Discrete Gaussian Sampler

A Python implementation of the constant-time recursive discrete Gaussian sampler described by Daniele Micciancio and Michael Walter (CRYPTO 2017).

## Mathematical Background

Lattice-based cryptographic schemes rely on high-fidelity sampling from discrete Gaussian distributions. Standard sampling techniques like rejection sampling have variable loop iteration limits, leaking private key material through timing side channels.

The Micciancio-Walter algorithm resolves this vulnerability by combining three components:
1. **`SampleB` (Base Sampler):** A standard inverse transform sampler using a small, fixed standard deviation $s_0$ and discrete centers.
2. **`SampleI` (Variance Expansion):** Recursively increases the variance using convolutions of independent Gaussians:
   $$y = z_i \cdot x_1 + \max(1, z_i - 1) \cdot x_2$$
3. **`SampleC` (Coset Sampler):** Computes digit-by-digit fractional updates in base $b$ (here, $b=2$) to support arbitrary shifting of the center parameter.

Combined under `SampleZ`, these algorithms output constant-time samples centered at $c$ with standard deviation $s$ through the assistance of randomized rounding.

## Project Structure

* **`main.py`:** Standard driver file. Runs simulations sequentially.
* **`gaussian.py`:** Simple primitives (normalizing probabilities, continuous Gaussian weights).
* **`sampleB.py`:** Contains base sampler `BaseSampler` and `BufferedBaseSampler` for offline/online speed improvements.
* **`sampleI.py`:** Handles recursive variance expansion.
* **`sampleC.py`:** Digits recursion for decimal center scaling.
* **`sampleZ.py`:** Full integrated sampler.
* **`metrics.py`:** Statistical distance utilities (Total Variation, Max-Log distance, KL Divergence).
* **`experiments.py`:** Empirical verification routines.
* **`plots.py`:** Charting logic utilizing matplotlib.
* **`utils.py`:** Simple randomized rounding code.

## Getting Started

1. Install requirements:
   ```bash
   pip install numpy matplotlib