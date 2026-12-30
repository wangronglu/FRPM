# MATLAB Code for "Functional Regression on Product Manifolds with Application to Continuous Brain Connectivity"

This repository contains the MATLAB code accompanying the paper **"Functional Regression on Product Manifolds with Application to Continuous Brain Connectivity"**.

## Environment

The code has been written and executed in **MATLAB R2025a**.

## Files

### Main method (FRPM)

- **`simu_n300_nsr20_FRPM.m`** — Full MATLAB script for conducting simulation experiments of the proposed FRPM method under sample size `n = 300` and noise-to-signal ratio `nsr = 20%`. It covers the entire process of data generation, sequential initialization, model fitting and tuning across 50 simulations, and specifies all parameters used in the proposed algorithms.

- **`FRPM_seq_ini.m`** — MATLAB function implementing **Algorithm 2 (Sequential Initialization)** in the paper.

- **`estimate_single_compo.m`** — MATLAB function for fitting the data with a single-component FRPM when the selected number of components from `FRPM_seq_ini` is `K = 1`.

- **`estimate_multi_compo.m`** — MATLAB function for fitting the data with a multi-component FRPM when the selected number of components is `K > 1`. It implements **Algorithm 1** in the paper.

### Competitive methods

- **`simu_n300_nsr20_Bspline.m`** — Full MATLAB script for simulation experiments using the 2D B-spline method.
- **`simu_n300_nsr20_Haar.m`** — Full MATLAB script for simulation experiments using the 2D wavelet method.
- **`simu_n300_nsr50_2DFPCR.m`** — Full MATLAB script for simulation experiments using the 2D-FPCR method.

These simulations are conducted under sample size `n = 300` and `nsr = 20%`, using the same data generating process and train–test split mechanism as in `simu_n300_nsr20_FRPM.m`.

## Usage

1. Open MATLAB (R2025a recommended) and set the current folder to this repository.
2. Run `simu_n300_nsr20_FRPM.m` to reproduce the simulation results for the proposed FRPM method.
3. Run the corresponding script (`simu_n300_nsr20_Bspline.m`, `simu_n300_nsr20_Haar.m`, or `simu_n300_nsr50_2DFPCR.m`) to reproduce the results for each competitive method.
4. To reproduce simulation results for different sample sizes or noise levels, set `n = 200` or `nsr = 50%` in these scripts.

