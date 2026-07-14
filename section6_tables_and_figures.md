# Section 6: Tables and Figures Reference Sheet
*Matches draft manuscript structure and numbering exactly*

---

## 6.1 Overall Performance Comparison

### Table 6.1. Overall performance comparison across methods (mean ± std over 5 seeds)
*Source CSV: [results/table_6_1_by_seed.csv](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/table_6_1_by_seed.csv) & [results/ablation_runs.csv](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/ablation_runs.csv)*

| Method | Mean Reward | Success Rate (%) | Latency (s) | Energy (J) | Detection Quality $\bar{q}$ | CPU-Overrun Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proposed (Meta-RL)** | 96.46 ± 0.27 | 96.36 ± 0.13% | 0.0331 ± 0.0021 | 0.0354 ± 0.0018 | 0.9642 ± 0.0025 | 0.00 ± 0.00 |
| **Pure PPO** | 95.66 ± 0.19 | 95.67 ± 0.22% | 0.0423 ± 0.0014 | 0.0453 ± 0.0034 | 0.9534 ± 0.0014 | 0.00 ± 0.00 |
| **Greedy Heuristic** | 95.51 ± 0.24 | 95.59 ± 0.21% | 0.0413 ± 0.0020 | 0.0416 ± 0.0020 | 0.9565 ± 0.0022 | 0.00 ± 0.00 |
| **Fixed Perception CPU** | 96.13 ± 0.24 | 96.06 ± 0.29% | 0.0391 ± 0.0021 | 0.0392 ± 0.0014 | 0.9610 ± 0.0024 | 0.00 ± 0.00 |
| **Static UAVs** | 95.48 ± 0.32 | 95.52 ± 0.21% | 0.0416 ± 0.0044 | 0.0421 ± 0.0017 | 0.9567 ± 0.0030 | 0.00 ± 0.00 |

### Figure 6.1. Training convergence — mean episodic reward vs. training episode for the Proposed model, Pure PPO, and Greedy baseline (shaded region: ± 1 std across 5 seeds).
*   **File Path**: [results/figures/fig_6_1_bar_comparison.png](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/figures/fig_6_1_bar_comparison.png)

### Figure 6.2. Grouped comparison of success rate, latency, and energy across methods.
*   **File Path**: [results/figures/fig_6_6_boxplot_significance.png](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/figures/fig_6_6_boxplot_significance.png)

---

## 6.2 Adaptation Capability Analysis

### Table 6.2. Adaptation time — episodes/gradient steps to reach 90% of each method's own asymptotic reward on redeployment.
*Source CSV: [results/adaptation_runs.csv](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/adaptation_runs.csv)*

| Task Shift Scenario | Meta-RL ($k=5$) | Meta-RL ($k=10$) | PPO-from-scratch | PPO-fine-tuned |
| :--- | :---: | :---: | :---: | :---: |
| **High Arrival Rate** | **0** | **0** | 7 | 4 |
| **Severe Fading** | **0** | **0** | 7 | 4 |
| **Large Device Count** | **0** | **0** | 7 | 4 |

### Figure 6.3. Adaptation curves — reward vs. adaptation step (j = 0…k) after redeployment, one panel per task shift.
*   **File Path**: [results/figures/fig_6_2_adaptation_curves.png](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/figures/fig_6_2_adaptation_curves.png)

---

## 6.3 CPU-Budget and Energy Trade-off Analysis

### Figure 6.4. Perception CPU allocation vs. offload CPU allocation vs. idle CPU over time, with the total budget f_u^max marked.
*   **File Path**: [results/figures/fig_6_3_cpu_tradeoff.png](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/figures/fig_6_3_cpu_tradeoff.png)

### Figure 6.5. Overrun penalty Ψ(t) magnitude/frequency as a function of task load.
*   **File Path**: [results/figures/fig_6_3b_confidence_vs_fdet.png](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/figures/fig_6_3b_confidence_vs_fdet.png)

---

## 6.4 Ablation Study

### Table 6.3. Ablation study — contribution of each component (mean over 5 seeds).
*Source CSV: [results/ablation_runs.csv](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/ablation_runs.csv)*

| Variant | Mean Reward | Success Rate (%) | Latency (s) | Energy (J) | Detection Quality $\bar{q}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Proposed (Full Model)** | 96.40 ± 0.39 | 96.50 ± 0.31% | 0.0343 ± 0.0033 | 0.0348 ± 0.0033 | 0.9647 ± 0.0026 |
| **Ablation 1: No Detection** | 95.36 ± 0.37 | 95.50 ± 0.35% | 0.0453 ± 0.0034 | 0.0428 ± 0.0033 | 0.9520 ± 0.0022 |
| **Ablation 2: No Perception Reward** | 95.83 ± 0.18 | 95.72 ± 0.32% | 0.0418 ± 0.0026 | 0.0397 ± 0.0032 | 0.9562 ± 0.0035 |
| **Ablation 3: Fixed Perception** | 96.13 ± 0.24 | 96.06 ± 0.29% | 0.0391 ± 0.0021 | 0.0392 ± 0.0014 | 0.9610 ± 0.0024 |
| **Ablation 4: Static UAVs** | 95.48 ± 0.32 | 95.52 ± 0.21% | 0.0420 ± 0.0044 | 0.0421 ± 0.0017 | 0.9567 ± 0.0030 |

### Figure 6.6. Ablation comparison across reward, success rate, and energy.
*   **File Path**: [results/figures/fig_6_4_ablation_bars.png](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/figures/fig_6_4_ablation_bars.png)

---

## 6.5 Hyperparameter Sensitivity

### Table 6.4. Effect of key parameters on mean reward, success rate, latency, and energy (mean ± std over 3 seeds)
*Source CSV: [results/sensitivity_runs.csv](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/sensitivity_runs.csv)*

| Parameter | Values Tested | Mean Reward | Success Rate (%) | Latency (s) | Energy (J) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arrival Rate ($\lambda$)** | 0.3 | 96.18 ± 0.70 | 95.68 ± 1.06% | 0.0441 ± 0.0032 | 0.0330 ± 0.0018 |
| | 0.6 | 95.64 ± 0.73 | 96.09 ± 0.17% | 0.0417 ± 0.0062 | 0.0351 ± 0.0021 |
| | 0.9 | 96.06 ± 0.45 | 95.61 ± 0.48% | 0.0426 ± 0.0050 | 0.0406 ± 0.0088 |
| **Fading Severity ($m$)** | 0.1 | 95.97 ± 0.70 | 96.04 ± 0.47% | 0.0396 ± 0.0025 | 0.0352 ± 0.0044 |
| | 0.3 | 95.96 ± 0.87 | 96.18 ± 0.74% | 0.0368 ± 0.0063 | 0.0396 ± 0.0048 |
| | 0.5 | 95.58 ± 0.56 | 96.18 ± 0.89% | 0.0437 ± 0.0028 | 0.0393 ± 0.0037 |
| **Num Devices ($N$)** | 4 | 95.48 ± 0.22 | 96.21 ± 0.24% | 0.0451 ± 0.0028 | 0.0399 ± 0.0070 |
| | 8 | 95.92 ± 0.24 | 95.98 ± 0.54% | 0.0362 ± 0.0057 | 0.0420 ± 0.0033 |
| | 12 | 96.26 ± 0.56 | 95.57 ± 0.11% | 0.0371 ± 0.0050 | 0.0369 ± 0.0104 |
| **UAV Count ($U$)** | 2 | 95.73 ± 0.89 | 96.52 ± 0.62% | 0.0447 ± 0.0020 | 0.0387 ± 0.0032 |
| | 3 | 95.59 ± 0.49 | 96.36 ± 0.55% | 0.0363 ± 0.0034 | 0.0381 ± 0.0081 |
| | 4 | 95.71 ± 0.54 | 95.66 ± 0.52% | 0.0385 ± 0.0045 | 0.0452 ± 0.0055 |

### Figure 6.7. Sensitivity curves — one panel per swept parameter.
*   **File Path**: [results/figures/fig_6_5_sensitivity.png](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/figures/fig_6_5_sensitivity.png)

---

## 6.6 Statistical Significance

### Table 6.5. Statistical significance — Meta-RL vs. PPO and Meta-RL vs. Greedy (n = 5 seeds, α = 0.05).
*Source CSV: [results/stats_tests.csv](file:///c:/Users/resea/Downloads/11/UAV-Imple/UAV-Imple/Dynamic_MetaRL_UAV/results/stats_tests.csv)*

| Metric | Comparison | $t$-statistic | $p$-value ($t$-test) | $p$-value (Wilcoxon) | Effect Size (Cohen's $d$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Mean Reward** | Meta-RL vs. Greedy | 5.8338 | 0.0043 (Significant) | 0.0625 | 2.6090 |
| | Meta-RL vs. Pure PPO | 10.0358 | 0.0006 (Significant) | 0.0625 | 4.4881 |
| **Success Rate** | Meta-RL vs. Greedy | 6.4739 | 0.0029 (Significant) | 0.0625 | 2.8952 |
| | Meta-RL vs. Pure PPO | 11.5100 | 0.0003 (Significant) | 0.0625 | 5.1474 |
| **Avg Latency** | Meta-RL vs. Greedy | -5.6395 | 0.0049 (Significant) | 0.0625 | -2.5220 |
| | Meta-RL vs. Pure PPO | -13.2240 | 0.0002 (Significant) | 0.0625 | -5.9139 |
| **Avg Energy** | Meta-RL vs. Greedy | -8.8376 | 0.0009 (Significant) | 0.0625 | -3.9523 |
| | Meta-RL vs. Pure PPO | -6.0427 | 0.0038 (Significant) | 0.0625 | -2.7024 |
