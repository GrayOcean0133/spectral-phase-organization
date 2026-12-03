# Spectral Phase Organization in Neural Network Weights: An Exploratory Study of Latent Structures

**神经网络权重中的频谱相位组织：潜在结构的探索性研究**

A minimal 3-6-2 network with fully hand-written backpropagation, observed step by step in the complex frequency domain.
一个用全手写反向传播训练的 3-6-2 网络，在复频域中逐步观测。

---

## Abstract / 摘要

**English.** This repository is a fully transparent experiment platform for a single, narrow question: *how is the phase of a training trajectory's spectrum organized across the weights, biases, gradients and node states of a small neural network?* The network has 38 parameters, is trained with single-sample SGD in `float64`, and every parameter, gradient and node state is recorded at each of 10,000 steps. The complete complex FFT of each of the 104 mechanistic channels is computed — never `rfft` — so real and imaginary parts are preserved. Phase organization is measured by an amplitude-weighted phase coherence, turned into an ordering by average-linkage clustering with optimal leaf ordering, and reported together with complex SVD, effective rank, spectral/phase entropy, and a set of controls (seeds, learning rates, initialization, shuffled labels, hidden-unit permutation). On the default run the 104 channels form 22 phase-coherent clusters at a 0.9 threshold, adjacent-row coherence rises from 0.14 to 0.92, and the complex spectra occupy an effective rank of ≈2.5. The study is descriptive: it does not claim that spectral phase encodes logic, truth values, or any semantics.

**中文.** 本仓库是一个完全透明的实验装置，只回答一个范围很窄的问题：*在一个小型神经网络的权重、偏置、梯度与节点状态之间，训练轨迹频谱的相位是如何组织的？* 网络只有 38 个参数，使用 `float64` 单样本 SGD 训练；在 10000 个训练步的每一步，所有参数、梯度与节点状态都被完整记录。对 104 个机制层通道分别计算**完整复数 FFT**（从不使用 `rfft`），实部与虚部全部保留。相位组织用振幅加权的相位一致性度量，再通过 average-linkage 层次聚类 + 最优叶序转成行序，并与复 SVD、有效秩、谱熵/相位熵以及一组对照实验（随机种子、学习率、初始化、随机标签、隐藏单元置换）一起报告。默认 run 中，104 个通道在阈值 0.9 下形成 22 个相位一致簇，相邻行一致性由 0.14 提升到 0.92，复频谱的有效秩约为 2.5。本研究是描述性的：**不主张**频谱相位编码了逻辑、真值或任何语义。

---

## 1. What this repository is — and is not / 本仓库是什么，不是什么

**Is / 是**

- A reproducible, numerically validated observation instrument: explicit forward pass, explicit backpropagation, explicit parameter update, no autograd.
- A complete time-series record of a training run: `traces.npz` contains every intermediate quantity, so any figure or statistic can be recomputed from it.
- A set of spectral statistics over those records: full complex FFT, phase coherence, circular statistics, complex SVD, entropies, clustering, and controls.

**Is not / 不是**

- It does not prove or disprove any hypothesis about "non-Boolean logic".
- It does not assign meaning to the imaginary part; the imaginary axis is only an independent mathematical observation window.
- It does not introduce extra network structures, optimizer tricks, or data preprocessing to make a pattern appear.
- It does not claim that a low effective rank or a phase cluster is a "latent structure" in any semantic sense. Cluster counts are threshold-dependent and vary across seeds (Section 5.2).

---

## 2. Repository layout / 目录

```
.
├── config.py          configuration (dataclass + JSON overrides + validation)
├── dataset.py         colour sampling, label rule, tie rejection, normalisation
├── network.py         forward / cross-entropy / backward / update (all explicit)
├── observer.py        step-by-step recorder + fixed probe inputs
├── fourier.py         full-sequence complex FFT window (not part of the network)
├── train.py           training loop, time-axis bookkeeping, npz/json output
├── visualize.py       panels A–F, whole-network heatmaps G–J, optional STFT
├── analysis/
│   ├── observables.py 104 mechanistic channels, 8 functional probe margins, time views
│   ├── spectral.py    entropies, complex SVD, effective rank (also over time)
│   ├── circular.py    phase coherence, circular statistics, masked clustering
│   └── ensemble.py    reduced feature vectors for control runs
├── analyze.py         analysis CLI: spectra, entropies, SVD, coherence, controls
├── tests.py           13 mathematical correctness checks (`python tests.py`)
├── main.py            training CLI entry point
├── requirements.txt
├── CITATION.cff        citation metadata
├── runs/default/      the recorded study: traces, figures, analysis artifacts
├── LICENSE            MIT
└── README.md
```

---

## 3. The system / 系统

### 3.1 Network and data / 网络与数据

| Layer | Shape | Activation |
| --- | --- | --- |
| input | `x (3,)` | — |
| hidden | `W1 (6, 3)`, `b1 (6,)` | ReLU |
| output | `W2 (2, 6)`, `b2 (2,)` | Softmax |

Trainable parameters: `6·3 + 6 + 2·6 + 2 = 38`.

- Input `X = [R, G, B]`, integer channels in `[0, 255]`; `G` is irrelevant to the rule but deliberately kept.
- Label: `R > B → [1, 0]`, `R < B → [0, 1]`; ties `R = B` are rejected by rejection sampling.
- The true decision boundary is `R − B = 0`; the continuous margin `S(X) = R − B` is used for evaluation only, never as an input feature.
- Train and test sets are generated independently from seed-derived random streams. Defaults: 2048 train, 2000 test.
- Input normalisation `x = RGB / 255` by default; `--no-normalize` disables it.

前向、交叉熵、反向与更新全部显式写在与数学公式一一对应的代码里，没有自动微分。全部计算为 `float64`。

### 3.2 What is recorded / 记录内容

Every step records 104 **mechanistic** channels:

| Group | Count | Contents |
| --- | --- | --- |
| parameters | 38 | `W1, b1, W2, b2` |
| gradients | 38 | `dW1, db1, dW2, db2` |
| node states & loss | 28 | `X(3), z1(6), a1(6), z2(2), p(2), delta1(6), delta2(2), loss(1)` |

and 8 **functional** channels: the probe margin `p(red) − p(blue)` for 8 fixed probe colours that all satisfy `R ≠ B` and cover both classes and several `G` values. The probe forward pass runs **after** each parameter update and never influences training.

104 个机制层通道 + 8 个功能层通道。功能层描述"网络算出了什么"，机制层描述"它存在哪里"，两者可以有不同的结构。

### 3.3 Time alignment / 时间对齐

`T = 10000`, step `t = 0 … T−1`:

```
params[t] --forward--> states[t] --backward--> grads[t] --update--> params[t+1]
```

- `W1/b1/W2/b2` have shape `(T+1, …)`; index `[t]` is the parameter **before** update `t`, `[0]` is the initialization.
- `dW1/.../delta2` have shape `(T, …)` and belong to step `t`.
- `probe_*` has shape `(T+1, 8, …)` and is evaluated with the parameters **after** update `t`.

`tests.py` re-runs the forward pass, the backward pass and the probe pass from the stored parameters and checks bit-for-bit equality.

---

## 4. Spectral phase metrics / 频谱相位指标

### 4.1 Full complex FFT / 完整复数 FFT

For a recorded series `s(t)`, `t = 0 … T−1`:

```
F(k) = Σ_t s(t) · exp(−2πikt/T),      k = 0 … T−1
```

- Implemented with `numpy.fft.fft(..., axis=0)`, output `complex128`; **`rfft` is never used**, so negative frequencies and conjugate structure are kept.
- `Re F`, `Im F`, `|F|` and `arg F` are all retained.
- No smoothing, filtering, detrending, dimensionality reduction or other preprocessing is applied to the raw series. The dominance of the DC (drift) component is a true property of the data, not a plotting defect.
- `fftshift` is used for display ordering only; saved spectra are unshifted.
- Spectra are not stored on disk: they are a deterministic function of `traces.npz` and can be rebuilt at any time.

### 4.2 Phase coherence / 相位一致性

For two channels `a, b` with amplitude spectra `A = |F|` and phases `φ = arg F`:

```
s(a, b) = Σ_k A_a(k)·A_b(k)·cos(φ_a(k) − φ_b(k))
          ─────────────────────────────────────────
                Σ_k A_a(k)·A_b(k)
```

- Identical to the per-bin normalised cross-spectrum `Re(F_a·conj(F_b)) / (|F_a|·|F_b|)`, weighted by amplitude; values in `[−1, 1]`.
- Amplitude weighting matters: bins with no energy must not contribute, otherwise numerical noise would average random phases into the similarity.
- **`k = 0` is excluded when computing the ordering.** DC phase is only `0` or `π` (the sign of `Σ_t s(t)`), and keeping it would collapse every pair to `sign_a·sign_b`. The DC column is still drawn in the figures.
- In the default run the four strongest non-DC bins carry only 4.9% of the total weight, so the ordering is not dictated by a single frequency.

### 4.3 Ordering / 行序

The 104×104 coherence matrix is converted to a distance `1 − s`, then ordered by **average-linkage hierarchical clustering + optimal leaf ordering**. The result is a permutation, not a re-weighting: no cell value, colour range or scaling changes. The same order is shared by heatmaps G/H/I/J, so row *i* is the same channel in all four.

### 4.4 Effective rank and entropies / 有效秩与熵

With singular values `σ_i` of the complex channel-by-frequency matrix and `p_i = σ_i² / Σ_j σ_j²`:

```
r_eff = exp( −Σ_i p_i · log p_i )
```

Spectral entropy and phase entropy are computed per channel and normalised to `[0, 1]`. All statistics are computed twice: on the 104 mechanistic channels and on the 8 functional probe margins.

---

## 5. Results — default run / 结果（默认 run）

Configuration: seed 42, 10000 steps, learning rate 0.01, `he_normal` init, normalised inputs.
Loss `0.726004 → 0.019486`; train accuracy `0.9771`; independent test accuracy `0.9775`; all 45 misclassified test samples satisfy `|R − B| ≤ 11`.

### 5.1 Core numbers / 核心数值

| Quantity | Mechanistic (104 ch) | Functional (8 probe margins) |
| --- | --- | --- |
| effective rank `r_eff` (raw) | **2.47** | **1.02** |
| `r_eff` (detrend) | 2.10 | 1.20 |
| `r_eff` (first difference) | 2.00 | 1.34 |
| `r_eff` (z-score) | 6.17 | 1.17 |
| phase-coherent clusters at `s ≥ 0.9` (raw) | **22** | 2 |
| largest cluster share | 0.173 | 0.500 |
| adjacent-row coherence (raw) | **0.921** | 0.714 |
| ARI vs. parameter/gradient/node grouping | 0.192 | — |
| NMI vs. parameter/gradient/node grouping | 0.576 | — |
| median spectral entropy | 0.952 | 0.416 |
| median phase entropy | 0.9995 | 0.796 |

Reading:

- The raw ordering raises mean adjacent-row coherence from 0.14 to **0.92**, so strong phase-coherent families do exist.
- But the number of families is threshold-dependent: `s ≥ 0.9 → 22`, `s ≥ 0.5 → 7`, `s ≥ 0.1 → 4` (35/35/18/16 channels). "4 clusters" is only the loosest reading and is not the default conclusion.
- The phase clusters are *not* the parameter/gradient/node partition: ARI ≈ 0.19. 73 of the 103 adjacent pairs cross those groups after reordering.
- 104 complex spectra occupy ≈2.5 effective dimensions (raw), falling to 2.0 after first differencing. The numerical rank is ≈79 (singular values drop by ~10⁻⁹ at mode 79).
- The 8 functional margins are almost collinear (`r_eff ≈ 1.0`): one dominant mode describes "what the network computes", while the mechanistic layer has a higher-dimensional internal structure.

### 5.2 Controls / 对照组

Each control is a full training run reduced to the same scalar statistics (the 14 MB traces are not duplicated).

| Variant | `r_eff` | clusters (≥0.9) | adjacent coherence | ARI (layers) | final loss | test acc |
| --- | --- | --- | --- | --- | --- | --- |
| base | 2.47 | 22 | 0.921 | +0.19 | 0.0195 | 0.9775 |
| seed 0 | 2.54 | 26 | 0.875 | +0.17 | 0.0000 | 0.9740 |
| seed 1 | 2.46 | 40 | 0.844 | +0.10 | 0.1345 | 0.9985 |
| seed 7 | 2.45 | 41 | 0.839 | +0.05 | 0.0186 | 0.9935 |
| seed 123 | 2.26 | 51 | 0.594 | +0.08 | 0.2479 | 0.9825 |
| lr 0.003 | 2.51 | 25 | 0.897 | +0.16 | 0.1499 | 0.9860 |
| lr 0.03 | 2.43 | 26 | 0.891 | +0.20 | 0.0003 | 0.9525 |
| init xavier | 2.49 | 33 | 0.853 | +0.13 | 0.0258 | 0.9770 |
| shuffled labels ×2 | 2.26 / 2.19 | 53 / 53 | 0.798 / 0.803 | +0.07 / +0.08 | 0.699 / 0.717 | 0.380 / 0.564 |
| hidden-unit permutation | 2.47 | 22 | 0.921 | +0.19 | 0.0195 | 0.9775 |

- **Low dimensionality is robust** (`r_eff` 2.19–2.54 across seeds, learning rates and initialization); **the cluster count is not** (22–51).
- Shuffling the labels removes the task structure, pushes the mechanistic cluster count to 53, and raises the functional `r_eff` from 1.02 to 1.92–2.65: the probe margins stop being collinear once the task is gone.
- A cyclic permutation of hidden units reproduces the base run **bit-for-bit**, so the metrics do not depend on parameter numbering (`tests.py::check_unit_permutation`).

### 5.3 Mask sweep / 掩蔽扫描

Bins whose mean amplitude falls below `tau ×` the strongest **non-DC** bin are removed before clustering (the reference excludes DC so drift does not move the threshold).

| Layer | `tau` | bins kept | clusters | ARI vs. `tau = 0` | adjacent coherence |
| --- | --- | --- | --- | --- | --- |
| mechanistic | 0 | 9999 | 22 | 1.00 | 0.921 |
| mechanistic | 0.001 | 9999 | 22 | 1.00 | 0.921 |
| mechanistic | 0.01 | 9999 | 22 | 1.00 | 0.921 |
| mechanistic | 0.1 | 114 | 22 | 0.63 | 0.912 |
| functional | 0 / 0.001 / 0.01 / 0.1 | 10000 / 9288 / 632 / 60 | 2 | 1.00 | 0.714 |

The partition is unchanged up to `tau = 0.01`; even discarding 98.9% of the bins leaves 22 mechanistic clusters, with a partition that agrees at `ARI = 0.63`.

### 5.4 Effective rank over time / 有效秩随时间

Window 512 steps, hop 256:

| View | start → end | shape |
| --- | --- | --- |
| raw | 2.36 → 2.28 | flat, ≈2.24–2.32 |
| detrend | 5.46 → 1.55 | decays monotonically |
| first difference | 4.50 → 1.49 | decays monotonically |
| z-score | 2.82 → 4.6–5.1 | grows and saturates |

Raw spectral structure is stationary; the detrended/differenced views lose rank over training (the high-frequency content concentrates), while the z-scored view gains rank (its normalisation changes as channel variances grow at different rates).

### 5.5 Figures / 图

All figures are **SVG**. Only the two genuinely dense objects are embedded as lossless rasters — the heatmap cell grid (one pixel per sample, as with `interpolation="none"`) and the 10⁴-point complex-plane scatter in panel F — so text, ticks and curves stay vector while 10⁶ cells do not become 10⁶ SVG elements. SVG id salt and timestamps are fixed: identical traces reproduce byte-identical files.

- `runs/default/panels/` — 104 files, one per channel, each a 2×3 panel:
  A time series · B `Re F(k)` · C `Im F(k)` · D `|F(k)|` · E `arg F(k)` · F complex-plane scatter (colour = frequency index).
- `runs/default/heatmaps/` — whole-network spectra with rows ordered by phase similarity:
  `heatmap_G_real.svg`, `heatmap_H_imag.svg` (shared symmetric range `[-s, s]`),
  `heatmap_I_amplitude.svg` (`[0, max]`), `heatmap_J_phase.svg` (`[-π, π]`),
  plus `heatmap_G_real_aux.svg` / `heatmap_H_imag_aux.svg` using the imaginary-part range `[-s_im, s_im]` so the imaginary structure is not flattened by the large real low-frequency component.
- `runs/default/analysis/` — `log_power_mechanistic.svg`, `log_power_functional.svg`, `entropy.svg`, `svd.svg`, `eff_rank_time.svg`, `coherence.svg`, `mask_sweep.svg`, `ensemble.svg`.

Because parameters drift over 10,000 steps, spectral energy concentrates near `k ≈ 0`; under a linear colour scale most bins look near zero. This is the true, untrended data. Weak components of a single channel are best seen in its A–F panel, and the log-power figures use per-panel 1%–99.9% percentile clipping for display only.

Selected figures / 部分图：

![Whole-network phase spectrum, rows ordered by phase coherence](runs/default/heatmaps/heatmap_J_phase.svg)

*`arg F(k)` of all 104 channels, rows ordered by amplitude-weighted phase coherence (same order as G/H/I). 104 个通道的相位谱，行序由相位一致性给出。*

![Phase coherence matrix](runs/default/analysis/coherence.svg)

*104×104 phase-coherence matrix and its clustering. 相位一致性矩阵与聚类。*

![Effective rank over time](runs/default/analysis/eff_rank_time.svg)

*Effective rank in a 512-step window for the four time views. 四种时间视图下的滑动有效秩。*

---

## 6. Reproduce / 复现

```bash
pip install -r requirements.txt

python tests.py                                   # 13 mathematical checks
python main.py                                    # default run: 10k steps + all figures
python main.py --steps 200 --viz all --out runs/smoke --stft --stft-window 64 --stft-hop 32
python main.py --config my_run.json
python main.py --no-normalize --out runs/raw
python main.py --no-observe --out runs/nobs       # no time/frequency artifacts

python analyze.py --run runs/default              # analysis + controls (≈15 s)
python analyze.py --run runs/default --no-ensemble
```

Any configuration field can be overridden by a JSON file or a CLI flag:

```json
{ "steps": 2000, "learning_rate": 0.005, "normalize": false }
```

Unknown fields or invalid values (e.g. `batch_size != 1`, non-`float64`, a probe input with `R == B`) fail immediately.

---

## 7. Outputs / 产物

```
runs/default/
├── config.json      configuration actually used
├── summary.json     final loss, train/test accuracy, parameter count, probes
├── traces.npz       all time-series tensors (float64, time on axis 0)
├── panels/          104 per-channel A–F panels (SVG)
├── heatmaps/        G–J whole-network heatmaps (SVG)
├── stft/            optional STFT figures (SVG), only with --stft
└── analysis/        summary.json, matrices.npz, 8 SVG figures
```

`traces.npz` keys: `W1 b1 W2 b2 dW1 db1 dW2 db2 X z1 a1 z2 p delta1 delta2 loss label step probe_X probe_z1 probe_a1 probe_z2 probe_p`.

---

## 8. Validation / 验证

`python tests.py` → **13/13 passed**.

| # | Check | Criterion |
| --- | --- | --- |
| 1 | parameter count and shapes | exactly 38 parameters |
| 2 | backprop vs. central differences | all 38 parameters, `h = 1e-6`, relative error `< 1e-7` |
| 3 | learned boundary | test accuracy ≥ 0.95 and agreement with `sign(R − B)` ≥ 0.95 |
| 4 | conjugate symmetry of real FFT | random series and real `loss` trace, error `< 1e-10` |
| 5 | IFFT round trip | error `< 1e-12` |
| 6 | observation on/off equivalence | bit-identical parameters after 400 steps |
| 7 | time alignment | parameters/gradients/states/probes recomputed bit-for-bit |
| 8 | dataset rule | tie rejection, labels, normalisation |
| 9 | softmax and loss | normalisation and `L = −log p_c` within `1e-12` |
| 10 | unnormalised inputs stay finite | 50 steps, all parameters finite |
| 11 | phase ordering | permutation, deterministic, coherent copies stay adjacent |
| 12 | analysis internals | self-coherence = 1, symmetry, `ARI(self) = 1`, z-score zero-mean unit-variance |
| 13 | hidden-unit permutation | `r_eff`, cluster count and sizes bit-identical |

---

## 9. Boundaries / 解释边界

- Real part, imaginary part, amplitude and phase are deterministic transforms of the same real time series. They **do not** represent logical truth values or Boolean semantics.
- No conclusion about "non-Boolean logic" is drawn here. This is an exploratory, descriptive study of one small network and one task.
- Cluster counts depend on the threshold and vary with the seed (22–51). The robust finding is low effective dimensionality, not a specific number of clusters.
- Any later interpretation must rest on the numerical correctness checks above.

---

## 10. License and citation / 许可与引用

Code and data are released under the [MIT License](LICENSE).

If you use this repository, please cite:

```text
GrayOcean0133. Spectral Phase Organization in Neural Network Weights:
An Exploratory Study of Latent Structures. GitHub, 2026.
https://github.com/GrayOcean0133/spectral-phase-organization
```
