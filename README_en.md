<h1 align="center">Fisher-LLM</h1>

<p align="center">
  <b>The Fisher Geometry of LLMs: From Euclidean Parameter Space to the Policy Manifold</b>
</p>

<p align="center">
  <a href="https://github.com/QH-Lin/Fisher-LLM">简体中文</a> · <b>English</b> · <a href="#papers-and-citation">Papers and Citation</a>
</p>

> **Core:** Moving LLMs from flat Euclidean parameter space into the Fisher geometry of the policy manifold—enabling a deeper, fundamental understanding of LLM weight space and training dynamics.

---

## Principle: From Euclidean Space to Fisher Space

A neural network's weights $`\theta \in \mathbb{R}^d`$ are merely **coordinates**; the physical object that actually governs behavior is the conditional probability distribution (policy manifold) $`p_\theta(y \mid x)`$ they induce. Between the two lies a highly nonlinear, overparameterized map $`\theta \mapsto p_\theta`$, creating a fundamental divide:

- **Euclidean space** ($`\|d\|_2^2`$): measures raw coordinate change. It treats every direction in weight space as flat and identical, blind to the vast gulf between redundant flat directions that barely touch outputs and the handful of steep directions that reshape reasoning behavior.
- **Fisher space** ($`d^\top F_0 d`$): measures true distributional distance. As the intrinsic, reparameterization-invariant Riemannian metric on the policy manifold, it captures how far a parameter perturbation $`d`$ actually moves the model's output distribution (locally equivalent to KL divergence).

For reasoning models, sampling multiple complete trajectories $`y_{qm} \sim p_\theta(\cdot \mid x_q)`$ per **unlabeled** prompt and centering their sequence score gradients $`g_{qm} = \nabla_\theta \log p_\theta(y_{qm} \mid x_q)`$ around the prompt mean $`\bar{g}_q`$ filters out harmless shifts that lift or lower all candidate paths together, yielding the **prompt-centered empirical trajectory Fisher** ($`F_0`$):

```math
F_0 = \frac{1}{QM}\sum_{q=1}^{Q}\sum_{m=1}^{M}(g_{qm} - \bar{g}_q)(g_{qm} - \bar{g}_q)^\top, \qquad d^\top F_0 d \approx 2\,\mathbb{E}_x D_{\mathrm{KL}}\!\left(p_\theta(\cdot\mid x)\,\Vert\,p_{\theta+d}(\cdot\mid x)\right).
```

Once viewed through this intrinsic manifold geometry, a seemingly uniform sea of hundreds of billions of weights immediately reveals a sharp geometric skeleton: a handful of principal axes carry **`30–300×`** higher curvature than the background, and the active core governing reasoning forks shrinks to just **`1.3%`** at `550B`, leaving the overwhelming majority of directions as a flat redundant backdrop.

<p align="center">
  <img src="./assets/00_euclidean_to_fisher.gif" width="88%" alt="From Euclidean Parameter Space to the Fisher Policy Manifold" />
</p>

---

## Applications Grounded in This Principle

### 1. Length Dial
> [Paper I · Steepest Paths First: The Initial Fisher Geometry of Reasoning RL](https://arxiv.org/abs/2611.39758)

In the unlabeled trajectory Fisher space, the single steepest principal axis $`u_0`$ naturally corresponds to the model's "thinking length" degree of freedom—a built-in control knob already hidden inside pretrained base weights rather than invented by post-training. With **zero RL and zero labels**, a single static weight shift along $`u_0`$ acts like a bidirectional dial: turning it forward stretches reasoning chains **`4.2×`** and boosts held-out MATH accuracy by **`+13.77 pp`** (`+14.0 pp` on dev), turning it backward makes responses concise, while pushing too far runs into verbose truncation.

<p align="center">
  <img src="./assets/01_length_dial.gif" width="88%" alt="Length Dial along u0 (Paper I Fig. 1b)" />
</p>

### 2. RL Dynamics
> [Paper I · Steepest Paths First: The Initial Fisher Geometry of Reasoning RL](https://arxiv.org/abs/2611.39758)

Viewing reasoning reinforcement learning (GRPO) through Fisher geometry turns an opaque training curve into a crisp two-stage dynamical story: in the first **20 steps**, the optimizer races down a tiny **6-dimensional** high-curvature subspace ($`D_6`$), rapidly extending chain-of-thought length to capture roughly **60%** of total gains by unlocking latent base modes; after a sharp step-20 phase transition, length plateaus and optimization moves into the vast, flat orthogonal complement $`E_\perp`$, where genuine error recovery and deeper generalization emerge (while exposing subtle precision traps from BF16 rounding).

<p align="center">
  <img src="./assets/02_rl_dynamics.gif" width="88%" alt="Two-Stage RL Dynamics (Paper I Fig. 1c)" />
</p>

### 3. Weight Editing to Curb Overthinking
> [Paper II · StratEdit: Curbing Overthinking Across 8B–550B LLMs via <0.3% Static Weight Edits Without RL](https://arxiv.org/abs/2612.04220)

Reasoning models routinely keep second-guessing themselves long after solving an easy question, yet still need deep multi-step deliberation on genuinely hard problems. Using trajectory Fisher geometry to isolate the tiny set of weights driving idle looping, a single offline static edit to **`<0.3%`** of parameters (**`0.030%`** on `DeepSeek V4.1` / `550B`)—with **zero RL and zero inference overhead**—cuts **75%–79%** of idle tails on easy questions while keeping hard derivations intact (on `DeepSeek V4.1`, average length drops **`21.2%`** across 9 benchmarks while accuracy improves by **`2.17` percentage points**, and the same tiny delta transfers zero-shot across checkpoints).

<p align="center">
  <img src="./assets/03_stratedit.gif" width="88%" alt="StratEdit Static Weight Editing (Paper II Fig. 1a-b)" />
</p>

### 4. Weight Editing to Break Reasoning Loops
> [Paper V · LoopEdit: Breaking Reasoning Loop Attractors via Single-Token Weight Editing](https://arxiv.org/abs/2612.48787)

Under greedy or low-temperature decoding, reasoning models often collapse into verbatim **periodic repetition loops**—weight-locked attractors where forcing a non-copy token without changing weights still leaves **79%–88%** of trajectories relapsing into a cycle. Requiring no human demonstrations, continuation rollouts, or online reference models, `LoopEdit` applies a **KL-minimal**, order-preserving cap solely to the copy token at `42–105` loop-onset fork tokens while anchoring normal reasoning via an exact offline frozen-head KL cache: on `Qwen3.5-35B-A3B`, updating just **`2.92%`** linear-attention projection weights eliminates **`90.7%`** of periodic loops and raises accuracy by **`+6.3 pp`**. Sequentially composing `StratEdit → LoopEdit` (rather than naive Euclidean weight addition, which fails due to nonlinear output-manifold interference despite near-orthogonality) cures both overthinking and loops—cutting total truncation from **`16.7%`** to **`2.8%`**, shortening responses by **`41.5%`**, and boosting accuracy by **`7.6` percentage points**.

<p align="center">
  <img src="./assets/05_loopedit.gif" width="88%" alt="LoopEdit Single-Token Weight Editing to Break Reasoning Loop Attractors (Paper V Fig. 1b-c)" />
</p>

### 5. Quantization
> [Paper IV · FisherQuant: Trajectory-Sensitive Low-Bit Quantization for Reasoning Models](https://arxiv.org/abs/2612.33476)

Standard low-bit quantization measures distortion via flat Euclidean MSE, assuming large-magnitude weights matter most and small weights are expendable. On the Fisher policy manifold, however, a large weight that shifts competing reasoning paths together leaves the decision balance level—whereas a tiny fraction of critical weights directly flips the reasoning fork (in a `35B MoE`, just **`4.1%`** core weights hold **`90.8%`** of trajectory curvature). Protecting these **small yet critical weights** via curvature-weighted quantization and grid alignment recovers up to **`+28.1 pp`** on AIME at 3-bit without costly online rotations and delivers **`2.6×`** native 4-bit speedup.

<p align="center">
  <img src="./assets/04_fisherquant.gif" width="88%" alt="FisherQuant Reasoning-Fork Balance (Paper IV Fig. 1) & Protection of Small Critical Weights" />
</p>

---

## Infrastructure for Half-Trillion Fisher Decomposition

### 6. `FisherAcc`
> [Paper III · FisherAcc: Minute-Scale Full-Parameter Empirical Fisher Eigenspaces for 550B LLMs](https://arxiv.org/abs/2612.33050)

Bringing Fisher geometry to frontier models with hundreds of billions of parameters hits an immediate systems wall: full curvature matrices are far too large to materialize or factorize naively. `FisherAcc` exploits the naturally low-rank dual structure of the empirical trajectory Fisher—shifting exact eigendecomposition from the massive parameter dimension into the compact trajectory dimension—and pairs it with MoE-aware partitioning and multi-tier memory pipelining to compress full-parameter exact Fisher decomposition from `0.6B` up to `550B` (`DeepSeek V4.1`) from OOM or days down to **`1.5–18.1` minutes** (**`14.0` min** on 64 NPUs, FP64 fidelity **`≥ 0.9994`**).

---

## Papers and Citation

This repository summarizes the five papers in the Fisher-LLM series:

1. **Steepest Paths First: The Initial Fisher Geometry of Reasoning RL** — [arXiv:2611.39758](https://arxiv.org/abs/2611.39758)
2. **StratEdit: Curbing Overthinking Across 8B–550B LLMs via <0.3% Static Weight Edits Without RL** — [arXiv:2612.04220](https://arxiv.org/abs/2612.04220)
3. **FisherAcc: Minute-Scale Full-Parameter Empirical Fisher Eigenspaces for 550B LLMs** — [arXiv:2612.33050](https://arxiv.org/abs/2612.33050)
4. **FisherQuant: Trajectory-Sensitive Low-Bit Quantization for Reasoning Models** — [arXiv:2612.33476](https://arxiv.org/abs/2612.33476)
5. **LoopEdit: Breaking Reasoning Loop Attractors via Single-Token Weight Editing** — [arXiv:2612.48787](https://arxiv.org/abs/2612.48787)

<details>
<summary><b>Expand BibTeX (or see CITATION.cff)</b></summary>

```bibtex
@article{lin2026steepest,
  title   = {Steepest Paths First: The Initial {Fisher} Geometry of Reasoning {RL}},
  author  = {Lin, Qihong and Fang, Wenyi and Yan, Huabing},
  journal = {arXiv preprint arXiv:2611.39758},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.39758}
}

@article{lin2026stratedit,
  title   = {{StratEdit}: Curbing Overthinking Across {8B--550B} {LLMs} via $<0.3\%$ Static Weight Edits Without {RL}},
  author  = {Lin, Qihong and Xie, Xinyu and Yan, Huabing},
  journal = {arXiv preprint arXiv:2612.04220},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.04220}
}

@article{lin2026fisheracc,
  title   = {{FisherAcc}: Minute-Scale Full-Parameter Empirical {Fisher} Eigenspaces for {550B} {LLMs}},
  author  = {Lin, Qihong and Liu, Jiang and Zhou, Zhi and Yan, Huabing},
  journal = {arXiv preprint arXiv:2612.33050},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.33050}
}

@article{lin2026fisherquant,
  title   = {{FisherQuant}: Trajectory-Sensitive Low-Bit Quantization for Reasoning Models},
  author  = {Lin, Qihong and Wang, Zongzuo and Yan, Huabing},
  journal = {arXiv preprint arXiv:2612.33476},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.33476}
}

@article{lin2026loopedit,
  title   = {{LoopEdit}: Breaking Reasoning Loop Attractors via Single-Token Weight Editing},
  author  = {Lin, Qihong and Xu, Dong and Yan, Huabing},
  journal = {arXiv preprint arXiv:2612.48787},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.48787}
}
```

</details>

---

**Contact:** Qihong Lin / 林琦宏 ([`linqihong1@huawei.com`](mailto:linqihong1@huawei.com) · [Homepage](https://qh-lin.github.io/)) · [Apache-2.0 License](./LICENSE)
