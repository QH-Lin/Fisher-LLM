<h1 align="center">Fisher-LLM</h1>

<p align="center">
  <b>大语言模型的 Fisher 几何：从欧氏参数空间迈向概率流形</b>
</p>

<p align="center">
  <b>简体中文</b> · <a href="./README_en.md">English</a> · <a href="#论文与引用">论文与引用</a>
</p>

> **核心：** 将 LLM 从平直的欧氏参数空间迁入概率流形的 Fisher 几何空间，让人们更本质地理解大模型权重空间与训练过程的内在规律。

---

## 原理：从欧氏空间到 Fisher 空间

神经网络的权重 $`\theta \in \mathbb{R}^d`$ 只是模型的**坐标表象**，真正决定模型行为的实体，是它所诱导的条件概率分布（策略流形）$`p_\theta(y \mid x)`$。两者之间隔着高度非线性的过参数化映射 $`\theta \mapsto p_\theta`$，这决定了两种空间的本质分野：

- **欧氏空间**（$`\|d\|_2^2`$）：只看坐标数值的变化。它默认所有参数方向平直且等价，分辨不出绝大多数对输出几乎没有影响的平坦冗余方向，与极少数牵动模型行为剧变的陡峭方向。
- **Fisher 空间**（$`d^\top F_0 d`$）：度量分布上的真实距离。作为概率流形上内禀的黎曼度量（不受参数化方式影响），它直接刻画权重扰动 $`d`$ 在模型输出分布上走出的真实步长（局部等价于 KL 散度）。

面向推理模型，我们对每道**无标签**题目自采样多条完整思维链轨迹 $`y_{qm} \sim p_\theta(\cdot \mid x_q)`$，将序列得分梯度 $`g_{qm} = \nabla_\theta \log p_\theta(y_{qm} \mid x_q)`$ 减去题内均值 $`\bar{g}_q`$（滤掉令所有候选路径同涨同跌的无效平移），即得**题内中心化经验轨迹 Fisher**（$`F_0`$）：

```math
F_0 = \frac{1}{QM}\sum_{q=1}^{Q}\sum_{m=1}^{M}(g_{qm} - \bar{g}_q)(g_{qm} - \bar{g}_q)^\top, \qquad d^\top F_0 d \approx 2\,\mathbb{E}_x D_{\mathrm{KL}}\!\left(p_\theta(\cdot\mid x)\,\Vert\,p_{\theta+d}(\cdot\mid x)\right).
```

在欧氏坐标下显得庞大而均匀的千亿权重，一旦切入概率流形的内禀 Fisher 几何，立刻浮现出清晰的几何骨架：极少数主轴的曲率高出背景 **`30–300×`**，而真正支配推理分叉的核心在 `550B` 规模下仅收缩至约 **`1.3%`**，其余绝大多数方向都是平坦的冗余空间。

<p align="center">
  <img src="./assets/00_euclidean_to_fisher_zh.gif" width="88%" alt="从欧氏参数空间到 Fisher 概率流形" />
</p>

---

## 基于本原理的应用

### 1. 长度拨盘
> [论文 I · Steepest Paths First: The Initial Fisher Geometry of Reasoning RL](https://arxiv.org/abs/2611.39758)

在无标签构造的轨迹 Fisher 空间中，最陡峭的第一主轴 $`u_0`$ 天然对应模型的“思考长度”自由度——它不是后训练造出来的，而是预训练基座权重里早已埋好的控制旋钮。**零 RL、零标签**，仅沿 $`u_0`$ 做一次静态权重拨动，就能像拧旋钮一样双向控制推理链的展开与收缩：顺拨即可将思考链拉长 **`4.2×`** 并带动留出集 MATH 准确率跃升 **`+13.77 pp`**（验证集曲线 `+14.0 pp`），反拨则让回复迅速收短，而拨过头则会因过度冗长撞上上下文上限。

<p align="center">
  <img src="./assets/01_length_dial_zh.gif" width="88%" alt="长度拨盘（论文 I Fig. 1b）" />
</p>

### 2. RL 动力学
> [论文 I · Steepest Paths First: The Initial Fisher Geometry of Reasoning RL](https://arxiv.org/abs/2611.39758)

用 Fisher 几何透视推理强化学习（GRPO），原本像黑盒一样的训练过程显露出清晰的两阶段演化规律：前 **20 步**优化器顺着曲率最陡的极低维主子空间（仅 **6 维** $`D_6`$）“顺坡疾走”，迅速拉长思维链并拿走约 **60%** 的总提分，实质是释放基座已有的推理模式；跨过第 **20 步**相变拐点后，长度趋于稳定，训练重心转向庞大而平坦的正交补空间 $`E_\perp`$，在精修中真正学出纠错与深层泛化能力（同时也揭示了低精度 BF16 舍入带来的隐蔽更新偏差）。

<p align="center">
  <img src="./assets/02_rl_dynamics_zh.gif" width="88%" alt="RL 两阶段动力学（论文 I Fig. 1c）" />
</p>

### 3. 权重编辑治过度思考
> [论文 II · StratEdit: Curbing Overthinking Across 8B–550B LLMs via <0.3% Static Weight Edits Without RL](https://arxiv.org/abs/2612.04220)

推理模型在简单题上常常答对之后仍在反复自我怀疑、空转赘述，而在难题上又需要充分的多步推演。借助轨迹 Fisher 定位与冗余空转强相关的极少量权重，**零 RL、零推理开销**，仅离线静态改写 **`<0.3%`**（`DeepSeek V4.1` / `550B` 仅 **`0.030%`**）权重，就能让模型学会“见好就收”：简单题精准切掉 **75%–79%** 的答后空转，难题依然保持深度思考——在 `DeepSeek V4.1` 九项评测基准中平均缩短 **`21.2%`**，精度反而提升 **`2.17` 个百分点**，且同一份极小增量还能跨版本零样本直接迁移生效。

<p align="center">
  <img src="./assets/03_stratedit_zh.gif" width="88%" alt="StratEdit 静态权重编辑治过度思考（论文 II Fig. 1a-b）" />
</p>

### 4. 权重编辑破除推理死循环
> [论文 V · LoopEdit: Breaking Reasoning Loop Attractors via Single-Token Weight Editing](https://arxiv.org/abs/2612.48787)

推理模型在低温度或贪婪解码下极易陷入逐字复读的**周期性死循环**——固定权重探针表明，这是权重锁定的深势阱吸引子，即便在分叉点强行换掉复读词，仍有 **79%–88%** 的轨迹重返死循环。`LoopEdit` 无需人工示例、验证采样或在线参考模型，仅在少量循环起始分叉点（`42–105` 个单 token）上以 **KL 最小化**的保序方式压制复读词，并用冻结输出头的精确离线 KL 缓存锚定正常推理：在 `35B` 模型上仅更新 **`2.92%`** 线性注意力投影权重即可消除 **`90.7%`** 周期死循环并提分 **`+6.3 pp`**；与 `StratEdit` 按序串联（而非在欧氏参数空间直接相加——后者虽近乎正交却仍会在输出概率流形上产生非线性串扰），可同时根治过度思考与死循环，总截断率从 **`16.7%`** 降至 **`2.8%`**、平均缩短 **`41.5%`** 且精度提升 **`7.6` 个百分点**。

<p align="center">
  <img src="./assets/05_loopedit_zh.gif" width="88%" alt="LoopEdit 单 Token 权重编辑破除死循环吸引子（论文 V Fig. 1b-c）" />
</p>

### 5. 量化
> [论文 IV · FisherQuant: Trajectory-Sensitive Low-Bit Quantization for Reasoning Models](https://arxiv.org/abs/2612.33476)

传统低比特量化只按欧氏误差（MSE）衡量权重损失，默认“数值大就重要、数值小就可丢”。但放到概率流形的 Fisher 几何里，令候选推理路径同涨同跌的大权重其实不会倾斜决策天平，反倒是左右分叉走向的极少数关键权重决定成败（如 `35B MoE` 中仅 **`4.1%`** 核心权重就承载了 **`90.8%`** 的轨迹曲率）。量化时按曲率敏感度对这些**数值小但关键的权重**施加加权保护与网格对齐——无需昂贵的在线旋转，3-bit 量化即可在 AIME 上挽回高达 **`+28.1 pp`**，4-bit 原生推理提速 **`2.6×`**。

<p align="center">
  <img src="./assets/04_fisherquant_zh.gif" width="88%" alt="FisherQuant 分叉天平（论文 IV Fig. 1）与小数值重要权重的加权保护" />
</p>

---

## 超大规模 Fisher 分解的基础设施

### 6. `FisherAcc`
> [论文 III · FisherAcc: Minute-Scale Full-Parameter Empirical Fisher Eigenspaces for 550B LLMs](https://arxiv.org/abs/2612.33050)

要把 Fisher 几何算子真正用上千亿乃至半万亿级大模型，绕不开高维曲率矩阵存不下、算不动的工程瓶颈。`FisherAcc` 利用经验轨迹 Fisher 天然的极低秩对偶结构，将原本在庞大参数维度上的分解巧妙转化到轻量的轨迹维度，并结合面向 MoE 稀疏架构的切分与多级内存流水治理，把 `0.6B` 至 `550B`（`DeepSeek V4.1`）全参数精确 Fisher 分解从显存溢出或数天耗时压缩至 **`1.5–18.1` 分钟**（64 卡仅 **`14.0` 分钟**，FP64 精度 **`≥ 0.9994`**），为上述所有信息几何方法提供统一底座。

---

## 论文与引用

本仓库汇总了以下五篇 Fisher-LLM 系列论文：

1. **Steepest Paths First: The Initial Fisher Geometry of Reasoning RL** — [arXiv:2611.39758](https://arxiv.org/abs/2611.39758)
2. **StratEdit: Curbing Overthinking Across 8B–550B LLMs via <0.3% Static Weight Edits Without RL** — [arXiv:2612.04220](https://arxiv.org/abs/2612.04220)
3. **FisherAcc: Minute-Scale Full-Parameter Empirical Fisher Eigenspaces for 550B LLMs** — [arXiv:2612.33050](https://arxiv.org/abs/2612.33050)
4. **FisherQuant: Trajectory-Sensitive Low-Bit Quantization for Reasoning Models** — [arXiv:2612.33476](https://arxiv.org/abs/2612.33476)
5. **LoopEdit: Breaking Reasoning Loop Attractors via Single-Token Weight Editing** — [arXiv:2612.48787](https://arxiv.org/abs/2612.48787)

<details>
<summary><b>展开 BibTeX 引用（或见 CITATION.cff）</b></summary>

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

**联系：** 林琦宏 / Qihong Lin（[`linqihong1@huawei.com`](mailto:linqihong1@huawei.com) · [主页](https://qh-lin.github.io/)） · [Apache-2.0 License](./LICENSE)
