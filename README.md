# 基于 Switch Transformer 的混合专家模型（MoE）复现与实验研究

Reproduction and Experimental Study of Mixture-of-Experts Based on Switch Transformer

## 组员名单与分工

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 李宇瀚 | 241250029 | MoE 组件复现（Switch FFN 路由与多后端执行、负载均衡损失、单卡与 L4/T4 精度适配、41 项单元测试、E1–E6 实验与报告撰写） |
| 李浩铭 | 241098270 | 自回归生成评测与性能剖析、Top-1 grouped 分发优化、L4 六组配对复测及 Token 丢弃回归测试，见[生成优化实验](GENERATION_OPTIMIZATION.md) |

---

## 1. 选题背景

传统稠密（Dense）Transformer 在扩展模型参数规模时，每个输入 Token 都必须激活全部前馈网络（FFN）参数，导致计算量随参数量同步线性增长。*Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*（Fedus, Zoph & Shazeer, 2021 / JMLR 2022, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)）提出以**稀疏条件计算**解耦“模型参数量”与“单 Token 有效计算量”：将传统 FFN 替换为 $N$ 个并行专家网络，并把 GShard 的 Top-2 路由简化为 **Top-1 硬路由**，在几乎不增加单 Token FLOPs 的前提下成倍扩展模型容量。

本项目基于纯 PyTorch 从零复现 Switch FFN 核心组件（Top-1 路由、固定容量与溢出残差直通、可微负载均衡辅助损失、选择性精度、乘法路由噪声与小尺度截断正态初始化），嵌入 6 层 Decoder-only 语言模型，在 Tiny Shakespeare 字符级语言建模任务上系统研究稀疏扩展有效性（RQ1）、负载均衡机制（RQ2）及单卡硬件效率边界（RQ3）。

- 详细技术规范与数学推导：[SPEC.md](SPEC.md)
- 完整 L4 / T4 实证实验研究报告：[REPORT.md](REPORT.md)

---

## 2. 方法与系统设计

### 2.1 Switch FFN 核心机制

将 Pre-LN 注意力子层输出展平为 $X \in \mathbb{R}^{T \times D}$（ $T = B \times S$），Router 经乘法噪声 $\tilde{x}_t = x_t \odot u_t$（ $u_t \sim \mathcal{U}(1-\epsilon, 1+\epsilon)^D$，评估时关闭）、无偏置线性投影与 Softmax 计算路由概率并选取 Top-1 专家 $e_t = \arg\max_i p_{t,i}$、门控值 $g_t = p_{t,e_t}$。每个专家容量固定为 $C = \lceil T \cdot F / N \rceil$；排位在 $C$ 以内的 Token 经专家计算并乘以 $g_t$，溢出 Token 专家输出置零并通过残差直通下一层。总训练目标在容量截断前计算各层均衡损失并求和：

$$
\mathcal{L}_{\text{aux}}^{(l)} = N \sum_{i=1}^{N} f_i^{(l)} P_i^{(l)}, \qquad \mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha \sum_{l=1}^{L} \mathcal{L}_{\text{aux}}^{(l)}
$$

![Dense 与 Switch Transformer Block 架构对比](assets/figures/fig1_architecture.png)

### 2.2 单卡适配与工程架构

面向单卡 GPU 与自回归语言建模，本项目将 Switch 层解耦为**路由决策 `R(x)`**（`models/router.py`）与**专家执行 `E(x, R)`**（`models/switch_ffn.py`、`models/expert.py`）：

1. **整批共享容量分组（ $T_g = 2048$）**：按整批 Token 统计容量，消除小分组带来的随机丢包噪声。
2. **因果安全先到先得与 Batch 维溢出打乱（`shuffle_batch_overflow`）**：沿 `(batch, position)` 展平的 `cumsum_exclusive` 严格保证序列因果性；训练期支持仅打乱 Batch 维顺序以消除批尾序列惩罚。
3. **三种可切换等价执行后端**：
   - `capacity`（默认主实现）：散射至 `[N*C+1, D]` 缓冲区后单次 `torch.bmm` 并行计算，静态形状且无 CPU-GPU 同步；
   - `grouped`（排序 + Grouped GEMM）：在 SM80+（NVIDIA L4）调用原生 `F.grouped_mm`（配合连续梯度封装 `_ContiguousGrad`），在 SM75（T4）自动回退单次同步 `torch.mm` 切片，实现 **100% 槽位利用率**；
   - `loop`（逐专家循环对照实现），另有 `tests/reference_dispatch.py` 复现论文 Appendix F dense `einsum` 作为单元测试数值基准（误差 `< 1e-5`）。
4. **跨显卡混合精度与选择性精度控制**：`utils/amp.py` 在 L4 自动启用原生 BF16（无 `GradScaler`）+ TF32 + Fused AdamW，在 T4 自动回落 FP16 + `GradScaler`；`router_fp32` 开关支持显式控制低精度 Softmax 消融。

### 2.3 仓库目录结构

```text
Switch-Transformer-MoE-Reproduction/
├── SPEC.md                       # 技术规范书
├── REPORT.md                     # 完整实验研究报告（L4/T4 数据与分析）
├── README.md                     # 项目说明文档
├── requirements.txt              # 最小运行依赖
├── assets/figures/               # 10 张高清实验结果图表
├── configs/config.py             # ModelConfig / TrainConfig 及 R0-R14 预设
├── data/
│   ├── tokenizer.py              # 字符级 Tokenizer（65 词表）
│   └── dataset.py                # Tiny Shakespeare 按需自动下载、90/10 切分与固定验证批
├── models/
│   ├── attention.py              # 因果多头注意力（SDPA）
│   ├── dense_ffn.py              # Dense FFN 基线
│   ├── expert.py                 # BatchedExperts（bmm / 原生及回退 Grouped GEMM / 单专家接口）
│   ├── router.py                 # 选择性精度 Router（Jitter、Top-1/Top-2、Batch 维打乱）
│   ├── switch_ffn.py             # SwitchFeedForward（capacity / grouped / loop）
│   └── transformer.py            # 统一 Pre-LN TransformerLM 主干与截断正态初始化
├── losses/load_balance.py        # 负载均衡损失与 CV / Max-Mean / 归一化熵诊断
├── utils/
│   ├── amp.py                    # L4 原生 BF16/TF32 与 T4 FP16/GradScaler 自适应管理
│   ├── seed.py                   # 随机种子固定
│   ├── metrics.py                # 参数量/有效 FLOPs 核算、学习率调度、JSONL 日志
│   └── plotting.py               # 报告图表生成脚本（Fig. 1 - Fig. 10）
├── tests/                        # 论文 dispatch 参考实现与 41 项自动化单元测试
├── notebooks/
│   ├── moe_experiment.ipynb      # Google Colab T4 实验 Notebook
│   └── l4_experiment.ipynb       # Google Colab L4 实验 Notebook（含实测输出）
├── train.py                      # 训练入口 CLI
├── evaluate.py                   # 验证评估、E4 eval_capacity_factor 复评与文本生成
└── benchmark.py                  # 单卡耗时、吞吐与峰值显存基准（core & scale）
```

---

## 3. 环境依赖与运行命令

### 3.1 环境依赖

- Python >= 3.11
- 核心依赖（见 [requirements.txt](requirements.txt)）：`torch>=2.4.0`、`numpy>=1.26.0`、`matplotlib>=3.8.0`、`tqdm>=4.66.0`、`pytest>=8.0.0`（L4 原生 `F.grouped_mm` 建议使用 PyTorch 2.6+）

```bash
pip install -r requirements.txt
```

### 3.2 单元测试验证

```bash
python -m pytest -v tests/
```

无 PyTorch 的环境会自动跳过 PyTorch 专项测试并执行配置与数据测试；完整 PyTorch 环境将运行全部 **41 项单元测试**（数值与梯度等价性、溢出零输出残差直通、带丢弃因果性、Batch 打乱因果性、CUDA autocast 精度开关及参数量精确核对）。

### 3.3 实验预设与运行命令

| 运行编号 | 模型配置 | 所属实验 |
| --- | --- | --- |
| `R0` | Dense（`d_ff=256`，FLOPs 对齐） | E1、E2 |
| `R1` | Dense-Wide（`d_ff=1024`，参数量对齐 MoE-4） | E1 |
| `R2` | Switch MoE-4 基准（`N=4`, `alpha=0.01`, `F=1.2`, Top-1） | E1–E6 |
| `R3` / `R4` | Switch MoE-2 / MoE-8 | E2 |
| `R5` / `R6` / `R7` | Switch MoE-4（`alpha = 0 / 0.001 / 0.1`） | E3 |
| `R8` / `R9` / `R10` | Switch MoE-4（`F = 1.0 / 1.5 / 2.0`） | E4 |
| `R11` | MoE-4 Top-2 路由（`F=1.2`） | E5 |
| `R12` / `R13` / `R14` | L4 优化：`grouped + batch_shuffle`（`F=1.2 / 1.0`）与关闭 FP32 Router 消融 | E6 |

```bash
# 运行单个预设（自动按显卡适配 BF16/FP16；首次运行自动下载 Tiny Shakespeare）
python train.py --run R2 --seed 42 --output-dir outputs --resume
python train.py --run R12 --amp-dtype auto --compile --seed 42 --output-dir outputs --resume

# 按实验组批量运行（支持 E1-E6 或 ALL）与多随机种子验证
python train.py --exp E1 E2 E3 E4 E5 E6 --seed 42 --output-dir outputs --resume
python train.py --run R0 R1 R2 R5 R12 --multi-seed --output-dir outputs --resume

# 验证集评估、E4 eval_capacity_factor 复评与文本生成采样
python evaluate.py --checkpoint outputs/checkpoints/R2_s42/best.pt --eval-capacity-factor 2.0
python evaluate.py --checkpoint outputs/checkpoints/R2_s42/best.pt --prompt "First Citizen:\n"

# 单卡性能基准（core 核心后端对比 + scale 宽度扩展效率拐点；可选 --compile）
python benchmark.py --suite all --amp-dtype auto --out outputs/logs/benchmark.json

# 生成全部 10 张课程报告图表
python -m utils.plotting --logs-dir outputs/logs --out-dir outputs/figures
```

- Google Colab **NVIDIA L4** 一键实验 Notebook（含完整输出与图件）：[notebooks/l4_experiment.ipynb](notebooks/l4_experiment.ipynb)
- Google Colab **Tesla T4** 基线实验 Notebook：[notebooks/moe_experiment.ipynb](notebooks/moe_experiment.ipynb)

---

## 4. 核心实验结果

全部主实验在 **NVIDIA L4（`sm_89`，原生 BF16 + TF32）** 上完成（`5,000` 步，`batch_size=32`，`seq_len=64`），并在 **Tesla T4（FP16 + GradScaler）** 上完成跨卡复现对照。

### 4.1 核心对比汇总（L4, 3 随机种子 `42 / 1337 / 2026`）

| 预设 | 模型配置 | 总参数 / 激活参数 | Best Val CE | Best Val PPL | Drop (%) | SlotUtil (%) | Load CV | 稳态步时 (ms) | 峰值显存 (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R0` | Dense (`d_ff=256`) | 806K / 806K | `1.6386 ± 0.0048` | **`5.148 ± 0.025`** | — | — | — | 15.63 | 85.5 |
| `R1` | Dense-Wide (`d_ff=1024`) | 1,986K / 1,986K | `1.5522 ± 0.0040` | **`4.722 ± 0.019`** | — | — | — | 15.91 | 148.2 |
| `R2` | Switch MoE-4 (`capacity`) | 1,989K / 809K | `1.5866 ± 0.0091` | **`4.887 ± 0.044`** | `0.19 ± 0.12` | 83.09 | `0.058 ± 0.022` | 28.55 | 130.7 |
| `R12` | Switch MoE-4 (`grouped+shuf`) | 1,989K / 809K | `1.5892 ± 0.0084` | **`4.900 ± 0.041`** | `0.26 ± 0.12` | **100.00** | `0.072 ± 0.022` | 38.72 | **123.3** |
| `R5` | Switch MoE-4 (`alpha=0`) | 1,989K / 809K | `1.6261 ± 0.0143` | **`5.084 ± 0.073`** | **`17.64 ± 0.37`** | 68.56 | **`0.582 ± 0.018`** | 27.55 | 130.7 |

- **RQ1（等计算量参数扩展）**：`R2` 仅增加 **0.38%** 激活参数，3 种子验证 PPL 从 `5.148` 降至 `4.887`（收复 `R0→R1` 差距的 **61.3%**），且随专家数 $N=1\to 2\to 4\to 8$ 验证 PPL 单调下降（`5.130 → 5.008 → 4.933 → 4.844`）。
- **RQ2（负载均衡决定稳定性）**：关闭辅助损失（`R5`, $\alpha=0$）在全部 3 个种子上均发生严重路由坍塌（单层最大专家占比 **58.5%–84.5%**，丢弃率 **17.64%**）； $\alpha=0.01$ 将 `Load CV` 稳定压低至 `0.058`，丢包低于 `0.3%`。

![E1 训练与验证损失曲线](assets/figures/fig2_e1_curves.png)

![E3 负载均衡损失消融](assets/figures/fig5_load_balance_ablation.png)

### 4.2 宽度效率拐点与 `torch.compile` 实测（RQ3）

| 模型宽度 (`L=6, S=128`) | Dense-Wide (4×) 步时 / 显存 | MoE-4 (`capacity`) 步时 / 显存 / 加速 | MoE-4 (`grouped`) 步时 / 显存 | `torch.compile` 加速比 (`Wide / Cap / Grp`) |
| --- | ---: | ---: | ---: | ---: |
| `d=128` (2.0M) | 15.69 ms / 253.5 MB | 28.10 ms / 224.8 MB (0.56×) | 38.52 ms / **203.4 MB** | `1.55× / 1.12× / 0.87×` |
| `d=256` (7.9M) | 15.44 ms / 542.3 MB | 27.87 ms / 480.2 MB (0.55×) | 40.09 ms / **442.7 MB** | `1.12× / 1.13× / 0.91×` |
| `d=384` (22.5M) | 26.90 ms / 1087.9 MB | 30.11 ms / 889.4 MB (0.89×) | 41.94 ms / **833.1 MB** | `1.16× / 1.13× / 0.90×` |
| **`d=512` (44.2M)** | **46.80 ms** / 1705.4 MB | **38.20 ms** / 1378.7 MB (**1.22× 反超**) | 47.25 ms / **1302.4 MB** (**-23.6% 显存**) | `1.00× / 0.99× / 0.91×` |

- 当宽度跨越 `d=384 → 512` 从内核启动受限（launch-bound）进入算力受限（compute-bound）区间时，`MoE-4 (capacity)` 实现 **`1.22×` 真实单卡速度反超**并节省 **19.2%** 显存；`MoE-8` 下 `capacity` 与 `grouped` 分别比 `loop` 提速 **2.88×** 与 **2.06×**。

![L4 宽度扩展效率拐点](assets/figures/fig8_l4_scale_crossover.png)

![torch.compile 对不同 MoE 实现的影响](assets/figures/fig10_l4_compile_comparison.png)

更多 E2/E4/E5/E6 消融细节及 L4 与 T4 跨卡对照数据请见 [REPORT.md](REPORT.md)。

---

## 5. 限制说明

- 本项目为单卡机制复现研究，不涉及多卡 Expert Parallelism 与 All-to-All 通信。
- Tiny Shakespeare 仅约 1 MB，实验结论用于验证机制与硬件规律，不直接外推至千亿参数与大规模预训练语料表现。

---

## 6. 参考资料

1. William Fedus, Barret Zoph, Noam Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR 23(120):1–40 (2022) / [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
2. Dmitry Lepikhin et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*. [arXiv:2006.16668](https://arxiv.org/abs/2006.16668)
3. Barret Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models*. [arXiv:2202.08906](https://arxiv.org/abs/2202.08906)
4. Hugging Face Transformers: [`modeling_switch_transformers.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/switch_transformers/modeling_switch_transformers.py)
5. Phil Wang. [`lucidrains/mixture-of-experts`](https://github.com/lucidrains/mixture-of-experts)
6. labml.ai. [Switch Transformer Annotated Implementation](https://nn.labml.ai/transformers/switch/index.html)
7. Andrej Karpathy. [nanoGPT `shakespeare_char`](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py)
