# 基于 Switch Transformer 的混合专家模型（MoE）复现与实验研究

Reproduction and Experimental Study of Mixture-of-Experts Based on Switch Transformer

本项目以 *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*（Fedus, Zoph & Shazeer, 2021 / JMLR 2022, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)）为理论依据，使用纯 PyTorch 从零实现 Switch FFN 稀疏路由层，嵌入小型 Decoder-only Transformer，在 Tiny Shakespeare 字符级语言建模任务上开展对照、消融与单卡效率实验。

完整的设计推导、数学规范、适配决策与验收标准见 [SPEC.md](SPEC.md)。

## 目录结构

```text
MoE_Achieve/
├── SPEC.md                     # 技术规范书
├── requirements.txt            # 最小依赖
├── configs/config.py           # ModelConfig / TrainConfig 及 R0-R11 预设
├── data/
│   ├── tokenizer.py            # 字符级 Tokenizer（65 词表）
│   └── dataset.py              # Tiny Shakespeare 自动下载、90/10 切分与固定验证批
├── models/
│   ├── attention.py            # 因果多头注意力（SDPA）
│   ├── dense_ffn.py            # Dense FFN 基线
│   ├── expert.py               # BatchedExperts（3D 权重 bmm / 排序 Grouped GEMM / 单专家接口）
│   ├── router.py               # FP32 选择性精度 Router（Jitter、Top-1/Top-2、先到先得与 Batch 维打乱）
│   ├── switch_ffn.py           # SwitchFeedForward（capacity / grouped / loop 三后端实现）
│   └── transformer.py          # 统一 Pre-LN TransformerLM 主干与截断正态初始化
├── losses/load_balance.py      # Switch 负载均衡损失与 CV / Max-Mean / 归一化熵诊断
├── utils/
│   ├── seed.py                 # 随机种子
│   ├── metrics.py              # 参数量/有效 FLOPs 核算、学习率调度、JSONL 日志
│   └── plotting.py             # 7 张课程报告图表生成
├── tests/                      # 论文 dispatch 参考实现与全套单元测试
├── notebooks/moe_experiment.ipynb  # Google Colab T4 一键实验 Notebook
├── train.py                    # 训练入口 CLI
├── evaluate.py                 # 验证评估、E4 eval_capacity_factor 复评与文本生成
└── benchmark.py                # 单卡耗时、吞吐与峰值显存基准
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行单元测试

```bash
python -m pytest -v tests/
```

无 PyTorch 的本地环境会自动运行配置、指标、数据管线与路由诊断测试并跳过 PyTorch 专项测试；在安装 PyTorch（含 Google Colab T4）环境中将执行全部单元测试，覆盖三种执行方式数值等价、溢出零输出残差直通、带丢弃因果性与精确参数量核对。

### 3. 运行实验（建议在 Google Colab T4 上执行）

预设运行编号对应关系：

| 运行 | 模型配置 | 所属实验 |
| --- | --- | --- |
| `R0` | Dense（`d_ff=256`，FLOPs 对齐） | E1、E2 |
| `R1` | Dense-Wide（`d_ff=1024`，参数量对齐 MoE-4） | E1 |
| `R2` | Switch MoE-4 基准（`N=4`, `alpha=0.01`, `F=1.2`, Top-1） | E1–E5 |
| `R3` / `R4` | Switch MoE-2 / MoE-8 | E2 |
| `R5` / `R6` / `R7` | Switch MoE-4（`alpha = 0 / 0.001 / 0.1`） | E3 |
| `R8` / `R9` / `R10` | Switch MoE-4（`F = 1.0 / 1.5 / 2.0`） | E4 |
| `R11` | MoE-4 Top-2 路由（可选） | E5 |
| `R12` / `R13` / `R14` | L4 专项：全优化 `grouped + batch_shuffle`（`F=1.2 / 1.0`）与关闭 FP32 Router 选择性精度消融 | E6 |

常用命令：

```bash
# 运行单个实验（L4 自动启用原生 BF16 + TF32 + Fused AdamW；T4 自动回落 FP16 + GradScaler）
python train.py --run R2 --seed 42 --output-dir outputs --resume
python train.py --run R12 --amp-dtype auto --compile --seed 42 --output-dir outputs --resume

# 按实验组批量运行（支持 E1-E6 或 ALL）
python train.py --exp E1 E2 E3 E4 --seed 42 --output-dir outputs --resume
python train.py --exp E5 E6 --amp-dtype auto --seed 42 --output-dir outputs_l4 --resume

# 对关键对照运行补充多随机种子 (42, 1337, 2026)
python train.py --run R0 R1 R2 R5 R12 --multi-seed --output-dir outputs_l4 --resume

# 单独评估与文本采样（支持覆盖 --eval-capacity-factor 与 --amp-dtype）
python evaluate.py --checkpoint outputs/checkpoints/R2_s42/best.pt --prompt "First Citizen:\n"

# 单卡性能基准（core 套件 + L4 大宽度效率拐点 scale 套件；可选 --compile）
python benchmark.py --suite all --amp-dtype auto --out outputs/logs/benchmark.json

# 生成全部报告图表（含 Fig. 8 宽度效率拐点与 Fig. 9 E6 消融）
python -m utils.plotting --logs-dir outputs/logs --out-dir outputs/figures
```

- T4 完整基线实验见 [notebooks/moe_experiment.ipynb](notebooks/moe_experiment.ipynb)。
- **NVIDIA L4（`sm_89`, 24 GB）** 升级实验与深度补全见 [notebooks/l4_experiment.ipynb](notebooks/l4_experiment.ipynb)。

## 限制说明

- 本项目是面向课程组件复现的小规模单卡实现，不涉及多卡 Expert Parallelism 与 All-to-All 通信。
- Tiny Shakespeare 仅约 1 MB，实验结论用于观察机制与趋势，不直接泛化为超大规模语言模型规律。
