# Top-1 grouped 生成优化

本工作复用项目已有的 Switch Transformer、Tiny Shakespeare 数据管线和 R2 实验配置，补充自回归生成评测，并减少 Top-1 grouped 推理中的分发开销。实验使用按 R2 配置重新训练的权重，训练参数为 NVIDIA L4、BF16、seed 42 和 5,000 步。选中的 checkpoint 位于第 5,000 步，验证集交叉熵为 1.5848。

## 代码贡献

- [生成评测](benchmark_generate.py) 使用固定前缀对比同一份 R2 权重的 `capacity` 和 `grouped` 后端，记录首 Token 延迟（TTFT）、每秒生成 Token 数、峰值已分配显存和逐次计时，并检查首步 logits 和完整续写。
- [Grouped 分发优化](models/switch_ffn.py) 利用生成时关闭 Token 丢弃的条件。Top-1 推理时每个 Token 只有一个分配，且全部保留，因此可以直接使用 Token 编号、专家编号和门控权重，省去三次布尔筛选。训练、Top-2 或开启 Token 丢弃时仍按 `routing.keep` 筛选。
- [回归测试](tests/test_switch_ffn.py) 让 8 个 Token 都选择同一个专家。关闭丢弃时验证 8 个都进入专家，开启丢弃时验证只进入容量内的 2 个且其余 FFN 输出为零。两种配置均与参考分发逐项比对，并检查实际分发数量。

## L4 实验

最初的生成评测覆盖 batch 1 和 16。随后在 batch 16 对两种后端做 20 组交替配对，原版 `capacity` 相对原版 `grouped` 的配对吞吐比中位数为 1.365 倍，`grouped` 的峰值已分配显存低 14.2%。Profiler 的整段生成 trace 中，分发与结果合并发起的 CUDA kernel 次数分别为 1,344 和 5,376。

优化前后的对照复用同一份 R2 权重和同一批验证集前缀。在 NVIDIA L4、PyTorch 2.14.1+cu130、BF16 下，使用 batch 16、前缀 16 Token、贪心生成 32 Token，无 KV cache。分别对单 Token 生成和整段生成计时，每个版本按计时项预热 5 次。正式测量 20 组，每组测两个版本并交替先后顺序，计时前后同步 CUDA。

| 版本 | 首 Token 延迟（ms） | 生成吞吐（Token/s） | 峰值已分配显存（MiB） |
| --- | ---: | ---: | ---: |
| 原版 grouped | 14.991 | 1,109.324 | 18.650 |
| 优化版 grouped | 13.785 | 1,201.937 | 18.635 |

表中为中位数。逐对计算的吞吐提升中位数为 **8.9%**，Q1–Q3 为 **7.8%–9.4%**。首 Token 延迟中位数下降 **8.0%**。首步 logits 最大绝对差为 0，16 条完整续写全部一致。单层分发的 Profiler 检查中，`aten::nonzero` 调用由 3 次降到 0 次。优化收益对应上述 L4 和 batch 16 配置。

## 复测

在仓库根目录运行。已有 R2 checkpoint 时可直接把 `--r2` 指向该文件。做优化前后的对照时，每个版本使用同一个 checkpoint 和相同的输入。

```bash
python train.py --run R2 --seed 42 --max-steps 5000 --device cuda --amp-dtype bf16
python benchmark_generate.py --r2 outputs/checkpoints/R2_s42/best.pt \
  --device cuda --amp-dtype bf16 --batch-sizes 16 \
  --prompt-lengths 16 --new-tokens 32 --warmup 5 --repeats 20
OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

上面的 benchmark 命令测当前代码版本的两种后端。复测优化前后时，以 `b5b8268` 的 `models/switch_ffn.py` 为原版，将原版和优化版的 `grouped` 调用放在同一进程内，按上面的配对顺序计时。原实验逐次计时和交替采集脚本保存在实验归档 `R2-grouped-optimization.zip`。R2 checkpoint 的 SHA-256 为 `1a70589b86a30184426b3d60c8233f1b4d54a5975c8456439dd1911226f050dc`。

本地测试套件共 43 项通过。

## 三种实现的 L4 扩展复测

[配对复测脚本](retest_grouped_generation.py) 在同一进程中复用同一份 R2 权重，比较 `capacity`、原版 `grouped` 和优化版 `grouped`。负载为 batch 1、4、16 与前缀 16、32 Token 的六种组合。每组使用固定验证集前缀、BF16 和贪心生成 32 Token，逐个验证首步 logits 和完整续写。三种实现各预热 5 次，正式计时 20 轮。每轮均运行三种实现，并循环使用六种执行顺序。结果 JSON 包括逐轮 TTFT、整段吞吐、峰值已分配显存和四分位数。

复用之前 L4 初测归档里的 `best.pt`。脚本核对 checkpoint 与原版源文件的 SHA-256，并要求 L4 和原生 BF16 grouped GEMM。从仓库根目录运行以下命令。`git show` 只读取上游版本的源文件，供同一进程加载两版 grouped 分发。

```bash
git show b5b8268:models/switch_ffn.py > /tmp/moe-original-switch-ffn.py
python retest_grouped_generation.py \
  --checkpoint /path/to/best.pt \
  --original-source /tmp/moe-original-switch-ffn.py \
  --output outputs/r2_grouped_generation.json
```

### 扩展复测结果

六种负载在同一场 NVIDIA L4 运行中完成，使用 PyTorch 2.14.1+cu130。表中各指标均为 20 轮的中位数。配对吞吐提升按每轮优化版吞吐除以原版吞吐后计算，括号内为 Q1–Q3。

| Batch | 前缀（Token） | 实现 | 首 Token 延迟（ms） | 生成吞吐（Token/s） | 峰值已分配显存（MiB） | 配对吞吐提升 |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | 16 | capacity | 10.495 | 99.563 | 16.284 | — |
| 1 | 16 | 原版 grouped | 14.221 | 72.691 | 16.117 | — |
| 1 | 16 | 优化版 grouped | 13.051 | 78.860 | 16.115 | 8.35%（5.59%–9.41%） |
| 1 | 32 | capacity | 10.636 | 99.172 | 16.388 | — |
| 1 | 32 | 原版 grouped | 14.407 | 72.022 | 16.162 | — |
| 1 | 32 | 优化版 grouped | 13.339 | 78.245 | 16.160 | 8.99%（8.38%–9.60%） |
| 4 | 16 | capacity | 10.539 | 398.018 | 17.229 | — |
| 4 | 16 | 原版 grouped | 14.340 | 289.734 | 16.526 | — |
| 4 | 16 | 优化版 grouped | 13.260 | 314.637 | 16.522 | 8.12%（7.15%–8.97%） |
| 4 | 32 | capacity | 10.621 | 387.048 | 17.739 | — |
| 4 | 32 | 原版 grouped | 14.471 | 286.515 | 16.711 | — |
| 4 | 32 | 优化版 grouped | 13.372 | 311.874 | 16.706 | 8.94%（6.09%–11.57%） |
| 16 | 16 | capacity | 10.644 | 1564.340 | 21.734 | — |
| 16 | 16 | 原版 grouped | 14.417 | 1148.191 | 18.654 | — |
| 16 | 16 | 优化版 grouped | 13.308 | 1254.853 | 18.639 | 8.90%（8.59%–10.30%） |
| 16 | 32 | capacity | 10.780 | 1550.648 | 23.776 | — |
| 16 | 32 | 原版 grouped | 14.524 | 1129.865 | 19.647 | — |
| 16 | 32 | 优化版 grouped | 13.464 | 1223.078 | 19.628 | 8.53%（7.65%–9.11%） |

三种实现在六种负载下的首步 logits 最大绝对差均为 0，完整续写合计 **42/42** 匹配。优化版 grouped 在六种负载下均比原版快，配对吞吐提升中位数为 **8.12%–8.99%**。

本轮六种负载下，capacity 的吞吐和首 Token 延迟均占优。相对优化版 grouped，capacity 的配对吞吐比中位数为 **1.24–1.27 倍**。优化版 grouped 的峰值已分配显存比 capacity 低 **1.0%–17.4%**，batch 16、前缀 32 Token 时差距最大。以上对比适用于这份 R2 权重和当前无 KV cache 的生成路径。

[逐轮计时和正确性检查（JSON）](results/r2_grouped_generation.json)
