# 项目技术规范书（SPEC）

- **项目名称**：基于 Switch Transformer 的混合专家模型（MoE）复现与实验研究
- **英文名称**：Reproduction and Experimental Study of Mixture-of-Experts Based on Switch Transformer
- **目标硬件**：Google Colab — NVIDIA Tesla T4（15 GB VRAM，Turing `sm_75`）
- **实现栈**：Python 3.11+ / PyTorch 2.x（用户环境已验证 PyTorch 2.14.1+cu130；代码只使用 PyTorch 2.4 起稳定的 API）

---

## 1. 项目定位与研究问题

### 1.1 项目定位

本项目复现 *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*（Fedus, Zoph & Shazeer, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961), JMLR 2022）提出的核心组件 **Switch FFN 层**：Top-1 路由、专家容量与溢出、负载均衡辅助损失，以及论文为稳定训练提出的选择性精度、路由噪声和小尺度初始化。

组件用纯 PyTorch 从零实现，嵌入一个小型 Decoder-only Transformer，在 Tiny Shakespeare 字符级语言建模任务上，与 Dense Transformer 做对照和消融实验。这是缩小规模的机制复现，不复现原论文的 T5 / C4 大规模实验。

### 1.2 研究问题

1. **RQ1 机制复现**：每个 Token 的计算量基本不变时，用 Top-1 路由把 FFN 扩成多个专家来增加参数，能否降低验证集损失？收益和同参数量的稠密模型相比如何？
2. **RQ2 训练稳定性**：负载均衡损失系数 $\alpha$ 如何影响专家利用率、Token 丢弃率和模型质量？
3. **RQ3 容量与硬件效率**：专家数 $N$、容量因子 $F$ 和执行方式如何影响单张 T4 上的丢弃率、实际计算量、吞吐与显存？理论 FLOPs 与实测速度差在哪里？

### 1.3 范围

| 本项目范围 | 不在本项目范围 |
| --- | --- |
| Decoder-only Dense / Switch Transformer，纯 PyTorch 实现 | T5 Encoder-Decoder、C4 预训练、下游微调与蒸馏 |
| Switch FFN 全部机制：路由、容量、溢出直通、负载均衡损失、选择性精度、路由噪声、小尺度初始化 | 多卡 Expert Parallelism 与 All-to-All 通信 |
| 单卡上两种等价执行方式的效率对比（容量缓冲区批量计算 vs 按专家循环） | 自定义 CUDA / Triton 内核、层级 MoE、Router Z-Loss（来自 2022 年 ST-MoE） |
| E1–E4 对照与消融实验，E5 Top-2 对照为可选项 | 把 Tiny Shakespeare 上的结论推广为大模型规律 |

---

## 2. 复现思路

### 2.1 要验证的论文主张

论文的出发点是：**参数量可以作为独立于计算量的扩展维度**（Sec. 2）。做法是把 Transformer 中的 FFN 换成 $N$ 个专家，每个 Token 只交给一个专家处理（Top-1），这样参数量随 $N$ 增长，每个 Token 的计算量保持不变。稀疏路由要能训练，还要解决三个问题：

1. 专家处理的 Token 数不固定，需要**容量**上限，溢出的 Token 走残差直通（Sec. 2.2）。
2. 路由器容易把 Token 集中到少数专家，需要**负载均衡损失**（Sec. 2.2）。
3. 硬路由在低精度下不稳定，需要**选择性精度、小尺度初始化、路由噪声**（Sec. 2.4，App. C）。

本项目的复现对象就是这一整套机制。Attention、Embedding 等其余部分使用最简单的标准实现，只承载 Switch 层，并且在 Dense 与 Switch 模型之间完全一致。

### 2.2 把 Switch 层拆成“路由决策”和“执行”两部分

Switch 层的计算可以拆开：

- **路由决策 $R(x)$**：输入一批 Token，输出每个 Token 去哪个专家（`expert_idx`）、门控值（`gate`）、在该专家里的槽位号（`pos`）、是否保留（`keep`），以及辅助损失。论文对这部分的语义有明确规定，我们逐条照做。
- **执行 $E(x, R)$**：把被保留的 Token 送进对应专家、乘以门控值、放回原位置。论文附录 F 用 one-hot 的 `dispatch` / `combine` 张量做 `einsum`，这是为 TPU 静态形状设计的写法，属于实现手段，不是算法本身。

拆开以后，复现的正确性和单卡效率就成了两个独立问题：

- 正确性：三种执行方式（论文的 dense dispatch 写法、容量缓冲区写法、按专家循环写法）在同一个 $R(x)$ 下输出必须相同，用单元测试保证。
- 效率：在单卡上选开销最小、同时保留论文“容量槽位”计算模型的执行方式作为主实现，另一种作为对照。

### 2.3 机制对照表

下表把每个机制和论文出处、代码位置、验证方式、度量它的实验对应起来。后面各章都按这张表展开。

| 机制 | 论文出处 | 实现位置 | 正确性验证 | 由哪个实验度量 |
| --- | --- | --- | --- | --- |
| Router 线性层 + Softmax | Eq. 1 | `models/router.py` | FP32 精度测试 | — |
| Top-1 选择，输出乘门控值 | Eq. 2，Sec. 2.1 | `models/router.py`、`models/switch_ffn.py` | Router 权重梯度非零测试 | E1、E2 |
| 专家容量 $C$ | Eq. 3 | `models/router.py` | 丢弃数量测试 | E4 |
| 溢出 Token 残差直通 | Sec. 2.2 | `models/switch_ffn.py` + Block 残差 | 直通测试 | E4（丢弃率） |
| 负载均衡损失 | Eq. 4–6 | `losses/load_balance.py` | 均匀为 1、坍缩为 $N$、只经 $P$ 回传梯度 | E3 |
| 选择性精度 | Sec. 2.4，Table 2 | `models/router.py` | autocast 下 dtype 测试 | 全部实验无 NaN |
| 小尺度截断正态初始化 | Sec. 2.4，Table 3 | `models/transformer.py` | 权重标准差检查 | — |
| 乘法输入噪声 | App. C，Table 11 | `models/router.py` | 训练/评估行为测试 | — |
| dispatch / combine 语义 | App. F，Fig. 15–16 | 测试中的参考实现 | 三种执行方式等价测试 | 基准测试 |
| Top-2 路由（对照） | Sec. 2.1，Table 1 | `models/router.py`（`top_k=2`） | 首选优先占槽测试 | E5 |

### 2.4 单卡与 Decoder-only 带来的适配决策

论文的实验条件是 TPU 多核、Encoder-Decoder、掩码语言建模。换到单张 T4、Decoder-only、自回归语言建模，有六个地方需要自己决定。

**A1 容量分组粒度：整批一组。**
论文的容量按 `tokens_per_core` 计算（Eq. 3，Fig. 16），即每个计算核心对本地 Token 独立路由。单卡训练相当于只有一个核心，所以整批 $T = B \times S = 2048$ 个 Token 为一组，这才是对论文的直接映射。另一个理由是统计稳定性：组太小时，即使路由完全均匀，也会因随机波动产生丢弃（下表为多项分布 2000 次仿真）。整批一组时，$F \ge 1.2$ 下的丢弃基本只来自路由失衡，E3 和 E4 的丢弃率因此可以直接读作“负载是否均衡”。

| 分组大小 | $N=4, F=1.0$ | $N=4, F=1.2$ | $N=8, F=1.0$ | $N=8, F=1.2$ |
| --- | ---: | ---: | ---: | ---: |
| 每序列一组，$T_g = 64$（lucidrains 默认） | 8.59% | 1.46% | 12.84% | 4.54% |
| 整批一组，$T_g = 2048$（本项目） | 1.51% | 0.00% | 2.35% | 0.00% |

**A2 溢出顺序：按 (batch, position) 展平顺序先到先得，以保证因果性。**
这是原论文不需要考虑、Decoder-only 必须考虑的问题。一个 Token 是否被丢弃，取决于同组内排在它前面的 Token 占了多少槽位。如果排序或随机打乱用到了同一序列中**后面位置**的 Token，那么位置 $s$ 的输出就依赖未来 Token 的路由结果，因果语言模型被破坏。

- 按 `x.reshape(B * S, D)` 的展平顺序先到先得：Token $(b, s)$ 的槽位只取决于前面序列的 Token 和本序列位置 $s' \lt s$ 的 Token，不会看到本序列的未来。溢出集中在批内靠后的序列上，而训练批次是随机采样的窗口，因此不会形成固定的位置偏差。
- 不采用 labml.ai 的 `randperm` 随机丢弃：随机置换会让早期位置的丢弃依赖未来位置。
- 不采用“按位置优先”的排序：它会让每条序列的后半段系统性地多丢弃。

该性质由因果性单元测试覆盖（第 7 节）。

**A3 执行方式：容量缓冲区 + 批量矩阵乘为主实现。**
三种执行方式在同一个路由决策下输出相同，开销不同（每 Token、每层 FFN 子层前向，相对 Dense FFN 的有效计算量 $4 D D_{\text{ff}}$；$N=4, F=1.2, T=2048, D_{\text{ff}}=256$）：

| 执行方式 | 专家实际计算量 | 分发/合并开销 | 其他开销 | 用途 |
| --- | --- | --- | --- | --- |
| 论文 dense dispatch / combine `einsum`（App. F） | 约 $F$ = 1.20× | $T F / D_{\text{ff}}$ = 9.6×（随批大小线性增长） | 需要 $[T, N, C]$ 的 one-hot 张量 | 仅作为单元测试中的参考实现 |
| **容量缓冲区**：按槽位号散射到 $[N, C, D]$，`torch.bmm` 一次算完所有专家 | $N C / T \approx F$ = 1.20×（含空槽位） | 一次 scatter + 一次 gather，访存量 $O(T D)$ | 无 Python 循环，无 GPU-CPU 同步 | **主实现** `moe_impl="capacity"` |
| **按专家循环**：逐个专家取索引、前向、写回（labml.ai / HF 写法） | 约 1.00×（只算被保留的 Token） | 索引读写 $O(T D)$ | $N$ 次小矩阵乘，取索引时发生 GPU-CPU 同步 | 对照实现 `moe_impl="loop"` |

容量缓冲区保留了论文的计算模型：每个专家固定处理 $C$ 个槽位，空槽位也参与计算。这样 $F$ 带来的额外计算可以在单卡上真实测到（E4、基准测试）。因为专家没有偏置项，空槽位输入为 0、输出也为 0，不影响结果。

**A4 评估与生成。**
容量与丢弃依赖批次组成，因此验证集使用固定切块、固定批大小（与训练相同的 $32 \times 64$），保证不同实验在完全相同的 Token 分组上比较。文本生成演示时 $B=1$、上下文很短，容量统计没有意义，此时关闭丢弃（$C = T$）。

**A5 精度：FP16 代替 bfloat16。**
T4 没有原生 bfloat16 Tensor Core，训练使用 FP16 自动混合精度加 `GradScaler`。论文的选择性精度照样适用：Router 的输入转换、线性层、Softmax 和辅助损失全部在 FP32 下计算，门控值再转回激活精度。

**A6 稀疏层位置：每层都是 Switch FFN。**
论文每隔一层放一个 Switch FFN。本项目模型只有 6 层，每层都使用 Switch FFN（与 labml.ai 一致），让路由行为有更多层可观察。这一设定在所有实验中保持不变。

### 2.5 参考实现的分工

| 参考 | 采用的内容 | 不采用的内容及原因 |
| --- | --- | --- |
| 论文（[arXiv:2101.03961](https://arxiv.org/abs/2101.03961)） | 全部算法语义：Eq. 1–6、溢出直通、选择性精度、乘法噪声、初始化、$\alpha = 0.01$、每层单独计算辅助损失 | dense dispatch 只作为测试参考（A3） |
| Hugging Face [`modeling_switch_transformers.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/switch_transformers/modeling_switch_transformers.py) | 用于交叉核对语义：Router 在 FP32 下计算、`cumsum` 先到先得、溢出置零、噪声只乘在 Router 输入上 | HF 把各层 Router 输出拼接后算一次辅助损失（相当于把不同层的第 $i$ 个专家视为同一个），我们按论文“每个 Switch 层各自加一项”实现 |
| [`lucidrains/mixture-of-experts`](https://github.com/lucidrains/mixture-of-experts) | 专家权重堆叠为 $[N, D, D_{\text{ff}}]$ 后批量计算；用排他前缀和计算槽位号；训练/评估容量因子分开；Top-2 时首选专家优先占槽 | dense dispatch `einsum`（开销见 A3）；每序列一组（随机丢弃见 A1）；最小容量常数与 `second_policy` 系列选项（本项目实验不需要）；它没有 FP32 Router 与路由噪声 |
| [labml.ai Switch Transformer](https://nn.labml.ai/transformers/switch/index.html) | 基准规模：$D=128$、6 层、4 头、$D_{\text{ff}}=256$、4 个专家、序列长 64、批大小 32、$F=1.2$；按专家循环的写法作为对照实现 | 被丢弃的 Token 输出 $p \cdot \mathrm{LN}(x)$ 而非 0（偏离论文）；`randperm` 随机丢弃（破坏因果性，见 A2）；模型缺少位置编码 |
| [nanoGPT `shakespeare_char`](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py) | 数据预处理（65 个字符，前 90% / 后 10% 切分）；小型字符级模型的训练配方（学习率 1e-3 余弦衰减到 1e-4、$\beta_2 = 0.99$、短 warmup） | — |

---

## 3. 算法规范

### 3.1 符号

| 符号 | 含义 | 基准取值 |
| --- | --- | --- |
| $B, S, T$ | 批大小、序列长度、每步 Token 数 $T = B S$ | 32、64、2048 |
| $V$ | 字符词表大小 | 65 |
| $D, D_{\text{ff}}$ | 隐藏维度、单个 FFN（专家）的中间维度 | 128、256 |
| $L, H$ | 层数、注意力头数 | 6、4 |
| $N$ | 每层专家数 | 4（消融 2、4、8） |
| $F, C$ | 容量因子、每个专家的容量 | 1.2、615 |
| $\alpha, \epsilon$ | 辅助损失系数、路由噪声幅度 | 0.01、0.01 |

### 3.2 路由（Router）

将一层 Switch FFN 的输入 $X \in \mathbb{R}^{B \times S \times D}$ 按行优先展平为 $T$ 个 Token，记第 $t = b S + s$ 个为 $x_t$。以下计算在关闭 autocast 的 FP32 区域内进行。

训练时对 Router 的输入乘上均匀噪声（论文 App. C 的 input jitter），评估时 $u = \mathbf{1}$。噪声只进入 Router，专家看到的仍是原始 $x_t$：

$$
\tilde{x}_t = \operatorname{fp32}(x_t) \odot u_t, \qquad u_t \sim \mathcal{U}(1 - \epsilon, 1 + \epsilon)^{D}
$$

无偏置线性层加 Softmax（Eq. 1），$W_r \in \mathbb{R}^{N \times D}$：

$$
p_{t,i} = \frac{\exp\left((W_r \tilde{x}_t)_i\right)}{\sum_{j=1}^{N} \exp\left((W_r \tilde{x}_t)_j\right)}
$$

Top-1 选择（Eq. 2 取 $k = 1$）：

$$
e_t = \arg\max_{i} \, p_{t,i}, \qquad g_t = p_{t, e_t}
$$

### 3.3 槽位分配与容量

容量（Eq. 3，整批一组）：

$$
C = \left\lceil \frac{T \cdot F}{N} \right\rceil
$$

训练时 $F$ 取 `capacity_factor`，评估时取 `eval_capacity_factor`（默认与训练相同）。`drop_tokens=False` 时令 $C = T$，即不丢弃。

按展平顺序先到先得，Token $t$ 在专家 $e_t$ 中的槽位号等于排在它前面、选了同一专家的 Token 个数。实现上对 one-hot 掩码 $M_{t,i} = \mathbf{1}\lbrace e_t = i \rbrace$ 沿 Token 维做排他前缀和：

$$
\operatorname{pos}_t = \sum_{t' \lt t} M_{t', e_t}, \qquad k_t = \mathbf{1}\lbrace \operatorname{pos}_t \lt C \rbrace
$$

$\operatorname{pos}_t$ 只依赖 $t' \lt t$ 的路由结果，这是 2.4 节 A2 中因果性的来源。

### 3.4 输出与溢出直通

Switch FFN 对 Token $t$ 的输出为：

$$
y_t = k_t \, g_t \, E_{e_t}(x_t), \qquad E_i(x) = W_{2,i}^{\top} \operatorname{Dropout}\left(\operatorname{ReLU}\left(W_{1,i}^{\top} x\right)\right)
$$

其中 $W_{1,i} \in \mathbb{R}^{D \times D_{\text{ff}}}$，$W_{2,i} \in \mathbb{R}^{D_{\text{ff}} \times D}$，无偏置，结构与 Dense FFN 完全相同。被丢弃的 Token（$k_t = 0$）输出为 0，经 Pre-LN 残差 $x \leftarrow x + \operatorname{Dropout}(y)$ 后原样进入下一层，对应论文 Sec. 2.2 “passed directly to the next layer through the residual connection”。

$\arg\max$ 不可导，Router 的梯度经由门控值 $g_t$ 回传：$\partial y_t / \partial g_t = E_{e_t}(x_t)$。

### 3.5 三种等价的执行方式

三种方式共享同一个路由决策 $(e_t, g_t, \operatorname{pos}_t, k_t)$ 和同一份专家权重，输出都等于 3.4 节的 $y_t$。

**（1）容量缓冲区（主实现，`moe_impl="capacity"`）。** 定义缓冲区行号，被丢弃的分配统一指向额外的垃圾行 $N C$（对应无分支实现 `torch.where(keep, expert_idx * C + pos, N * C)`）：

$$
r_t = k_t (e_t C + \operatorname{pos}_t) + (1 - k_t) N C
$$

步骤（设 `k = top_k`，Top-1 时 $k = 1$）：

1. 将输入沿 $k$ 维展开为 `[T*k, D]`，按行号 `r.reshape(-1)` 用非原地 `index_add` 写入形状为 `[N*C + 1, D]` 的零缓冲区 `Z`：被保留分配的槽位互不重复，等价于复制；垃圾行 `Z[N*C]` 随后裁掉，不向被丢弃的 Token 回传梯度。
2. `O = experts(Z[:N*C].view(N, C, D))`：两次 `torch.bmm` 一次算完所有专家，空槽位输出为 0。
3. 在 `O.view(N*C, D)` 末尾拼一行全零，按 `r` 取回为 `[T, k, D]`，乘以已按 `keep` 置零的门控值 `gate[..., None]`，再沿 `k` 维求和得到 `y [T, D]`。

全程张量形状固定，没有 Python 循环，也没有布尔索引引起的 GPU-CPU 同步。

**（2）按专家循环（对照实现，`moe_impl="loop"`）。** 对每个专家 $i$，取出 $e_t = i$ 且 $k_t = 1$ 的 Token，调用 `experts.forward_expert(i, ·)`，乘门控值后写回。

**（3）论文 dispatch / combine（仅用于测试）。** 按论文 Fig. 15–16 构造：

$$
\mathcal{D}_{t,i,c} = k_t \, \mathbf{1}\lbrace e_t = i \rbrace \, \mathbf{1}\lbrace \operatorname{pos}_t = c \rbrace, \qquad \mathcal{K}_{t,i,c} = g_t \, \mathcal{D}_{t,i,c}
$$

专家输入为 `einsum("td,tec->ecd", X, D)`，输出为 `einsum("ecd,tec->td", experts(...), K)`。单元测试在小规模上断言（1）（2）（3）的输出与梯度一致，证明主实现与论文写法语义相同。

### 3.6 负载均衡损失

对第 $l$ 层，在容量截断**之前**统计（Eq. 4–6）：

$$
f_i^{(l)} = \frac{1}{T} \sum_{t=1}^{T} M_{t,i}, \qquad P_i^{(l)} = \frac{1}{T} \sum_{t=1}^{T} p_{t,i}, \qquad \mathcal{L}_{\text{aux}}^{(l)} = N \sum_{i=1}^{N} f_i^{(l)} P_i^{(l)}
$$

$f$ 由 $\arg\max$ 得到，不传梯度；$P$ 可导。路由完全均匀时 $\mathcal{L}_{\text{aux}}^{(l)} = 1$，全部坍缩到一个专家时趋近 $N$。

论文写明“For each Switch layer, this auxiliary loss is added to the total model loss”，因此总损失对各层**求和**：

$$
\mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha \sum_{l=1}^{L} \mathcal{L}_{\text{aux}}^{(l)}
$$

选求和而不是求平均，是因为这样每层 Router 从自己那一项得到的均衡梯度为 $\alpha \, \partial \mathcal{L}_{\text{aux}}^{(l)}$，与层数无关，和论文中 $\alpha = 0.01$ 的含义一致；求平均会让每层的均衡压力随层数增加而减弱。日志中另外记录各层的平均值，理想值为 1，便于跨配置比较。

### 3.7 选择性精度与初始化

- **选择性精度**（Sec. 2.4）：Router 参数保持 FP32；在 `torch.amp.autocast(device_type, enabled=False)` 中完成噪声、线性层、Softmax、Top-1、槽位分配和辅助损失；只有门控值 $g_t$ 转回激活精度后与专家输出相乘。
- **初始化**（Sec. 2.4，Table 3）：所有权重矩阵使用截断正态分布，均值 0，标准差 $\sigma = \sqrt{s / n_{\text{in}}}$，截断于 $\pm 2\sigma$，$s = 0.1$。$n_{\text{in}}$ 为输入维度：注意力投影、Router、$W_{1,i}$ 取 $D$，$W_{2,i}$ 取 $D_{\text{ff}}$；词嵌入与 LM Head 共享权重，按 LM Head 取 $D$；位置嵌入取 $D$。LayerNorm 权重为 1、偏置为 0。Dense 与 Switch 模型使用同一规则。

### 3.8 Top-2 路由（仅 E5）

`top_k=2` 时，每个 Token 产生两个分配：首选 $(e_t^{(1)}, g_t^{(1)})$ 和屏蔽首选后的次选 $(e_t^{(2)}, g_t^{(2)})$，门控值重新归一化：

$$
\hat{g}_t^{(m)} = \frac{g_t^{(m)}}{g_t^{(1)} + g_t^{(2)}}, \qquad m \in \lbrace 1, 2 \rbrace
$$

把 $2T$ 个分配排成“全部首选在前（按展平顺序），全部次选在后”，再用 3.3 节同一套排他前缀和分配槽位，次选因此不会挤占首选的位置（GShard / lucidrains 的优先规则）。论文 Sec. 2.1 指出 Top-1 可以把专家容量减半，对应地 Top-2 的容量取：

$$
C = \left\lceil \frac{2 T \cdot F}{N} \right\rceil
$$

输出 $y_t = \sum_{m} k_t^{(m)} \hat{g}_t^{(m)} E_{e_t^{(m)}}(x_t)$。辅助损失仍只用首选掩码计算，与 Top-1 实验量纲一致。需要说明：全首选排在次选之前的规则使次选容量依赖后续位置的首选数量，仅用于 E5 训练/验证对照，不作为因果自回归生成路径。

---

## 4. 系统架构与模块设计

### 4.1 目录结构

```text
Switch-Transformer-MoE-Reproduction/
├── SPEC.md
├── README.md                   # 运行命令与结果摘要
├── requirements.txt            # torch, numpy, matplotlib, tqdm, pytest
├── configs/
│   └── config.py               # ModelConfig / TrainConfig 与实验 R0-R11 预设
├── data/
│   ├── tokenizer.py            # 字符级 Tokenizer
│   └── dataset.py              # 下载、90/10 切分、训练随机采样、验证固定切块
├── models/
│   ├── attention.py            # 因果多头注意力（F.scaled_dot_product_attention, is_causal=True）
│   ├── dense_ffn.py            # Dense FFN
│   ├── expert.py               # BatchedExperts：[N, D, D_ff] / [N, D_ff, D] 堆叠权重
│   ├── router.py               # Router：噪声、Softmax、Top-k、槽位分配、容量
│   ├── switch_ffn.py           # SwitchFeedForward：capacity / loop 两种执行方式
│   └── transformer.py          # Pre-LN Block 与 TransformerLM（Dense / Switch 共用）
├── losses/
│   └── load_balance.py         # 负载均衡损失与路由诊断指标
├── utils/
│   ├── seed.py
│   ├── metrics.py              # 参数量、激活参数量、JSONL 日志
│   └── plotting.py             # 报告图表
├── tests/
│   ├── reference_dispatch.py   # 论文 dispatch / combine 写法（测试参考）
│   ├── test_router.py
│   ├── test_switch_ffn.py
│   ├── test_load_balance.py
│   └── test_transformer.py
├── notebooks/
│   └── moe_experiment.ipynb    # Colab：挂载 Drive、运行测试与实验、绘图
├── train.py
├── evaluate.py                 # 验证集评估、逐层路由统计、文本生成
├── benchmark.py                # 单卡耗时、吞吐、峰值显存
└── outputs/                    # 运行产物，不进入版本控制
    ├── checkpoints/
    ├── logs/
    └── figures/
```

### 4.2 前向数据流

```text
input_ids [B, S]
  │
  ├─ TokenEmbedding + PositionEmbedding + Dropout ───────────▶ x [B, S, D]
  │
  ├─ × L 个 Pre-LN Block
  │    x = x + Dropout(CausalMHA(LN(x)))
  │    h = LN(x).reshape(T, D)                     # 行优先展平，t = b*S + s
  │    ├─ Dense:  y = DenseFFN(h)
  │    └─ Switch:
  │         Router(FP32): p [T, N] → e, g → pos, keep → aux_loss(截断前)
  │         capacity: Z[N*C+1, D] ← scatter(h) → bmm 专家 → gather × (g*keep)
  │         loop:     for i in N: 取 e==i 且 keep 的行 → 专家 i → 写回 × g
  │    x = x + Dropout(y.reshape(B, S, D))        # 被丢弃 Token 的 y 为 0
  │
  └─ LN → LM Head(与 TokenEmbedding 共享权重) → logits [B, S, V]

loss = CE(logits, targets) + α · Σ_l aux_loss_l
```

### 4.3 接口

#### 配置：`configs/config.py`

```python
@dataclass
class ModelConfig:
    vocab_size: int = 65
    seq_len: int = 64
    d_model: int = 128
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 256                       # Dense-Wide 基线设为 1024
    dropout: float = 0.1                  # 注意力、残差与 FFN/专家隐层共用，保证 Dense 与 Switch 一致
    init_scale: float = 0.1
    ffn_type: Literal["dense", "switch"] = "switch"
    n_experts: int = 4
    top_k: int = 1                        # E5 设为 2
    capacity_factor: float = 1.2
    eval_capacity_factor: float | None = None   # None 表示与训练相同
    drop_tokens: bool = True
    router_jitter: float = 0.01
    moe_impl: Literal["capacity", "loop"] = "capacity"

@dataclass
class TrainConfig:
    batch_size: int = 32
    max_steps: int = 5000
    eval_interval: int = 250
    log_interval: int = 50
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    aux_loss_coef: float = 0.01           # α，Dense 模型忽略
    use_amp: bool = True
    seed: int = 42
    output_dir: str = "outputs"
```

#### 路由：`models/router.py`

```python
@dataclass
class Routing:
    expert_idx: Tensor   # [T, k] int64
    gate: Tensor         # [T, k] 激活精度，已乘 keep
    slot: Tensor         # [T, k] int64，缓冲区行号 r_t；被丢弃者为 N*C
    keep: Tensor         # [T, k] bool
    probs: Tensor        # [T, N] float32，用于 P_i
    capacity: int

class Router(nn.Module):
    def forward(self, x_flat: Tensor) -> Routing: ...
```

#### 专家：`models/expert.py`

```python
class BatchedExperts(nn.Module):
    # w1: [N, D, D_ff]，w2: [N, D_ff, D]，无偏置
    def forward(self, z: Tensor) -> Tensor: ...                      # [N, C, D] -> [N, C, D]，torch.bmm
    def forward_expert(self, i: int, x: Tensor) -> Tensor: ...       # [n, D] -> [n, D]，供 loop 实现使用
```

两种执行方式共用同一组参数，等价测试可以直接比较输出与梯度。

#### Switch 层与损失

- `SwitchFeedForward.forward(x) -> tuple[Tensor, SwitchStats]`。`SwitchStats` 包含：`aux_loss`（标量，FP32）、`expert_counts`（截断前，$[N]$）、`kept_counts`（截断后，$[N]$）、`drop_rate`、`slot_utilization`（保留 Token 数 / $N C$）。
- `losses/load_balance.py`：`load_balancing_loss(probs, top1_idx)` 实现 3.6 节公式；`routing_diagnostics(counts)` 计算 CV、最大/平均负载比、归一化熵。
- `TransformerLM.forward(input_ids, targets=None)` 返回 `logits`、`ce_loss`、`aux_loss`（各层之和，Dense 为 0）、`loss` 与逐层 `SwitchStats`。

### 4.4 参数量与计算量

基准配置下（线性层无偏置，LayerNorm 含偏置，词嵌入与 LM Head 共享）经脚本核算：

| 模型 | 总参数量 | 每 Token 激活参数量 | 每 Token 前向 FLOPs | 说明 |
| --- | ---: | ---: | ---: | --- |
| Dense（$D_{\text{ff}}=256$） | 806,272 | 806,272 | 1.786 M | 与 MoE 计算量对齐 |
| Dense-Wide（$D_{\text{ff}}=1024$） | 1,985,920 | 1,985,920 | 4.145 M（2.32×） | 与 MoE-4 参数量对齐（差 0.15%） |
| MoE-2，Top-1 | 1,201,024 | 807,808 | 1.789 M | |
| MoE-4，Top-1 | 1,988,992 | 809,344 | 1.792 M | 基准 Switch 模型 |
| MoE-8，Top-1 | 3,564,928 | 812,416 | 1.798 M | |
| MoE-4，Top-2（E5） | 1,988,992 | 1,202,560 | 2.579 M（1.44×） | |

上表的 FLOPs 是“有效计算量”，即每个 Token 真正需要的计算。容量缓冲区实现中，专家按 $N C$ 个槽位计算，FFN 部分的实际计算约为有效值的 $F$ 倍（$N=4, F=1.2$ 时 $4 \times 615 / 2048 = 1.20$）。RQ3 关注的正是这部分差异。

---

## 5. 训练与可复现性

### 5.1 数据

- 来源：`https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
- 1,115,394 个字符，65 个不同字符（排序后建立映射）；前 90% 训练（1,003,854 字符），后 10% 验证（111,540 字符），与 nanoGPT 一致。
- 训练：每步随机采样 32 个长度 65 的窗口（输入 64 + 目标偏移 1）。
- 验证：从头不重叠切成 1,742 个窗口，取前 54 个完整批次（1,728 条序列），丢弃最后不足一批的 14 条，使每个验证批的 $T$ 都等于 2048，容量与训练一致（A4）。验证损失为这 110,592 个目标 Token 的平均交叉熵。

### 5.2 优化与精度

- AdamW，$\beta = (0.9, 0.99)$，权重衰减 0.1，LayerNorm 参数与偏置不衰减；学习率 100 步线性 warmup 到 1e-3，余弦衰减到 1e-4；梯度裁剪 1.0。配方来自 nanoGPT 的 `train_shakespeare_char`，所有模型共用。
- 每个实验 5,000 步，每步 2,048 个 Token，共约 1,024 万 Token（约 10 个训练集 epoch）。
- CUDA 上使用 `torch.amp.autocast("cuda", dtype=torch.float16)` 与 `torch.amp.GradScaler("cuda")`；CPU 上使用 FP32，便于本地跑单元测试。

### 5.3 种子、日志与 Checkpoint

- 固定 `random`、`numpy`、`torch` 与 CUDA 种子，默认 42。E1 与 E3 的关键结论（R0、R1、R2、R5）额外用 1337、2026 两个种子重复，报告均值与标准差。
- 日志 `outputs/logs/<run_id>.jsonl`，每行一条记录：`step`、`split`、`ce_loss`、`ppl`、`bpc`、`aux_loss`、`lr`、`step_time_ms`、`tokens_per_sec`、`peak_mem_mb`、`drop_rate`、`slot_utilization`、`cv`、`max_to_mean`、`norm_entropy`、`expert_fracs`（$[L, N]$）。
- `best.pt` 按验证集交叉熵（不含辅助损失）保存，`last.pt` 用于 `--resume`；Colab 中 `output_dir` 指向挂载的 Google Drive。

---

## 6. 实验设计

### 6.1 运行列表

所有 Switch 实验以 **R2（MoE-4，$\alpha = 0.01$，$F = 1.2$，Top-1）** 为基准，每个实验只改变一个变量，R2 在各实验中复用。

| 运行 | 模型 | 改变的变量 | 所属实验 |
| --- | --- | --- | --- |
| R0 | Dense，$D_{\text{ff}}=256$ | — | E1、E2 |
| R1 | Dense-Wide，$D_{\text{ff}}=1024$ | — | E1 |
| R2 | MoE-4 | 基准 | E1–E5 |
| R3、R4 | MoE-2、MoE-8 | $N$ | E2 |
| R5、R6、R7 | MoE-4 | $\alpha$ = 0、0.001、0.1 | E3 |
| R8、R9、R10 | MoE-4 | $F$ = 1.0、1.5、2.0 | E4 |
| R11 | MoE-4 | Top-2 | E5（可选） |

### 6.2 各实验回答什么

| 实验 | 研究问题 | 比较方式 | 论文中的对应结论 | 主要指标 |
| --- | --- | --- | --- | --- |
| **E1** Dense vs Switch | RQ1 | R2 vs R0：计算量相同，参数多 2.47 倍，衡量“只加参数”的收益。R2 vs R1：参数量相同，R1 计算量为 2.32 倍，衡量稀疏用法离稠密上限还差多少 | Switch 优于计算量对齐的稠密模型（Sec. 3，App. D） | 验证 CE / PPL / BPC、训练曲线、参数量、吞吐 |
| **E2** 专家数 | RQ1、RQ3 | R0（视为 $N=1$）、R3、R2、R4 | 专家越多越好，2 个专家起就有收益（Fig. 1，Fig. 12） | 验证 PPL 随 $N$ 的变化、训练-验证差距、负载均衡、显存与耗时 |
| **E3** 负载均衡系数 | RQ2 | R5、R6、R2、R7；网格覆盖 HF 默认值 0.001 与论文值 0.01 | $\alpha = 0.01$ 能较快均衡且不干扰主损失（Sec. 2.2） | 逐层 $f_i$、CV、归一化熵、丢弃率、验证 PPL |
| **E4** 容量因子 | RQ1、RQ3 | R8、R2、R9、R10；训练与评估使用同一 $F$。另对每个 checkpoint 额外以 `eval_capacity_factor=2.0` 评估一次，把“训练时丢弃对学习的影响”和“评估时丢弃对输出的影响”分开 | 较低容量因子（1.0–1.25）在速度-质量上更好（Table 1） | 训练/验证丢弃率、`slot_utilization`、验证 PPL、单步耗时 |
| **E5** Top-1 vs Top-2 | RQ1、RQ3 | R2 vs R11：参数量相同，Top-2 有效计算量多 44% | Top-2 每步质量略好，但速度更慢（Table 1） | 验证 PPL、单步耗时 |

Tiny Shakespeare 只有约 1M 字符，MoE-8 有 3.56M 参数，E2 中出现过拟合、与论文趋势不一致是可能的结果，报告中照实分析训练-验证差距，不预设结论。

### 6.3 指标定义

| 类别 | 指标 | 计算方式 | 解读 |
| --- | --- | --- | --- |
| 语言建模 | CE / PPL / BPC | $\mathcal{L}_{\text{CE}}$（nats）、$\exp(\mathcal{L}_{\text{CE}})$、$\mathcal{L}_{\text{CE}} / \ln 2$ | 越低越好；模型间只比较 CE，不比较含辅助损失的总损失 |
| 负载均衡 | CV、最大/平均负载比、归一化熵 | $\operatorname{std}(f) / \operatorname{mean}(f)$、$N \max_i f_i$、$-\sum_i f_i \ln f_i / \ln N$ | 完全均衡时分别为 0、1、1 |
| 容量 | 丢弃率、槽位利用率 | 被丢弃分配数 / $(T k)$、保留分配数 / $(N C)$（Top-1 时 $k=1$） | 论文报告丢弃率通常低于 1%；利用率低说明空槽位多 |
| 硬件 | 单步耗时、吞吐、峰值显存 | 预热 20 步后计时 100 步（前后 `torch.cuda.synchronize()`）、`torch.cuda.max_memory_allocated()` | 与 4.4 节理论计算量对比 |

### 6.4 单卡基准测试（`benchmark.py`）

在 $B=32, S=64$ 下测量训练步（前向+反向+优化器）的耗时、吞吐和峰值显存：

1. Dense 与 Dense-Wide；
2. MoE-$N$（$N$ = 2、4、8），`capacity` 与 `loop` 两种执行方式；
3. MoE-4 `capacity` 实现在 $F$ = 1.0、1.2、1.5、2.0 下的耗时。

用测得的数据回答两个问题：（a）同一路由决策下，固定形状的批量计算和按专家循环在 T4 上哪个更快，差距随 $N$ 如何变化；（b）$F$ 带来的空槽位计算在实测中占多少。结果与 2.4 节 A3 的理论估计对照，说明单卡 MoE 的速度为什么达不到“计算量不变”的理论预期，以及多卡专家并行在大规模场景中的作用。

---

## 7. 测试与验收

### 7.1 单元测试

| 测试文件 | 用例 | 断言 |
| --- | --- | --- |
| `test_router.py` | 选择性精度 | 在 FP16 autocast 下，`probs` 为 `float32`，`gate` 与输入同 dtype |
| `test_router.py` | 路由噪声 | `train()` 下两次前向的 `probs` 不同；`eval()` 下完全相同；专家输入不受噪声影响 |
| `test_router.py` | 槽位与容量 | 手工构造路由，`pos` 等于先到先得的计数；丢弃数等于 $\sum_i \max(0, n_i - C)$；`drop_tokens=False` 时无丢弃 |
| `test_switch_ffn.py` | 三种执行方式等价 | FP32、`dropout=0`、噪声为 0、存在丢弃的设置下，`capacity`、`loop` 与 `reference_dispatch` 的输出以及对 $x$、$W_1$、$W_2$、$W_r$ 的梯度最大绝对误差小于 1e-5 |
| `test_switch_ffn.py` | 溢出直通 | 让全部 Token 选中专家 0 且 $F = 0.5$：丢弃数等于 $T - C$；被丢弃 Token 的 FFN 输出全为 0；经过整个 Block（`dropout=0`）后与 FFN 子层输入相同 |
| `test_switch_ffn.py` | Top-2 优先级 | 任一专家中，所有次选分配的槽位号都大于该专家的全部首选分配；保留的两个门控值之和为 1 |
| `test_load_balance.py` | 损失性质 | 均匀路由时为 1（容差 1e-5）；全部坍缩时趋近 $N$；梯度只经 $P$ 回传 |
| `test_transformer.py` | 因果性（含路由） | `eval()` 模式下、$B=1$、$F=0.5$（保证发生丢弃）：只修改最后一个 Token，前 $S-1$ 个位置的 logits 误差小于 1e-5 |
| `test_transformer.py` | 参数量 | Dense、Dense-Wide、MoE-2/4/8 的参数量与 4.4 节逐位一致 |

### 7.2 分阶段验收

| 阶段 | 任务 | 验收标准 |
| --- | --- | --- |
| 1 数据与环境 | 项目骨架、配置、Tokenizer、数据加载；Colab 上确认 CUDA 与 FP16 可用 | 词表 65；训练/验证切分与 5.1 节一致；验证集为 54 个形状 $[32, 64]$ 的批次 |
| 2 Dense 基线 | 注意力、Dense FFN、TransformerLM、训练与评估脚本 | 因果性测试通过；R0 训练收敛，日志与 checkpoint 正常落盘，能生成文本 |
| 3 Switch 组件 | Router、BatchedExperts、两种执行方式、负载均衡损失、测试参考实现 | `pytest tests/` 全部通过 |
| 4 集成 | Switch FFN 接入 TransformerLM，完成 R2 | 训练无 NaN/Inf；逐层路由统计完整记录 |
| 5 实验 | R0–R10（及 R11）、补充种子、基准测试、绘图 | 每个运行都有完整 JSONL 日志；图表均由日志生成 |
| 6 报告 | 整理结果、分析与 Colab 演示 | 报告逐条回答 RQ1–RQ3，结论都有对应的实验数据 |

---

## 8. 交付物与报告图表

### 8.1 交付物

1. 源代码、配置、单元测试与 `README.md`。
2. R0–R11 的 JSONL 日志、结果汇总表、最佳 checkpoint、图表。
3. Colab 演示 Notebook `notebooks/moe_experiment.ipynb`。
4. 课程报告：论文原理、复现思路（第 2 节）、实现、实验设置、结果分析、局限。

### 8.2 图表

| 编号 | 内容 | 形式 | 数据来源 |
| --- | --- | --- | --- |
| Fig. 1 | Dense FFN 与 Switch FFN 结构对比：Router → 槽位分配与容量 → 专家 → 门控合并 → 残差，标出辅助损失与溢出直通路径 | 结构图 | — |
| Fig. 2 | R0、R1、R2 的训练与验证 CE 曲线 | 折线图 | E1 |
| Fig. 3 | Dense、MoE-2/4/8、Dense-Wide 的最佳验证 PPL，叠加总参数量与每 Token FLOPs | 柱状 + 折线 | E1、E2 |
| Fig. 4 | R2 验证集上各层各专家的 Token 占比 $f_i$，参考线为 $1/N$ | $[L \times N]$ 热力图 | E1 |
| Fig. 5 | 不同 $\alpha$ 下的最终专家占比、训练过程 CV 曲线与验证 PPL | 多子图 | E3 |
| Fig. 6 | 不同 $F$ 下的丢弃率、槽位利用率、验证 PPL（含 `eval_capacity_factor=2.0` 的结果） | 双轴折线图 | E4 |
| Fig. 7 | 各模型与两种执行方式的单步耗时、吞吐、峰值显存，并与理论计算量对照 | 分组柱状图 | `benchmark.py` |

---

## 9. 风险与应对

| 风险 | 原因 | 应对 |
| --- | --- | --- |
| MoE-8 过拟合 | 数据约 1M 字符，MoE-8 参数 3.56M | 统一 dropout 0.1 与权重衰减 0.1；按验证 CE 保存 `best.pt`；必要时对所有模型同时提高 dropout，保持对照公平；报告训练-验证差距 |
| FP16 数值不稳定 | T4 只能用 FP16，Router Softmax 对数值敏感 | 选择性精度、`GradScaler`、小尺度初始化、梯度裁剪 |
| 单卡 MoE 比 Dense 慢 | 空槽位计算、散射/取回、循环实现的多次小内核与同步 | 属于预期现象，由基准测试量化，作为 RQ3 的分析内容 |
| 结果依赖批次组成 | 容量与丢弃以整批为单位 | 训练与验证批形状固定；验证批次固定不变；生成演示关闭丢弃 |
| Colab 中断 | 会话超时或资源回收 | 日志逐条追加，checkpoint 写入 Google Drive，支持 `--resume` |

---

## 10. 参考资料

1. William Fedus, Barret Zoph, Noam Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. arXiv:2101.03961 (2021) / JMLR 23(120):1–40 (2022). [https://arxiv.org/abs/2101.03961](https://arxiv.org/abs/2101.03961)
2. Dmitry Lepikhin et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*. arXiv:2006.16668 (2020). [https://arxiv.org/abs/2006.16668](https://arxiv.org/abs/2006.16668)
3. Hugging Face Transformers：[`modeling_switch_transformers.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/switch_transformers/modeling_switch_transformers.py)、[`configuration_switch_transformers.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/switch_transformers/configuration_switch_transformers.py)
4. Phil Wang. *mixture-of-experts*. [https://github.com/lucidrains/mixture-of-experts](https://github.com/lucidrains/mixture-of-experts)
5. labml.ai. *Switch Transformer*. [https://nn.labml.ai/transformers/switch/index.html](https://nn.labml.ai/transformers/switch/index.html)、[experiment.py](https://nn.labml.ai/transformers/switch/experiment.html)
6. Andrej Karpathy. nanoGPT：[`data/shakespeare_char/prepare.py`](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare_char/prepare.py)、[`config/train_shakespeare_char.py`](https://github.com/karpathy/nanoGPT/blob/master/config/train_shakespeare_char.py)
7. Barret Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models*. arXiv:2202.08906 (2022)，用于说明 Router Z-Loss 不属于本项目复现范围。[https://arxiv.org/abs/2202.08906](https://arxiv.org/abs/2202.08906)
