# 基于 Switch Transformer 的混合专家模型（MoE）复现与实验研究

Reproduction and Experimental Study of Mixture-of-Experts Based on Switch Transformer

本项目以 *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*（Fedus, Zoph & Shazeer, 2021 / JMLR 2022, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)）为理论依据，使用纯 PyTorch 实现 Switch FFN 稀疏专家路由组件，并嵌入小型 Decoder-only Transformer，在 Tiny Shakespeare 字符级语言建模任务上开展对照与消融实验。

完整的技术规范与复现设计见 [SPEC.md](SPEC.md)。
