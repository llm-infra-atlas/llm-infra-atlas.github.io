# 01 · 前沿开源模型架构速览

读一个新 checkpoint，可以先看哪些权重需要常驻，再看每个 token 要经过多少次计算，最后看长上下文下哪些状态必须保留。沿着这三条线，GLM-5.4 的循环层、DeepSeek 的 Engram 和 MiniMax 的 MSA2 分别改变了不同的开销。

**本轮核验截至 2026-12-28。** 近期发布以官方模型卡、开放配置与技术报告为依据。下文将已开放的 checkpoint 与仅有报告或产品公告的型号分开标注，历史型号用于对照架构演进。

---

## 0. 参数口径

| 指标 | 比较前先确认 | 典型例子 |
|---|---|---|
| Total parameters | 是否另计记忆表、视觉 encoder 和 draft | Qwen4-35B-A3B 另列 20B n-gram 与 2B MTP |
| Active parameters | 是 prefill 还是 decode，是否重复执行同一组参数 | DeepSeek-V4.1-Flash 分列两个阶段，GLM-5.4 复用中段权重 |
| 层数 | 按物理层还是执行次数，是否包含 MTP | GLM-5.4 的文本主干有 78 层，执行 106 次层计算 |
| Context | 原生长度、扩展长度或服务上限，哪些层保留历史 | Kimi K3.1 Pro 的 KDA 层与 Gated DSA 层采用不同的状态表示 |
| 精度 | 分清训练、发布权重、激活和 KV 的格式 | expert 权重量化可以节省权重显存，KV 容量需另算 |

MoE 的 `E=256, k=8, shared=1` 表示一层有 256 个 routed expert，每 token 选 8 个，另有 1 个始终激活的 shared expert。型号中的 `A` 通常表示激活参数量。下文保留各家原有的统计口径，估算部署资源时还要加上单列的组件。

## 近期发布与结构变化

| 模型与一手来源 | 这次更新改变了什么 | 阅读入口 |
|---|---|---|
| [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | 将中间 28 层执行两轮。第二轮复用第一轮的稀疏索引与全局 KV，另存 128 个位置的局部 KV | [Looped Transformer](other_model_components/01_looped_transformer.md) |
| [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | 前三层也改用 MSA，引入 QAT 和 DSpark | [投机解码](speculative_decoding/06_dflash_dspark.md) |
| [MiniMax-M4 技术报告](https://arxiv.org/abs/2612.11484) | 68 层均用 MSA2，按 16-token 块选择，结合两层 lookahead 与 MFlashKV | [MSA 与 MSA2](attention/mechanisms/05_sparse_dsa_frontier.md#msa) |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 保留 69 层 KDA，将 24 层 Gated MLA 改为 Gated DSA | [KDA 与 Kimi](attention/mechanisms/09_linear_kda_kimi.md) |
| [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | 与首版和 1017 的公开配置一致，发布说明强调并行工具调用与任务耗时 | [CED](attention/mechanisms/12_cross_layer_kv_yoco.md)、[Engram](other_model_components/02_engram.md) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | GDN 与 QSA 按 3:1 交替，原生 1M，单列 n-gram 表与 MTP | [Hybrid](attention/mechanisms/11_hybrid.md) |
| [腾讯 Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) | IndexPool 与 SWA 交替，配合 LatentMoE、四处 Engram 和独立 drafter | [LatentMoE](moe/03_latentmoe.md)、[条件记忆](other_model_components/02_engram.md) |
| [Meta Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) 与 [Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Spark Open 采用 816B MoE，Glimmer 1.5 采用 30B 级 dense 主干，分别面向多卡与本地部署 | [KV cache](serving/03_paged_attention_and_kv_cache.md) |
| [小米 MiMo-V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL) | 延续 60 层 SWA 与 10 层全局 attention 的布局，采用 5 层 SWA drafter | [投机解码](speculative_decoding/README.md) |

其中 M4 的架构可以从论文核对，[官方发布仓库](https://github.com/MiniMax-AI/MiniMax-M4)仍将权重列为后续发布。[Kimi K3.2 Flash](https://www.kimi.com/en/blog/kimi-k3-2-flash) 已公布 1M 上下文和原生图像、视频输入，发布时将权重开放列为后续计划。下表只对有公开结构依据的型号列出参数和层数。

---

## 1. 代表架构对照

下表选取每个 family 中便于比较的代表版本。M4 按报告列出，其余新版本按开放 checkpoint 列出。后文保留前代配置，便于看清同一条技术路线上的变化。

| Family | 代表模型 | Total / Active | 主干层数 | Attention | MoE | Context | 关键变化 |
|---|---|---|---|---|---|---|---|
| DeepSeek | **V4.1-Flash-1214** | 552B + 196B 表 / 8B prefill、16B decode | 20 + 20 | CSA2、SWA | 384，k=6，shared=1 | 1M | CED 与跨层 KV、索引复用 |
| Kimi | **K3.1 Pro** | 2.8T / 104B | 93 | 69 KDA + 24 Gated DSA | 896，k=16，shared=2 | 1M | 检索层由 full 改成 token top-k |
| Qwen | **4-35B-A3B** | 35B / 3B，另计 20B 表和 2B MTP | 40 | 30 GDN + 10 QSA | 256，k=8，shared=1 | 原生 1M | 4-token 选块与 gated residual |
| GLM | **5.4** | 约 754B，双轮计算见 §5.2 | 78，展开 106 | DSA、跨轮共享、局部窗口 | 256，k=8，shared=1 | 1M | 固定两轮，独立写回 gate |
| MiniMax | **M4**（报告） | 2.74T / 66B | 68 | 全层 MSA2 | 384，k=4，shared=1 | 1M | 共享 KV 的 MQA 与提前索引 |
| 腾讯混元 | **Hy4.1 Flash** | 约 220B 含表 / 文本 11.3B | 42 | 12 IndexPool + 30 SWA | 512，k=16，shared=1 | 1M | 4 路 iHC，5 层 DFly2.1 |
| Meta | **Muse Spark Open** | 816B / 42B | 62 | Gated GQA，128 Q / 16 KV | 256，k=8 | 1M | 文本、图像、视频和音频输入 |
| Meta | **Muse Glimmer 1.5** | 约 29.6B 含视觉 encoder | 52 | 39 SWA + 13 全局 | dense | 1M | 全局层 KV 量化，局部层保留 16 位精度 |
| 小米 | **MiMo-V2.6-Pro-RL** | 1.02T / 42B | 70 | 60 SWA + 10 全局 | 384，k=8 | 1M | 5 层 SWA draft |
| Google | **Gemma 4 26B-A4B** | 26B / 3.8B | 30 | SWA 与全局层交替 | 128，k=8 | 256K | 全局层复用 K 作为 V |

早期架构对照见 §11 的 Llama、gpt-oss 和 Mixtral。

---

## 2. DeepSeek V3 至 V4.1

官方：V3 [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)；V3.2 [arXiv:2512.02556](https://arxiv.org/abs/2512.02556)；V4 [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) / [HF collection](https://huggingface.co/collections/deepseek-ai/deepseek-v4)。

DeepSeek 这条线几乎定义了 2025–2026 开源 MoE 的默认骨架：MLA + DeepSeekMoE（细粒度 routed + shared）+ aux-loss-free bias + MTP。本仓库 [`ep`](./parallel/05_ep/README.md) 里贯穿的 `H=7168, E=256, k=8` 就是 V3 量级。

### 2.1 家族表

| | V3 / V3.1 / R1 | V3.2 | V4-Flash | V4-Pro |
|---|---|---|---|---|
| Total / Active | 671B / 37B | 同左 | 284B / 13B | **1.6T / 49B** |
| 层（含结构） | 3 dense + 58 MoE + 1 MTP | 同左 | 43 | 61 |
| Hidden | 7168 | 7168 | 4096 | 7168 |
| Attention | **MLA**（128 heads） | MLA + **DSA**（lightning indexer, top-k=2048） | **CSA / HCA** hybrid；前 2 层 SWA | **CSA / HCA** hybrid；前 2 层 HCA |
| MoE | 256 routed + 1 shared, k=8；sigmoid 打分；**group-limited**（`group_topk=4`） | 同左 | 256 routed + 1 shared, k=6；前 3 层 Hash routing | 384 routed + 1 shared, k=6；前 3 层 Hash routing |
| Residual | 普通 identity | 同左 | **mHC**（`hc_mult=4`） | **mHC**（`hc_mult=4`） |
| Context | 128K | 128K | **1M** | **1M** |
| 精度 | FP8 训练 | 同左 | expert **FP4** + 其余 FP8 | 同左 |
| 预训练 token | 14.8T | 续训 DSA ~0.94T | 32T | 33T |

**R1** 不是新骨架：权重形状与 V3 相同，差别在 GRPO / 长 CoT post-training。V3.1 相对 V3 也几乎只改数据与对齐。

### 2.2 架构跳变

```
V3/V3.1:  MLA（低秩 KV） + DeepSeekMoE + node-limited top-k
    │
    ▼  continued pretrain
V3.2:    同上 + DSA（indexer 先挑 token，再对子集做 MLA）
    │
    ▼  换 attention / residual，MoE 只微调
V4:      CSA(先按 m=4 压 KV，再 DSA) 交错 HCA(按 m'≈128 重压、不再稀疏)
         + mHC 把 residual 扩成 4 路流形约束
         + 去掉 node-limited；affinity 改为 Sqrt(Softplus)
```

官方给出了 1M 上下文下明确的开销数字：V4-Pro 相对 V3.2，单 token decode FLOPs 约为 **27%**、KV 约为 **10%**；Flash 进一步降到 FLOPs 约 **10%**、KV 约 **7%**。CSA 还保留一条未压缩的 sliding-window 分支补充局部信息，并带 attention sink。

MoE 侧 V4 仍是 DeepSeekMoE，但 expert 变宽（`moe_intermediate_size=3072`，V3 为 2048）、每 token 少激活 2 个、前几层改 Hash routing。MTP 配置与 V3 相同（1 层）。并行含义：V3 的 `group_limited_topk` 是拓扑参数（见 [集合通信：原语、算法、NCCL 实现与拓扑映射](./hpc/04_collectives.md)）；V4 明确**去掉了跨 node 数约束**，靠并行策略把效率补回来。

### 2.3 V4.1 的变化

V4.1-Flash 采用 20 层 causal encoder 和 20 层 decoder。长 prompt 的大部分位置只需通过 encoder，decoder 可从边界表示获得全局 KV。局部 SWA 仍有逐层依赖，需要对末尾一段 prompt 做 bounded replay。每个新生成的 token 则要走完整个主干，这使得 prefill 与 decode 的激活参数量分别约为 8B 和 16B。细节见 [YOCO 与 CED](./attention/mechanisms/12_cross_layer_kv_yoco.md)。

Engram 则引入由 token/n-gram 索引的条件记忆。与 MoE 选择并执行 FFN 不同，条件记忆主要查询 embedding 表，再与 hidden state 融合；它增加的参数不能直接按同规模 dense matmul 计算成本估算，也不能因访问稀疏就忽略其存储与搬运成本。参数分项及训练设计见 [V4.1 报告](https://arxiv.org/abs/2609.19969)。

### 2.4 Flash 的两次更新

对比[首版](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)、[1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json) 和 [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json) 的 `config.json`，三份文件内容相同。40 层主干中，产生全局 KV 的层号为 2、8、14、20，产生索引的层还包括 24、28、32、36。第 1、14 层各有一个 [Engram](other_model_components/02_engram.md) 模块。上述编号从 0 开始。

配置相同仍然允许权重、训练方法和使用方式变化。[1214 发布说明](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)指出，在总输出长度相近时，并行调用工具可以减少往返次数和等待。对这样的升级，评估应同时记录任务成功率、工具调用轮数和总完成时间。单看 decode token/s 会遗漏工具等待的变化。推理部署另见 [DeepInfer](serving/09_deepinfer.md)。

---

## 3. Kimi K2 至 K3.2

官方：K2 [arXiv:2507.20534](https://arxiv.org/abs/2507.20534) / [GitHub](https://github.com/MoonshotAI/Kimi-K2)；K3 [arXiv:2607.24653](https://arxiv.org/abs/2607.24653) / [HF](https://huggingface.co/moonshotai/Kimi-K3)。

K2 的经典做法是在 DeepSeek-V3 骨架基础上把稀疏度再提一档：同样采用 MLA 与 DeepSeekMoE 风格的结构，但 expert 更多、attention 头更少。K3 于 2026-07 发布，总参数约 2.8T。

| | K2 / K2.5 / K2.7 Code | **K3** |
|---|---|---|
| Total / Active | 1.04T / 32.6B | **2.78T / 104.2B** |
| 层 | 61（1 dense + 60 MoE） | 93（1 dense） |
| Hidden | 7168 | 7168 |
| Attention | 61× MLA，64 heads | **69 KDA + 24 Gated MLA**（块内 3:1，末层必全局）；96 heads |
| 深度通路 | 普通 residual | **AttnRes**（伪 query 对 embedding + 前块输出做加权） |
| MoE | 384 routed, k=8, shared=1；expert hidden 2048 | **Stable LatentMoE**：896 routed, k=16, shared=2；latent 宽 3584；expert hidden 3072 |
| 激活 | SwiGLU | **SiTU-GLU**（对 SwiGLU 两支做 tanh soft-cap） |
| Context | 128K（K2.7 Code 256K） | **1M** |
| 多模态 | K2.5 起接 MoonViT | 原生；MoonViT-V2 401M / 27 层 |
| 优化器 | MuonClip | Muon + per-head orthogonalization |
| 发布精度 | block-FP8 | QAT：**MXFP4** expert 权重 / MXFP8 激活 |
| MTP | 1 层 | 1 层 |

K3 的 MoE 有一个和 V3 / K2 不同的形状：**LatentMoE**。shared expert 仍走满宽 $d=7168$；routed expert 先把 token 投到 $\ell=3584$ 再计算，因此 896 个 expert 中只激活 16 个这样的稀疏度在计算上才是可行的。负载均衡从 aux-loss-free 的固定步长 bias 换成 **Quantile Balancing**。

Attention 块布局和 Qwen3.5 / 3.8 是同一类 3:1 hybrid（线性层管长序列，周期性全局层管检索）：

```
K3 block:   [KDA → LatentMoE] ×3 → [Gated MLA → LatentMoE] ×1
Qwen3.5/3.8: [Gated DeltaNet → MoE] ×3 → [Gated Attention → MoE] ×1
```

K2.5 / K2.6 / K2.7 的权重形状仍是 K2 这一档（1T-A32B），差别在数据、多模态和对齐，可以不当作新骨架对待。

### 3.1 K3.1 Pro 与 K3.2 Flash

[K3.1 Pro 模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) 同时记录了两项变化。一项是从 K3 开始的大规模联合 RL，另一项是将原本完整读取历史的 Gated MLA 换成 Gated DSA。两代仍有相同的 93 层布局、7168 hidden size 和 3584 维 MoE latent。

[开放配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)列出第 4、8、…、92、93 层为 DSA 层，编号从 1 开始。每个 indexer 有 32 个 128 维 query head，top-k 为 2048。长序列下，69 层 KDA 仍用递推状态，24 层 DSA 仍需保留历史以供选择。变化集中在后者每次执行主 attention 时读取多少历史。

[K3.2 Flash 公告](https://www.kimi.com/en/blog/kimi-k3-2-flash)将其定位为更小、更快的独立型号。公告介绍了由 Pro 分解任务、Flash 并行执行的用法，未给出可供复核的层表，因此不能把 Pro 的 69 + 24 布局沿用到 Flash。

---

## 4. Qwen3 至 Qwen4

官方：Qwen3 [blog](https://qwenlm.github.io/blog/qwen3/) / [HF Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B)；Qwen3.5 [HF 397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)；Qwen3.8 [HF 2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B)。

Qwen 的跳变不在「更深的 MLA MoE」，而在 **3.5 起换成 Gated DeltaNet hybrid**。3.8 是第一次把 Max 级（2.4T）开源；托管的 Qwen3.8-Max 在这套权重上加了视觉、非 thinking、默认 1M。

| | Qwen3-235B-A22B | Qwen3.5-397B-A17B | **Qwen3.8-2.4T-A95B** |
|---|---|---|---|
| Total / Active | 235B / 22B | 397B / 17B | **2.4T / 95B** |
| 层 | 94 | 60 | 92 |
| Hidden | — | 4096 | 8192 |
| Layout | 标准 Transformer + GQA | `15 × (3× GDN→MoE + 1× Gated Attn→MoE)` | `23 × (3× GDN→MoE + 1× Gated Attn→MoE)` |
| 线性attention | — | GDN：64 V / 16 QK，head 128 | GDN：128 V / 16 QK，head 128 |
| 全局attention | GQA 64Q / 4KV | Gated Attn 32Q / 2KV，head 256，RoPE dim 64 | Gated Attn 64Q / 4KV，head 256，RoPE dim 64 |
| MoE | 128 / k=8 | 512 / **10 routed + 1 shared**；expert inter 1024 | 512 / **10+1**；expert inter 2048 |
| Vocab（padded） | — | 248,320 | 248,320 |
| Context | 32K native / 128K YaRN | 262,144 / 可扩 ~1,010,000 | 同左 |
| MTP | — | multi-step | multi-step |
| 开源权重形态 | 文本；thinking 可关 | 含视觉 encoder | **文本-only，thinking 强制开** |

同代还有 **Qwen3.8-27B** 这种 dense 小旗舰（256K），以及更早的 Qwen3 dense 谱（0.6B–32B）和 Qwen3-30B-A3B。理解 3.8 的关键是：激活从 3.5 的 17B 跳到 95B，expert 池仍是 512，变化的是层数、hidden 和 expert 宽度。

### 4.1 Flash-Next 的另一条扩展轴

Flash-Next 保留 3:1 的 GDN hybrid，但全局层改成 Qwen Sparse Attention（QSA）：以 4-token micro-block 为选择单位，预算为 512 blocks，即 2048 tokens；它不是把全局层也改成 recurrent state。原生 context 为 262,144，可扩展至 1M，开放 checkpoint 与托管 Flash 的默认窗口分开记录。

其 51B n-gram embedding 独立于 125B 主模型和 4B MTP，适合研究「增加知识容量却不同比例增加每 token matmul」的路线。Gated Residual 进一步改变深度信息的读写方式。上述定义均来自 [官方 model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)，不能仅按名称把它当成 2.4T Qwen3.8 的等比例缩小版。

### 4.2 Qwen4 的开放配置

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 把上一节的混合结构放进一个 40 层、hidden size 为 2048 的多模态模型。每 4 层中的前三层为 Gated DeltaNet，最后一层为 QSA。QSA 的主分支有 16 个 query head、2 个 KV head，索引分支有 4 个 query head、1 个 key head。每次至多选 512 个 4-token 块。Gated Residual 使用 4 个分支，瓶颈宽度为 256。

沿用模型卡的统计口径，35B 主模型之外还有 20B bigram / trigram embedding，以及 2B 的单层多步 MTP。12 月 7 日更新只调整 MTP，主模型权重保持不变。部署时可单独跟踪 draft 的接受率与吞吐。[Qwen4-Max](https://qwen.ai/blog?id=qwen4-max) 属于另一型号，这里的层数和参数量仅适用于开放的 35B 版。

---

## 5. GLM-4.5 至 GLM-5.4

官方：GLM-4.5 [arXiv:2508.06471](https://arxiv.org/abs/2508.06471)；GLM-5 [arXiv:2602.15763](https://arxiv.org/abs/2602.15763)；GLM-5.2 [Z.ai blog](https://z.ai/blog/glm-5.2) / [NIM card](https://docs.api.nvidia.com/nim/reference/z-ai-glm-5.2)。

GLM 自己的设计哲学和 DeepSeek / Kimi 相反：**宁可更深、hidden 更窄**（4.5 论文原话：deeper models exhibited better reasoning）。5 代接过 DeepSeek 的 DSA，5.2 再把 indexer 做成跨层共享，把窗口推到 1M。

| | GLM-4.5 | GLM-4.5-Air | GLM-5 / 5.1 | **GLM-5.2** |
|---|---|---|---|---|
| Total / Active | 355B / 32B | 106B / 12B | 744B / 40B | **753B / ~40B** |
| 层 | 3 dense + 89 MoE + 1 MTP | 1+45+1 MTP | 80（为减小 EP 通信而减层） | 同 5 代骨架 + IndexShare |
| Hidden | 5120 | 4096 | — | — |
| Attention | **GQA** 96Q / 8KV，partial RoPE，QK-Norm | GQA 96/8 | **MLA-256** + **DSA**（indexer top-k=2048） | DSA + **IndexShare**：每 4 层共用一个 indexer |
| MoE | 160 routed + 1 shared, k=8；sigmoid + loss-free bias | 128 + 1, k=8 | 256 experts, k=8 | 同 5 代 |
| Context | 128K | 128K | ~200K | **1M** |
| 预训练 token | 23T | — | 28.5T | mid-train 起带 IndexShare（128K） |

4.5 相对 V3 / K2 的对照（官方 Table 1）值得记住：同样约 32B 激活，GLM 用 **96 层量级、hidden 5120、160 expert**，而 V3 是 61 层 / 7168 / 256 expert。5 代把 expert 扩到 256、层数压回 80，并在 mid-train 之后用很小的 token 预算（官方写 20B）把 MLA 续训成 DSA。

5.2 的 IndexShare：每 4 个 transformer 层共享一个轻量 indexer，只在这 4 层的第一层算 top-k，后 3 层复用。官方数字是 1M 上 indexer 相关 FLOPs 降约 **2.9×**。KV 体积并不按同样比例下降——长上下文的瓶颈从算力转移到 KV 容量，这是 serving 侧的关键事实。

### 5.1 5.3 与 5.3-Flash

[GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) 的官方卡片明确写明沿用 GLM-5.2 的 base，改进来自 post-training。因此上表中的 5.2 骨架可继续作为这一分支的参考，版本升级不能自动算作 attention 架构升级。5.3-Flash 则是独立发布的原生多模态 `glm5_next` 模型，应按[其自身卡片](https://huggingface.co/zai-org/GLM-5.3-Flash)与配置核对；两个 checkpoint 的许可也应分别查看，不沿用 family 的旧标签。

### 5.2 GLM-5.4 的共享中段

[官方说明](https://docs.z.ai/guides/llm/glm-5.4)将 GLM-5.4 定位在 750B 量级。[BF16 checkpoint](https://huggingface.co/zai-org/GLM-5.4-BF16) 的 safetensors 合计约 754B 个参数。[文本配置](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json)中，hidden size 为 6144，前 3 层使用 dense FFN，其余层有 256 个 routed expert，每次选 8 个，另有 1 个 shared expert。模型还带有 24 层视觉 encoder。

文本主干由 26 层 prelude、28 层循环段和 24 层 coda 组成。中段两轮执行相同的层权重，每轮末尾用独立 gate 写回。第一轮每 4 层产生一次 top-k，第二轮直接复用对应的选择结果和全局 KV，再增加自己的 128-token 窗口。这样多出了 28 次层计算，却只需要为第二轮增加局部历史。参数驻留、每步计算和缓存容量的推导见 [Looped Transformer](other_model_components/01_looped_transformer.md)。

---

## 6. MiniMax Text-01 至 M4

[Text-01](https://huggingface.co/docs/transformers/main/model_doc/minimax) 共 80 层，456B 总参数，每 token 激活约 45.9B。它每 7 层 Lightning Attention 配一层 softmax attention。[M2](https://arxiv.org/abs/2605.26494) 将激活量降到约 10B，总参数为 230B。它的 62 层均使用 GQA，48 个 query head 共享 8 个 KV head。M3 开始保留逐 token 的历史，按块选择要读的 KV。随后两次更新分别改变了采用稀疏 attention 的层数，以及每个稀疏层自己的数据布局。

| | [M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json) | [M3.1 Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | [M4 报告](https://arxiv.org/abs/2612.11484) |
|---|---|---|---|
| Total / Active | 约 428B / 23B | 约 428B / 23B | 2.74T / 66B |
| 文本主干 | 60 层，前 3 层 full | 60 层，全层 MSA | 68 层，全层 MSA2，前 4 层 FFN 为 dense |
| 稀疏层主分支 | GQA，64 Q / 4 KV | 同左 | 128 Q，共享一份 256 维 KV |
| 选择预算 | 16 块 × 128 token | 同左 | 128 块 × 16 token |
| MoE | 128 routed，top-4，1 shared | 同左 | 384 routed，top-4，1 shared |
| Context | 1M | 1M | 1M |

M3.1 Flash 还引入 QAT，并将早期的 EAGLE 类 MTP 换成 DSpark。M4 的主要变化是 [MSA2](attention/mechanisms/05_sparse_dsa_frontier.md#msa) 将选块与读取 KV 的时机分开。第 n 层的索引分支提前两层启动，主分支仍然等到第 n 层才执行。MFlashKV 借这段时间从 SSD 等存储介质取回缺失块。

[M4 报告](https://arxiv.org/abs/2612.11484)还描述了多教师 [on-policy distillation](post_train/algorithms/04_opd.md)。先在多个集群训练 28 个领域专长的 RL 模型，再将能力蒸馏到统一模型。这里的 28 个教师是后训练阶段的模型，表中的 384 个 routed expert 才是单层 FFN 的组成部分。

---

## 7. 腾讯混元 Hy3 与 Hy4.1 Flash

[Hy3 preview](https://github.com/Tencent-Hunyuan/Hy3-preview) 采用全层 GQA。到了 [Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash)，混元同时调整了历史 KV 的读取方式和 expert 的计算宽度，还将部分参数分给了 Engram。

| | Hy3 preview | Hy4.1 Flash |
|---|---|---|
| Total / Active | 295B / 21B，另计 3.8B MTP | 约 220B 含 Engram，文本每 token 激活 11.3B |
| 主干层数 | 80 | 42，含 1 层 dense 和 41 层 MoE |
| Hidden / dense FFN | 4096 / 13312 | 3072 / 13824 |
| Vocab | 120,832 | 120,832 |
| Attention | GQA，64 Q / 8 KV | MLA，12 层 IndexPool + 30 层 SWA |
| MoE | 192 experts，top-8 | 512 routed，top-16，1 shared，latent 宽 1536 |
| Context | 256K | 1M |
| 投机解码 | 1 层 MTP | 5 层 DFly2.1 |

Hy4.1 Flash 的模型卡分别列出 155.5B 主干、63.5B Engram、0.43B ViT 和 0.85B DFly2.1，合计约 220B。与 DeepSeek-V4.1-Flash 比较时，要注意这里的 220B 已经包含记忆表。

42 层主干先放 2 层 IndexPool，再重复 10 组「3 层 SWA 加 1 层 IndexPool」。SWA 只看最近 512 个位置，IndexPool 则能从长历史中选出至多 2048 个位置。第 1、11、21、31 层还通过 bigram 和 trigram 查询 [Engram 表](other_model_components/02_engram.md)，层号从 0 开始。

---

## 8. Meta Muse

Meta 在 2026 年 10 月发布了 [Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)，12 月又发布了 [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)。两者都有可下载的权重。Spark Open 采用 Muse Model License，下载前需要申请访问。Glimmer 1.5 的模型卡标注为 Apache 2.0。

| | Muse Spark Open 816B-A42B | Muse Glimmer 1.5 30B |
|---|---|---|
| 参数量 | 816B，每 token 激活约 42B | 约 29.6B，含视觉 encoder |
| 文本主干 | 62 层，hidden 8192 | 52 层，hidden 6656 |
| FFN | MoE，256 个 expert，top-8 | Dense SwiGLU，中间宽度 19,968 |
| Attention | Gated GQA，128 Q / 16 KV，head dim 64 | Gated GQA，32 Q / 2 KV，head dim 128 |
| 输入 | 文本、图像、视频、音频 | 文本、图像、视频 |
| Context | 1M | 1M，配置上限 1,048,576 |
| 发布格式 | BF16、NVFP4 | BF16、INT4、NVFP4，另有 GGUF 等分发版本 |

Spark Open 和下一节的 MiMo-V2.6-Pro-RL 都标注每 token 激活约 42B。要估算长上下文的显存开销，还需看有多少层保存完整历史。按 [Spark Open 的架构说明](https://huggingface.co/blog/meta-muse-spark-open)，每个位置跨 62 层需要缓存 2 × 16 × 64 × 62 = 126,976 个 KV 元素。若全部使用 BF16，一个 1,048,576-token 请求仅 KV 就需要约 248 GiB。这是整个模型的合计量，部署时还要按并行方式分摊到各卡。

[Glimmer 1.5 的配置](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json)则每 4 层安排 3 层 SWA 和 1 层全局 attention。39 层 SWA 采用 2048-token 窗口并使用 RoPE，13 层全局 attention 不使用 RoPE。按同样的 BF16 口径，满长时全局层的 KV 约为 13 GiB，局部层合计只有 78 MiB。由此也能理解官方量化版的选择。全局层 KV 使用 NVFP4 或 INT4，局部层 KV 保留 16 位精度。加速生成另有独立的 5 层 [DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)，它不计入上表的 52 层文本主干。

---

## 9. 小米 MiMo V2.5 至 V2.6

小米 MiMo 把大部分 attention 层限制在短窗口内，周期性地插入能回看完整历史的全局层。对照 [V2.5-Pro](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro) 和 [V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL)，两代 Pro 的主干布局保持一致，投机解码使用的 draft 则有明显变化。

| | V2.5 | V2.5-Pro | V2.6-Pro-RL |
|---|---|---|---|
| Total / Active | 310B / 15B | 1.02T / 42B | 1.02T / 42B |
| 主干层数 | 48 | 70 | 70 |
| Hidden | 4096 | 6144 | 6144 |
| Attention | 39 SWA + 9 全局 | 60 SWA + 10 全局 | 60 SWA + 10 全局 |
| SWA 窗口 | 128 | 128 | 128 |
| MoE | 256，top-8 | 384，top-8 | 384，top-8 |
| 投机解码 | 3 层 MTP | 3 层 MTP | 5 层 SWA，窗口 1024 |
| Context | 1M | 1M | 1M |

两代 Pro 的主干均采用 GQA，128 个 query head 共享 8 个 KV head，QK 和 V 的 head dimension 分别为 192 和 128。V2.6-Pro-RL 的主干和 drafter 都用了 SWA，窗口却相差 8 倍。主干以 128 个位置为局部窗口，drafter 可以访问最近 1024 个位置，一次前向提出 7 个候选 token，再由主模型并行验证。V2.6 还发布了 [Pro-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD)，比较这两个 checkpoint 时还要区分后训练路径。

---

## 10. Google Gemma 4

[Gemma 4](https://arxiv.org/abs/2607.02770) 面向本地部署，包含多个 dense 型号和一个 MoE 型号。[26B-A4B 的配置](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json)列出 30 个文本层，每个 MoE 层从 128 个 expert 中选出 8 个。

| | E2B | E4B | 12B | 26B-A4B | 31B |
|---|---|---|---|---|---|
| 形态 | dense + per-layer embed | 同左 | dense，**encoder-free** | **MoE 26B / 3.8B active** | dense |
| 视觉 / 音频 | ViT 150M + USM 305M | 同左 | 无独立 encoder，patch/chunk 直投 | ViT 550M | ViT 550M |
| Attention | 本地 SWA : 全局 = 4:1 | 5:1 | 5:1；全局层 **K 复用为 V** | 同左 | 同左 |
| PE | 局部 RoPE；全局 p-RoPE (p=0.25) | 同左 | 同左 | 同左 | 同左 |
| 其他 | thinking；MTP drafter；QAT | 同左 | 同左 | 同左 | 同左 |

全局 KV 相对朴素 GQA 还能再压缩一截（官方写到 37.5%），靠的是「全局层 values=keys + p-RoPE」。12B 把 550M ViT / 305M 音频 encoder 换成一次大 matmul，是为了减少碎片化显存，而不是为了提升精度指标。

---

## 11. 其他开源模型族

### 11.1 Meta Llama 3.1 与 Llama 4

[Llama 3.1 405B](https://huggingface.co/meta-llama/Llama-3.1-405B) 是大规模 dense 模型的代表。[Llama 4](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) 将原生图文输入与 MoE 结合，适合观察激活参数量相近时，扩大 expert 池对权重存储的影响。

| | Llama 3.1 405B（经典 dense） | 4 Scout (17B×16E) | **4 Maverick (17B×128E)** |
|---|---|---|---|
| Total / Active | 405B / 405B | 109B / 17B | **400B / 17B** |
| MoE | 无 | 16 routed + shared，**top-1** | 128 routed + shared，**top-1** |
| FFN | dense | MoE | dense 与 MoE 交替 |
| 多模态 | 文本模型 | **early fusion** 原生图文 | 同左 |
| Context | 128K | **10M** | 1M |
| 预训练 token | ~15T 量级 | ~40T | ~22T |
| 发布 | 2024-07 | 2025-04 | 2025-04 |

Scout 与 Maverick 每 token 都激活约 17B 参数，但后者有 128 个 routed expert，总权重规模接近前者的 4 倍。[模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md)还列出了两者不同的预训练规模和上下文长度。Maverick 的 MoE 层让每个 token 使用 1 个 routed expert 和 1 个 shared expert。

### 11.2 OpenAI gpt-oss

[gpt-oss](https://openai.com/index/introducing-gpt-oss/) 于 2025 年 8 月发布，采用 Apache 2.0。两个型号都交替使用短窗口与全局 attention，主要差异在层数和 expert 池的大小。

| | gpt-oss-20b | **gpt-oss-120b** |
|---|---|---|
| Total / Active | 20.9B / 3.6B | **116.8B / 5.1B** |
| 层 | 24 | 36 |
| Residual 宽 | 2880 | 2880 |
| MoE | 32 experts, k=4，SwiGLU | 128 experts, k=4 |
| Attention | 交替 **banded SWA (128)** / full；GQA 64Q / 8KV；head dim 64；**attention sink** | 同左 |
| PE | RoPE + YaRN → 131,072 | 同左 |
| 发布量化 | MXFP4（20b ~16GB，120b 单卡 80GB 可跑） | 同左 |

[模型卡](https://arxiv.org/abs/2508.10925)中的 120b 每 token 激活约 5.1B 参数。top-4 路由减少每步要执行的 FFN 计算，MXFP4 则降低 expert 权重的常驻显存。估算单卡能否放下整个模型时，仍要从总参数量与存储格式出发。

### 11.3 Mistral Mixtral

[Mixtral 8×7B](https://arxiv.org/abs/2401.04088) 于 2023 年 12 月发布，总参数约 47B，每 token 激活约 13B，支持 32K 上下文。每层有 8 个 expert，router 为每个 token 选择其中 2 个。该层的 GQA 仍会访问全部可见历史。这个例子将两类稀疏性分得很清楚，MoE 选择参与计算的 FFN，sparse attention 选择要读取的历史位置。

---

## 12. 术语速查

| 词 | 一句话 | 往哪看 |
|---|---|---|
| **MLA** | 把 KV 压进低秩 latent，decode 用 MQA 模式共享一份压缩 KV | [Attention 机制](./attention/mechanisms/README.md)；V3 是范本 |
| **DSA** | lightning indexer 选 token，主分支 prefill 为 $O(Lk)$，全量索引仍有二次项 | V3.2、GLM-5、K3.1 Pro |
| **CSA / HCA** | 先沿序列把每 $m$ / $m'$ 个 KV 压成一条，CSA 再 DSA，HCA 只做重压 | V4 |
| **Gated DeltaNet / KDA** | 线性attention（递推状态，KV 不随 $L$ 涨）；KDA 是带 channel-wise forget 的 delta-rule | Qwen3.5/3.8、K3 |
| [MSA / MSA2](attention/mechanisms/05_sparse_dsa_frontier.md#msa) | 从 GQA 分组选块到所有主 head 共用索引，第二代提前两层选块 | MiniMax-M3、M4 |
| [Looped Transformer](other_model_components/01_looped_transformer.md) | 沿深度重复执行共享层，分别设计跨轮状态与历史 KV | GLM-5.4 |
| [Engram](other_model_components/02_engram.md) | 输入 n-gram 确定表地址，上下文控制写入量 | DeepSeek-V4.1-Flash、Hy4.1 Flash |
| **SWA** | 固定窗口局部attention，通常和少量全局层交替 | gpt-oss、Gemma 4、MiMo |
| **mHC** | 把 residual 扩成 $n$ 路，并把混合矩阵约束到双随机流形，防止深栈爆炸 | V4；原文 [arXiv:2512.24880](https://arxiv.org/abs/2512.24880) |
| **AttnRes** | 每层用学到的伪 query 对 embedding 和前块输出做加权，深度上可「回看」 | K3 |
| **DeepSeekMoE** | 细粒度 routed + 少量 shared；aux-loss-free bias；常配 group-limited top-k | [01 · Router 与 Dispatch 前的 Preprocess](./parallel/05_ep/01_router_and_preprocess.md) |
| **LatentMoE** | routed expert 走降维 latent，shared 走满宽；才能支撑 896×16 的规模 | K3 |
| **MTP** | 训练时多步预测，推理当 draft head | 几乎所有 2025+ 旗舰 |
| **YOCO / CED** | 边界 hidden 生成供上层使用的 KV，减少跨层重复与 prompt 计算 | [跨层 KV 共享](./attention/mechanisms/12_cross_layer_kv_yoco.md) |
| **IndexShare** | 多层复用同一个 DSA indexer 的 top-k | GLM-5.2 |

---

## 13. 来源

历史榜单入口（不是本次架构更新依据）：[Artificial Analysis · Large Open Source](https://artificialanalysis.ai/models/open-source/large)、[LMArena](https://arena.ai/leaderboard)。逐条数字以各节链接的 model card / 技术报告为准；V4-Flash 的层数 / hidden / expert 数对齐官方 `config.json` 口径（与 Pro 的 [HF config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-Base/blob/main/config.json) 同一套字段）。

主要报告：

- [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969)、[Engram](https://arxiv.org/abs/2601.07372)、[GLM-5.4](https://z.ai/blog/glm-5.4)、[MSA2](https://arxiv.org/abs/2612.07395)、[MiniMax-M4](https://arxiv.org/abs/2612.11484)
- DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437)；V3.2 [2512.02556](https://arxiv.org/abs/2512.02556)；V4 [2606.19348](https://arxiv.org/abs/2606.19348)
- Kimi K2 [2507.20534](https://arxiv.org/abs/2507.20534)；K3 [2607.24653](https://arxiv.org/abs/2607.24653)
- Qwen3 blog；Qwen3.5 / 3.8 HuggingFace model card
- GLM-4.5 [2508.06471](https://arxiv.org/abs/2508.06471)；GLM-5 [2602.15763](https://arxiv.org/abs/2602.15763)；GLM-5.2 [z.ai/blog/glm-5.2](https://z.ai/blog/glm-5.2)
- MiniMax-M2 [2605.26494](https://arxiv.org/abs/2605.26494)；MSA [2606.13392](https://arxiv.org/abs/2606.13392)
- Llama 4 model card；gpt-oss [2508.10925](https://arxiv.org/abs/2508.10925)；Gemma 4 [2607.02770](https://arxiv.org/abs/2607.02770)
- [腾讯混元 Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash)、[Meta Muse Spark Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)、[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)、[小米 MiMo-V2.6-Pro-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL)

下一篇：继续读 [Attention 机制](./attention/mechanisms/README.md) 看生产模型里的 attention 变体；MoE 数据通路见 [Expert Parallelism (EP)](./parallel/05_ep/README.md)。
