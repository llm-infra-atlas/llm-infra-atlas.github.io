# Engram

读到 “Alexander the Great” 的最后一个词时，附近几个 token 已经足以提示这是一个常见的人名。要判断这位人物在当前段落中扮演什么角色，还得看更远的上下文。标准 Transformer 用同一套层逐步完成这两件事。DeepSeek 提出的 Engram 将第一步中的部分工作交给一张可训练的表，再让当前层的 hidden state 决定采纳多少查表结果。

这个分工对推理系统有一个直接影响。**地址只依赖已知的 token ID，使用查表结果的时机却取决于网络深度。** 在两者之间，系统可以预取数据，甚至把大部分表放在 GPU 之外。

## 1. 条件记忆

先比较一次前向中三种不同的读取操作。

| 机制 | 寻址依据 | 读到的内容 | 最早何时知道地址 |
|---|---|---|---|
| MoE | 当前层 hidden state 经过 router | 选中 expert 的参数，随后执行 FFN | token 到达这一层的 router 之后 |
| Sparse attention | 当前 query 与历史 index key 的相关性 | 当前请求中被选位置的 KV | 产生索引所需的表示就绪之后 |
| Engram | 当前位置结尾的若干 n-gram | 训练得到的 embedding 行 | 相关 token ID 已知时 |

Engram 表属于模型参数。同一个 checkpoint 上，不同请求可以访问相同的行。某条请求引入了一个新名字，后文要再找到这次出现的位置，仍然需要 attention 等机制来利用请求内的上下文。推理时读一次表不会把这条请求写进参数。

![Engram 从局部 token 查表并通过上下文 gate 融入 residual stream](assets/arxiv/2601.07372_engram.png)

图出自 [Conditional Memory via Scalable Lookup，Fig. 1](https://arxiv.org/abs/2601.07372)。图右下的两组 token 分别构成 bigram 与 trigram，拼接后的向量在右上分成 key 和 value 两路。左图给出了模块插入 Transformer 的位置。

## 2. 从 token 到表地址

### 规范化与后缀

一个 tokenizer 可能为大小写、前导空格和不同 Unicode 表示分配不同的 ID。若将每一种写法都存成独立的 n-gram，常见模式的训练样本就被分散到很多行。Engram 离线构造一个从原词表到规范 ID 的映射 $P$，用 NFKC、大小写归一化等操作合并部分变体。原论文在一个 128K 词表上将有效词表大小减少约 23%。主干仍使用原来的 token 序列，序列长度也不变。

设原始 ID 为 $x_t$。查表时先取 $z_t=P(x_t)$，再构造以当前位置结尾的连续片段

$$
g_{t,n}=(z_{t-n+1},\ldots,z_t),\qquad n=2,\ldots,N.
$$

假设为便于说明把每个单词看作一个 token，当前输入为 “Only Alexander the Great”。到 Great 时，二阶、三阶和四阶 key 依次对应 “the Great”、“Alexander the Great” 和 “Only Alexander the Great”。每个 key 都只用到了已知前缀。对一个完整 prompt，可以并行生成所有位置的 key。逐 token decode 时，四阶 key 只需另外保留前 3 个规范 ID。

分块处理也要遵守同一个定义。若 prefill chunk 在 “the” 后结束，下一个 chunk 不能从空状态处理 “Great”。同一段文本跨 chunk 时要传递后缀，独立文档打包时则要在文档边界重置后缀，避免拼出从未出现过的词组。

### 多头哈希

即使压缩后的词表只有 10 万项，所有可能的 trigram 仍有 $10^{15}$ 个。Engram 为每个阶数分配 $H$ 张有限大小的表。第 $a$ 个 head 的表有 $M_{n,a}$ 行，每行宽 $d_e$。一次检索为

$$
i_{t,n,a}=\phi_{n,a}(g_{t,n}),\qquad
e_t=\mathop{\mathrm{Concat}}_{n=2,\ldots,N;\,a=1,\ldots,H}
E_{n,a}[i_{t,n,a}].
$$

论文使用轻量的乘法与 XOR 混合各位置的 ID，再按不同的素数表长取模。假设两段输入的混合值恰好是 17 和 28。在表长为 11 的 head 中，两者都访问第 6 行。在表长为 13 的 head 中，它们分别访问第 4 行和第 2 行。即使两段输入共用了一部分参数，拼接后的向量仍有机会将它们区分开。若混合值本身相同，更换模数也无法消除这次冲突。

这里的 head 是并行查表的通道。所有阶数、所有 head 都取一行，数量固定，不需要先计算所有行的打分再做 top-k。

## 3. 上下文门控

同一个 “the Great” 可以指向不同人物。即使表完全没有冲突，静态向量也不够消除歧义。原论文将 $e_t$ 投影成 key 和 value，用该层宽度为 $d$ 的 hidden state $h_t$ 作 query。记 $\mathcal N$ 为 RMSNorm，则

$$
k_t=W_K e_t,\qquad v_t=W_V e_t,\qquad
\alpha_t=\sigma\left(
\frac{\mathcal N(h_t)^\top\mathcal N(k_t)}{\sqrt d}
\right),\qquad
\tilde v_t=\alpha_t v_t.
$$

这里的 gate 是一个标量。只有一份检索结果时，若对单个分数做 softmax，权重会恒等于 1。sigmoid 允许模型在不需要这份信息时将整条分支压低。地址计算与语义判断由此分开，后者必须等 $h_t$ 就绪。

将各位置的输入与 gated value 分别堆成矩阵 $X$ 和 $\tilde V$。原版 Engram 接着用 kernel size 为 4、dilation 为最大阶数 $N$ 的 depthwise causal convolution 混合邻近模式，再写回 residual stream。

$$
Y=\tilde V+\operatorname{SiLU}\bigl(\operatorname{Conv1D}(\mathcal N(\tilde V))\bigr),
\qquad X'=X+Y.
$$

以 $N=3$ 为例，当前位置的卷积可以读到 $t,t-3,t-6,t-9$ 的 gated value。decode 实现因此还要管理先前位置的卷积状态。DeepSeek-V4.1-Flash 保留门控，去掉了这一步。

在 [Hyper-Connections](residual/01_hyper_connections.md) 中，每个位置有多条 residual stream。Engram 让各分支共用查出的 $e_t$ 和 value 投影，为各分支分别计算 key 和 gate。这样每条分支都能独立决定写入量，查表流量不会随分支数成倍增长。

## 4. 表有多大，每步读多少

设共有 $L_e$ 个 Engram 模块，每个模块都使用 2 到 $N$ 阶的表，每个 head 约有 $M$ 行，每元素占 $b$ 字节。忽略投影、量化 scale 和表长的小差异，有

$$
P_{\mathrm{table}}\approx L_e(N-1)H M d_e,\qquad
B_{\mathrm{lookup}}=L_e(N-1)H d_e b.
$$

前者是总参数量，后者是每个 token 在所有模块取出的向量字节数。把表加高一倍，只改变第一项。把每行加宽一倍，两项都会增加，后续投影的输入也变宽。

[DeepSeek-V4.1-Flash 报告 §2.4.2](https://arxiv.org/abs/2609.19969) 与 [1214 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json) 给出了可以直接代入的实例。层号从 0 开始。

| 项目 | 配置与估算 |
|---|---|
| 插入位置 | 第 1、14 层，各一个模块 |
| 每个模块 | 2、3、4 阶各 8 个 head，共 24 张逻辑表 |
| 每张表 | 约 16M 行，每行 256 个 FP8 元素 |
| 总表参数 | 2 × 24 × 16M × 256 ≈ 196.6B |
| 单模块拼接宽度 | 24 × 256 = 6144 |
| 每 token 取出的向量 | 两个模块共 48 行，合计 12 KiB |

196B 量级的表可以与 552B backbone 分开计数。前者以 FP8 存放约需 196 GB，但生成一个 token 只取出约 12 KiB 的表数据。若每秒处理 10 万个 token，假设每次都从远端读取且没有复用，仅向量就需要约 1.23 GB/s。实际链路还要传输 scale、请求和路由信息，小粒度随机访问可能先受延迟或并发请求数限制。投影和门控也要单独计算。

## 5. 训练分片与推理预取

![训练时按行分片，推理时在先前的 Transformer 层计算期间从主机预取](assets/arxiv/2601.07372_systems.png)

图出自 [Engram，Fig. 2](https://arxiv.org/abs/2601.07372)。左侧由不同 rank 持有表的不同部分，右侧将表放在 host memory，利用前几层计算所提供的时间传输选中的行。

### 按行分片

训练时，每个 rank 只持有部分行。已知输入后，可以按持有行的 rank 汇总请求，利用 all-to-all 发出索引并收回向量，再按原 token 顺序拼接。反向传播要把梯度送回拥有这些行的 rank。若多个位置都访问了第 $i$ 行，它们对该行的梯度相加，离散的行号本身无需反传。

V4.1-Flash 报告 §3.1.3 给出了与 pipeline parallelism 的配合方式。每个 stage 在开始处理一批 microbatch 之前，就能为本地 batch 发起预取。反向先缓冲 embedding 梯度，等主干 backward 完成再发回对应 rank。相比 [MoE dispatch](../parallel/05_ep/02_dispatch.md)，这里最有价值的调度条件是能提前知道整批地址。代价是需要为预取结果和延迟发送的梯度留出缓冲。

### 预取的时机

推理时，设从发出请求到向量可用耗时为 $t_{\mathrm{fetch}}$，在用到它之前还要计算 $t_{\mathrm{lead}}$。在传输与计算能独立推进的理想情况下，暴露在关键路径上的等待约为

$$
t_{\mathrm{stall}}\approx\max(0,t_{\mathrm{fetch}}-t_{\mathrm{lead}}).
$$

模块越靠前，越多后续层能利用检索结果，但可用于隐藏传输的时间也越短。V4.1-Flash 第一个模块位于第二个 Transformer block，后台 RDMA 可以与第一个 block 重叠。报告还指出，RL rollout 阶段为减轻 host 内存压力和碎片问题，表会留在 GPU 上。确定性寻址提供了放置选择，具体放在哪里取决于工作负载。

原论文 §6.4 的实验在 H800 上运行 512 条长度为 100 到 1024 的序列，将 100B 表放在 host DRAM。8B dense backbone 的吞吐从约 6316 降到 6140 token/s，下降约 2.8%。这是该批量和硬件下的端到端吞吐结果。小 batch decode 的尾延迟、大规模 EP 的网络竞争需要另测。

## 6. 稀疏参数怎样分配

![在固定预算下调整 MoE 占比的验证损失，以及增大记忆表的独立实验](assets/arxiv/2601.07372_allocation.png)

图出自 [Engram，Fig. 3](https://arxiv.org/abs/2601.07372)。左图固定预算，在 routed expert 和记忆表之间分配参数。右图单独增加表容量，两张图回答的问题不同。

左图横轴 $\rho$ 是分给 MoE 的未激活参数占比，最右端为纯 MoE。向左移动时，模型减少 expert 数量，将省出的容量分给 Engram。论文在约 5.7B 和 9.9B 两组模型上观察到 U 形曲线，将约 20%–25% 的稀疏预算分给表时效果最好。继续扩大表会挤占处理动态上下文的 expert 容量。这个比例来自特定稀疏度与训练预算，不能直接拿生产模型的表参数除以总参数去比较。

不同模型也会调整表的阶数和插入位置。[Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) 将 bigram 与 trigram 表分布在第 1、11、21、31 层，每阶 8 个 head，每个 head 宽 96。[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 则单列 20B n-gram embedding。比较这些方案时，可以先按上面的公式算表和每步的读取量，再查各自采用的融合方式。仅凭 n-gram 这一名称无法确定是否带有原版的卷积和 gate。

## 7. 对照参考实现

DeepSeek 的演示代码将后缀构造、按阶混合和各 head 取模放在 [[engram:engram_demo_v1.py#L262-L303]]，将多张逻辑表加上行偏移后合并查询的部分见 [[engram:engram_demo_v1.py#L305-L324]]。可以用一个简单的检查验证分块实现。对同一条序列分别做整段寻址和分块寻址，在后一块前补足至多 $N-1$ 个历史 ID，去掉补入位置的结果后，两边所有 head 的行号都应相同。

复现数值时还有一处差别。论文式 (4) 直接对归一化点积取 sigmoid，而 [[engram:engram_demo_v1.py#L358-L378]] 先对分数的绝对值做带下界的平方根，再恢复符号。对照 checkpoint 时要核实它实际采用的 gate，不能只对齐查表地址。
