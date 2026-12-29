# Looped Transformer

在按顺序堆叠的 Transformer 里，第 54 层的输出通常直接送入第 55 层。GLM-5.4 在这里多走了一步。它将刚刚得到的表示与第 27 层的输入混合，再从第 27 层算到第 54 层，之后才继续向上。两次经过的权重相同，第二次读到的上下文却已经有了变化。

这类沿深度复用一段网络的设计统称为 Looped Transformer。理解它的系统开销，需要把三个量分开看。权重按有多少套不同的参数计数，计算按实际执行的层数计数，而 KV cache 则要看以后每个 query 还会读到哪些历史状态。

## 1. 沿深度展开

把网络分成三段。前段 $P$（prelude）将输入序列 $X$ 编码为 $E$，中段 $R_\theta$（recurrent block）包含一组按顺序执行的 Transformer 层，后段 $C$（coda）把最后一轮的结果送到输出端。用 $r$ 标记轮次，固定执行 $T$ 轮的一种写法是

$$
E=P(X),\qquad S_0=E,\qquad
S_r=R_\theta(S_{r-1}),\qquad
Z=C(S_T).
$$

这里 $S_r$ 的形状始终是 [序列长, hidden size]。每轮都可以在因果 mask 下并行处理整个 prompt，轮与轮之间有先后依赖。若将中段的两层记为 A 和 B，两轮的执行顺序是 A、B、A、B。把 A 连做两次再把 B 连做两次会改变第二次 A 的输入。

递归发生在哪个维度很重要。[KDA](../attention/mechanisms/09_linear_kda_kimi.md) 把状态从前一个 token 传到下一个 token，这里把表示从上一轮传到下一轮。生成显式推理文本时，每输出一个 token，序列会增长一个位置。深度循环每多走一轮，已有位置的表示会更新，序列长度保持不变。两种增加推理计算的方式可以同时使用。

### 权重与执行次数

设三段各有 $p,b,c$ 层，参数量分别为 $W_P,W_R,W_C$。暂时忽略各轮独有的 gate 等小模块，主干满足

$$
W=W_P+W_R+W_C,\qquad
L_{\mathrm{physical}}=p+b+c,\qquad
L_{\mathrm{executed}}=p+Tb+c.
$$

以每层结构相同的 8 层模型为例。取前后各 2 层，中间 4 层执行 3 轮。与普通 8 层模型相比，权重相同，但要多算 8 层。与普通 16 层模型相比，执行层数相同，独立的层权重只有一半。比较论文结果时，固定参数量和固定 FLOPs 会得到不同的对照组。

在 MoE 上还要考虑每轮的路由。第二轮的 hidden state 变了，即便 router 的矩阵不变，两次 top-k 选中的 expert 也可能不同。权重只需存一份，路由、[dispatch 与 combine](../parallel/05_ep/README.md) 仍需逐轮执行。

## 2. 训练循环

[Universal Transformer](https://arxiv.org/abs/1807.03819) 将共享的变换反复作用于各个位置，并引入步数信息，让同一组权重可以区分递归进度。论文也研究了按位置学习何时停止的 Adaptive Computation Time。后续工作将共享范围扩展到连续多层，并把两个问题分开研究。一是每轮能看到哪些输入，二是训练时展开多少轮。

### 输入注入

![Huginn 的 prelude 将输入表示传给每一轮共享模块](assets/arxiv/2502.05171_recurrent_depth.png)

图出自 [Scaling up Test-Time Compute with Latent Reasoning，Fig. 2](https://arxiv.org/abs/2502.05171)。实线传递迭代状态，虚线将同一份输入表示送到每一轮。

Huginn 从随机状态 $S_0$ 出发，每一轮将 $S_{r-1}$ 与 $E$ 沿 hidden 维拼接，再用线性投影恢复原宽度。把这个投影并入中段，就可以写成 $S_r=R_\theta(S_{r-1},E)$。即使经过许多轮，模型仍可直接访问最初的 token 表示。图里绿色方块重复出现，蓝色的 prelude 只算一次。

论文的 3.5B 模型使用 2、4、2 层的布局。训练时从长尾分布采样轮数，平均为 32 轮。取 32 轮时，8 个物理层展开为 132 次层计算。在不同深度都训练过，才有依据考察推理时改变轮数的效果。具体能多算到哪一轮仍有收益，取决于任务和训练分布。

### 共享参数的梯度

把中段展开后，每一份计算都对同一组参数产生梯度。令 $J_r=\partial S_r/\partial S_{r-1}$，将状态视为列向量，末端损失为 $\mathcal L$。沿深度反传得到

$$
g_T=\nabla_{S_T}\mathcal L,\qquad
g_{r-1}=J_r^\top g_r,\qquad
\nabla_\theta\mathcal L=
\sum_{r=1}^{T}
\left(\left.\frac{\partial R_\theta}{\partial\theta}\right|_{S_{r-1},E}\right)^\top g_r.
$$

参数只保留一份梯度和一套 optimizer state，每轮反向需要的激活却各不相同。比如前向算了 32 轮，只保存最后 8 轮的计算图，并在第 24 轮的输出处断开梯度，便只会累加第 25 至 32 轮的直接贡献。这就是 Huginn 主实验采用的 truncated backpropagation。由于 $E$ 在最后 8 轮中仍然作为输入出现，prelude 依然能收到梯度。

[Activation recomputation](../train/06_activation_recompute_offload.md) 也能降低峰值显存，但它在反向时重算丢弃的激活，保留完整的梯度路径。截断反传则连同更早轮次的 backward 一起省去，改变了梯度估计。两者对训练时间和优化结果的影响不同。

### 退出时机

Huginn 在训练中采样轮数，还有一种做法是让模型学习在哪一轮停下来。[Ouro](https://arxiv.org/abs/2510.25741) 在每轮都接上语言模型输出头和一个 exit gate。设模型已经走到第 $r$ 轮，在这一轮退出的条件概率为 $\lambda_r$。若最多执行 $T$ 轮，规定 $\lambda_T=1$，则恰好在第 $r$ 轮退出的概率是

$$
p_r=\lambda_r\prod_{j<r}(1-\lambda_j).
$$

例如三轮的条件概率依次为 0.2、0.5、1，实际退出分布是 0.2、0.4、0.4。第二轮的 0.5 只作用在尚未退出的 80% 上。推理时若用累计概率超过 0.55 作为停止条件，这个位置会在第二轮结束。

训练初期，若 gate 总是偏向第一轮，后面的轮次就很少得到监督。Ouro 为每一轮计算 next-token loss $\mathcal L_r$，在第一阶段优化

$$
\mathcal L_{\mathrm{exit}}=\sum_{r=1}^{T}p_r\mathcal L_r-\beta H(p),
\qquad H(p)=-\sum_{r=1}^{T}p_r\log p_r.
$$

熵正则项鼓励训练早期探索多个深度。第二阶段固定主干，单独校准退出决策。这里的 gate 决定是否继续算下一轮。后面 GLM-5.4 的 gate 控制每一轮写回多少信息，这两个操作对实际计算量有不同影响。

## 3. 各轮的 KV cache

考虑第 $t$ 个 token 进入中段同一物理层的两次计算。写 $h_{t,r}$ 为进入该层投影前的表示，则 $k_{t,r}=W_Kh_{t,r}$。同一个 $W_K$ 作用在不同的 $h_{t,r}$ 上，得到的 key 通常不同。value 同理。

假设 prompt 只有 A、B 两个 token，prefill 完成后采样得到 C，接下来要把 C 作为输入做一步 decode。若要严格复现逐层展开的普通 causal Transformer，处理 C 时应当这样读历史。

| C 所在轮次 | 读到的历史 | 追加的位置 |
|---|---|---|
| 第 1 轮 | A₁、B₁ | 第 1 轮的 C₁ |
| 第 2 轮 | A₂、B₂ | 第 2 轮的 C₂ |

若 prefill 时让 B₂ 覆盖 B₁，C 第一轮看到的历史就变了。**共享权重本身不提供共享 KV 的等价性。** 对每轮都保留完整历史时，设每层每位置占 $s$ 字节，序列长度为 $N$，中段需要 $T b N s$ 字节。这里先忽略 indexer、分页和量化元数据。

如果 A 只跑一轮，C 却要跑两轮，表格中还会缺少 A₂。[Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) 研究了两种处理方式。可以在深层只让仍然活跃的 token 互相做 attention，也可以复用第一轮生成的 KV，让深层 query 仍能访问完整前缀。前者要维护逐轮变化的 token 集合，后者改变了深层读到的表示。自适应深度因此同时影响路由、因果 mask 和 cache 布局。

## 4. GLM-5.4 的两轮计算

[GLM-5.4](https://z.ai/blog/glm-5.4) 从已经预训练的 GLM-5 系列 base 继续训练。它将中间一段固定展开两轮。这里的工程难点在于让已有的后段适应新的输入分布，同时控制百万 token 下的新增历史状态。

![GLM-5.4 的两轮共享层、Damp Gate 和两组 KV](assets/glm_54.png)

图出自 [Z.ai 官方模型卡](https://huggingface.co/zai-org/GLM-5.4)。从左下角沿黑线读前向计算，绿色线表示复用的 KV 和索引。层号从 1 开始。

| 区段 | 物理层号 | 执行次数 | indexer |
|---|---|---|---|
| Prelude | 1–26 | 26 | 前两层各算一次，随后每 4 层算一次 |
| Loop 第 1 轮 | 27–54 | 28 | 7 组各算一次，每组内共享 top-k |
| Loop 第 2 轮 | 27–54 | 28 | 直接读取第一轮相应的索引 |
| Coda | 55–78 | 24 | 6 组各算一次 |

按[开放配置](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json)，文本主干有 78 个物理层，执行 106 次层计算，实际运行 indexer 的次数为 8 + 7 + 6 = 21。第二轮仍要产生自己的 query 并执行 attention 和 FFN。把 106 除以 78 只能得到层执行次数的倍率，无法直接预测 TPOT。

### 每轮写回多少

令 $x_{r-1}$ 为整段 28 层的输入，$u_r$ 为这一轮产生的候选输出。按图中的 Damp Gate，对每个 token 单独计算

$$
\beta_r=\sigma\!\left(w_r^\top\operatorname{RMSNorm}(x_{r-1})\right),\qquad
x_r=x_{r-1}+\beta_r(u_r-x_{r-1}).
$$

两轮各有自己的 gate。若第一轮某位置的 $\beta_1=0.2$，送入下一轮的是原表示的 80% 与候选表示的 20%。这样可以控制整段重复计算对 residual stream 的改变量。官方观察到第一轮通常写得较少，第二轮写得较多，较难的 token 在第一轮也可能有更大的更新。gate 决定更新幅度，两轮都会执行。

### 全局历史与局部更新

第一轮通过 [DSA](../attention/mechanisms/05_sparse_dsa_frontier.md) 选出至多 2048 个历史位置。第二轮保留第一轮的选择结果及其对应层的 KV，同时为自己的新表示保留 128 个位置的 sliding window。对于第二轮任一 query，写 $I_t$ 为第一轮选中的位置，$W_t$ 为当前窗口，实际的候选集合为

$$
\mathcal B_t=\{(1,j):j\in I_t\}\cup\{(2,j):j\in W_t\}.
$$

假设位置 97 既在 top-k 里，又落在窗口里，就有两条记录 $(1,97)$ 和 $(2,97)$。它们的表示不同，要一起进入同一次 softmax。若分别对两组归一化后直接相加，每组都会得到总计为 1 的权重，便丢失了 query 对两组信息的相对偏好。分开计算时可以用 [online softmax](../attention/fa/01_io_awareness_online_softmax.md) 的归并公式恢复共同的分母。

只统计循环段的主 KV，假设两轮单位记录大小相同，则

$$
M_{\mathrm{full}}=2bNs,\qquad
M_{\mathrm{hybrid}}=b\bigl(N+\min(N,128)\bigr)s.
$$

在 1,048,576 个位置上，每个循环层第二轮新增的主 KV 容量仅为第一轮的 1/8192。若前缀还不到 128 个位置，第二轮仍需保存全部局部历史。这里算的是常驻容量，每个 query 读取的条目数仍由 top-k 和窗口共同决定。第一轮的完整历史也必须保留，因为未来的 query 可能选中完全不同的位置。

## 5. 评估循环的收益

测量时可以先固定 prompt 和输出长度，分别报告 prefill 时间、TPOT 和每个请求的 KV 占用，再在同一任务上放开输出长度，观察完成时间与正确率。忽略排队和工具调用时，生成 $m$ 个 token 的总时间近似为

$$
T_{\mathrm{request}}\approx \mathrm{TTFT}+(m-1)\,\mathrm{TPOT}.
$$

例如某任务的输出缩短 10%，在长输出且 TTFT 相近时，TPOT 最多可增加约 11.1% 才能持平。Z.ai 在 **30B 对照实验**中报告部分任务的平均输出缩短约 10%–14%，这个结果不能直接代入旗舰模型的服务延迟。评估时仍需在目标硬件上检查每轮额外的算子、EP 通信和 cache 读取是否抵消了少生成 token 带来的收益。

另一个扩展方向是提前取出频繁出现的局部模式，让 Transformer 将计算用在更依赖上下文的部分。下一篇讨论 [Engram](02_engram.md) 如何实现这种分工。
