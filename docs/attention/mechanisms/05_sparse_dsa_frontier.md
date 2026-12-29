# 05 · sparse 路线（三）：动态索引与 KV 压缩

[上一节](04_sparse_trainable.md)介绍了 NSA 如何用压缩分支的 attention 分数挑出值得细读的块。沿着这个思路，如果每个 query head 最多能读 2048 个位置，应该逐个挑出 2048 个 token，还是选择若干个连续块？前者能准确定位分散的线索，后者更方便连续读取 KV。两者的实际开销还取决于多少个 query head 可以共用一次读取。

本篇先用 DeepSeek Sparse Attention（DSA）说明如何训练一个轻量的 indexer，再比较 DeepSeek、Qwen 和 MiniMax 对选择粒度、历史压缩与跨层复用的不同安排。涉及的 [GQA 与 MLA](01_basics_head_sharing.md) 沿用本章的[统一记号](README.md)。

## 1. 索引与主计算

设位置 $t$ 的 query 可以访问前缀中的所有位置。indexer 用较小的向量给候选项打分，选出集合 $S_t$。主 attention 取回相应的 KV，用自己的 query 和 key 重新计算权重。若选中的是原始 token，单个 head 的输出为

$$
o_t=\sum_{j\in S_t}
\frac{\exp(q_t^\top k_j/\sqrt{d_k})}
{\sum_{u\in S_t}\exp(q_t^\top k_u/\sqrt{d_k})}\,v_j.
$$

**索引分数决定哪些位置参与计算，主 attention 分数决定这些位置如何加权。** 若改为按块选择，先将入选的块展开成因果可见的位置，再代入上式。若先压缩主 KV，式中的 $j$ 就指向压缩后的条目，一个条目可能包含多个位置的信息。

## 2. DSA 的逐 token 选择

[DeepSeek-V3.2 报告 §2.1](https://arxiv.org/abs/2512.02556) 说明其架构与 [V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) 相同。两者在 MLA 上加入 lightning indexer，为同一位置的所有 query head 选出一份共享的 token 列表。

![DeepSeek-V3.2 的 attention 结构：绿色部分是新增的 lightning indexer + Top-k Selector，核心 attention 是 MQA-mode 的 MLA](assets/arxiv/2512.02556_dsa_arch.png)

图出自 [DeepSeek-V3.2，Fig. 2](https://arxiv.org/abs/2512.02556)。先看右侧绿色部分，它为当前位置选出一组历史位置。沿着选出的下标回到左侧，主 attention 才从自己的 cache 中取出这些位置的表示。两边都要做点积，但用的是不同的向量。

### 2.1 从 hidden state 得到两套表示

先看一次 decode。位置从 0 开始计数，当前处理位置 $t$，包含当前位置在内有 $N=t+1$ 个可见位置。以下按 [V3.2 的配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) 写出单层、单请求的逻辑形状，暂不考虑多卡切分。

当前输入 $h_t$ 宽 7168。它先经过降维投影和 RMSNorm 得到 1536 维的 query latent $c_t^Q$。从这里分出两路投影，一路生成用于查找位置的 64 个 index query，另一路生成用于读取内容的 128 个主 query。两路共用降维结果，各有自己的上投影。

| 张量 | 形状 | 来源与用途 |
|---|---|---|
| Index query $Q^I_t$ | `[64, 128]` | 从 $c_t^Q$ 投影，每个 index head 一行 |
| Index key $K^I$ | `[N, 128]` | 每个 $h_s$ 单独投影并做 LayerNorm，所有 index head 共用 |
| Index head 权重 $w_t$ | `[64]` | 从 $h_t$ 线性投影，决定各 head 对本次排名的贡献 |
| 主 query | `[128, 192]` | 从 $c_t^Q$ 投影，每个 head 有 128 维内容分量和 64 维位置分量 |
| 主 KV cache | `[N, 512]` 与 `[N, 64]` | 每个位置保存一个 KV latent $c_s^{KV}$ 和一个位置 key $k_s^R$ |

过去位置的 index key 和主 KV 在处理那些 token 时就已写入各自的 cache。现在只需追加当前位置的记录。**index key 回答去哪里读，主 KV 保存读回来要用的内容。** 因而只保存 128 维 index key 无法完成主 attention。

### 2.2 怎样得到每个位置的分数

把当前的 64 个 index query 和所有 index key 相乘，得到形状为 `[64, N]` 的矩阵。每一列对应一个候选位置，每一行代表一个 index head 对这段历史的判断。对每个元素做 ReLU，再沿 head 维加权求和，就把 64 行压成一行。

$$
\begin{aligned}
D_{j,s}&=(q^I_{t,j})^\top k^I_s,\\
I_{t,s}&=\sum_{j=1}^{H_I}w_{t,j}\,\max(0,D_{j,s}),\\
S_t&=\operatorname{TopK}_{0\le s\le t}\bigl(I_{t,s},\min(k,t+1)\bigr).
\end{aligned}
$$

这里沿用报告式 (1) 的写法，将缩放并入 $w_{t,j}$。按[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)配套的推理示例，若线性投影输出为 $\hat w_{t,j}$，忽略量化误差时有 $w_{t,j}=\hat w_{t,j}/\sqrt{H_I d_I}$，其中 $H_I=64$、$d_I=128$。权重只依赖当前 query，对不同历史位置复用。它没有经过 softmax，可以为负。ReLU 在加权之前执行，若先把各 head 的点积加起来，负值就可能抵消另一个 head 的正值。

top-k 在最后的 $N$ 个分数里执行一次，返回位置下标。若一次处理 $B$ 条序列、每条有 $T$ 个 query 位置，逐 head 点积、汇总分数与入选下标的形状依次为 `[B, T, 64, N]`、`[B, T, N]` 和 `[B, T, k]`，最后一维不足时可做 padding。这些是逻辑形状，算子可以分块计算并立即归约 head 维，避免写出第一张大矩阵。

### 2.3 手算一次 top-k {#dsa-example}

假设正在 prefill 长度为 5 的序列，只看位置 $t=3$ 这一行。将 index head 数缩到 2，两个 query 分别取 $(1,0)$ 和 $(0,1)$，缩放后的权重取 $(1,0.5)$，只选两个位置。这样点积恰好等于 index key 的两个坐标，方便检查每一步。

| 位置 $s$ | Index key | ReLU 后的两项 | 加权分数 | 选择结果 |
|---|---|---|---|---|
| 0 | (1, 0) | (1, 0) | 1 | 舍弃 |
| 1 | (0, 3) | (0, 3) | 1.5 | 入选 |
| 2 | (2, 1) | (2, 1) | 2.5 | 入选 |
| 3 | (−1, 2) | (0, 2) | 1 | 舍弃 |
| 4 | (4, 4) | (4, 4) | 6，遮罩后为 $-\infty$ | 未来位置 |

最终返回的下标按分数从高到低为 `[2, 1]`。位置 4 的原始分数最高，若先选再做 causal mask，它就会占掉一个名额，位置 1 也无法补回来。位置 3 虽然可见，却没有入选。因果约束只规定允许访问的范围。

再看这一批中最早的 query。位置 0 只有自己可见，即使定长 top-k 返回了两个槽位，也只有一个有效位置。实现上可以将无效下标标为 `-1` 并在读取时跳过，或在主分支叠加 causal mask。直接用 `-1` 做 PyTorch 高级索引会误读最后一行。

### 2.4 索引分支的数值细节

V3.2 的 index query 和 key 在前 64 维使用 non-interleaved RoPE，主 MLA 的位置分量使用 interleaved RoPE。两种布局怎样配对维度，见 [RoPE](02_position_and_stability.md)。随后索引分支对 query 和 key 施加同一个归一化 Hadamard 变换，再量化为 FP8。由于变换矩阵 $R$ 满足 $R^\top R=I$，在量化前有 $(Rq)^\top(Rk)=q^\top k$。

若 FP8 向量分别配有正的反量化系数 $a_{t,j}$ 和 $b_s$，则打分可以写成

$$
I_{t,s}\approx b_s\sum_j (w_{t,j}a_{t,j})
\operatorname{ReLU}\bigl((\hat q^I_{t,j})^\top\hat k^I_s\bigr).
$$

这解释了为什么 query 的 scale 可以预先乘入 head 权重，而 key 的 scale 可以等到所有 head 求和后再乘。前者对每个候选位置相同，后者被所有 head 共享。不同位置的 $b_s$ 可能不同，排序前仍须把它乘回来。

## 3. 从入选位置到 MLA 输出

### 3.1 共享下标，独立归一化

接着上例，主分支按 `[2, 1]` 取回两份 KV。索引分数 2.5 和 1.5 到这里就完成了选择任务。主分支有自己的 query 和 key，假设两个主 head 对这两个位置算出的 logits 如下，缩放已包含在内。

| 主 head | 位置 2、1 的 logits | 在这两个位置上的 softmax | 加权结果 |
|---|---|---|---|
| A | $(0,\ln 3)$ | $(1/4,3/4)$ | $1/4\times4+3/4\times0=1$ |
| B | $(\ln 3,0)$ | $(3/4,1/4)$ | $3/4\times4+1/4\times0=3$ |

为方便计算，两个 head 都取相同的标量 value，位置 2 为 4，位置 1 为 0。即便用同一份列表、读同样的内容，head A 仍然可以把大部分权重给索引排名第二的位置。真实 MLA 还会为各 head 使用不同的 value 投影。

### 3.2 在 latent 上完成计算

回到 V3.2。按 [MLA 的矩阵吸收](01_basics_head_sharing.md) 将第 $i$ 个主 head 的 key 上投影移到 query 一侧，记 $\tilde q_{t,i}=(W_i^{UK})^\top q_{t,i}^C$。原来 128 维的内容 query 变成 512 维，可以直接与缓存的 $c_s^{KV}$ 点积。再加上 64 维位置分量的点积，就得到主分支的 logit。

$$
\begin{aligned}
\ell_{t,i,s}&=\gamma\left(\tilde q_{t,i}^{\top}c_s^{KV}+
(q_{t,i}^R)^\top k_s^R\right),\quad s\in S_t,\\
a_{t,i,:}&=\operatorname{softmax}_{s\in S_t}(\ell_{t,i,s}),\\
z_{t,i}&=\sum_{s\in S_t}a_{t,i,s}\,c_s^{KV},\qquad
o_{t,i}=W_i^{UV}z_{t,i}.
\end{aligned}
$$

$\gamma$ 沿用吸收前的 QK 缩放，基础值为 $1/\sqrt{128+64}$，长上下文配置还会叠加 YaRN 的修正。矩阵吸收只改变乘法顺序，不能因为现在做了 576 维点积就改用 $1/\sqrt{576}$。

选满 2048 个位置时，128 个主 head 共用 `[2048, 512]` 和 `[2048, 64]` 两组数据，共同产生一张 `[128, 2048]` 的分数矩阵，每行对应一个 head。按行归一化后乘回 latent，产生 `[128, 512]`。每个 head 再投影到 128 维，拼接并经过输出投影，回到 7168 维 residual stream。

### 3.3 用代码复算小例子

下面只计算位置 3，省略投影、RoPE 和量化。用两维 latent 的第二个坐标作为上例的标量 value。最后一行把稀疏 gather 与全长 masked softmax 的输出作比较。

```python
import math
import torch

q_idx = torch.eye(2)
k_idx = torch.tensor([[1., 0.], [0., 3.], [2., 1.], [-1., 2.], [4., 4.]])
w = torch.tensor([1., 0.5])  # 已包含缩放
scores = w @ (q_idx @ k_idx.T).relu()
scores = scores.masked_fill(torch.arange(5) > 3, -torch.inf)
selected, ids = scores.topk(2)
assert ids.tolist() == [2, 1]

# 主分支只读取 ids 指向的行。q 已包含主 attention 的缩放。
latent = torch.tensor([[2., 1.], [1., 0.], [0., 4.], [2., 2.], [9., 9.]])
q = torch.diag(torch.tensor([math.log(3), math.log(3) / 4]))
kv = latent[ids]
probs = (q @ kv.T).softmax(-1)
out = (probs @ kv)[:, 1]
torch.testing.assert_close(out, torch.tensor([1., 3.]))

# 用相同的入选集合构造全长 mask，作为等价性检查。
mask = torch.full_like(scores, -torch.inf)
mask[ids] = 0
ref = ((q @ latent.T + mask).softmax(-1) @ latent)[:, 1]
torch.testing.assert_close(out, ref)
```

用同一组输入对照 FLA 的参考实现，分别取 k 为 1、2、5、7，五个位置的输出均与逐行 gather 一致。最后一组还覆盖了预算大于序列长度的情况。对应的批量实现见 [[fla:fla/ops/dsa/naive.py#L65-L82]] 和 [[fla:fla/ops/dsa/naive.py#L161-L180]]。先算全长 logits 再遮罩便于验证数值，仍然做了全部点积。长序列要省下这部分计算，需要在主分支打分前按索引加载 KV。短 prefill 则可能更适合规则的 masked MHA，详见 [Flash sparse attention](../fa/05_flash_sparse_attention.md)。

## 4. DSA 的两阶段训练

### 4.1 教师分布

离散 top-k 只传递位置下标，语言模型的 loss 无法通过这些整数告诉 indexer 哪个位置值得多给一分。DeepSeek 用主 attention 自己产生监督信号。设本轮参与训练的位置集合为 $A_t$，主分支有 $H$ 个 head，先对每个 head 在 $A_t$ 内做 softmax，再将概率相加并沿位置维做 L1 归一化。由于每个 head 的概率和已经为 1，这等价于取平均。

$$
p_{t,s}=\frac{1}{H}\sum_{i=1}^H a_{t,i,s},\qquad
r_{t,s}=\frac{\exp I_{t,s}}{\sum_{u\in A_t}\exp I_{t,u}},\qquad
\mathcal L^I=\sum_t D_{\mathrm{KL}}(p_t\Vert r_t).
$$

这里 $p_t$ 是教师，$r_t$ 是 indexer 为计算训练损失而归一化的分布。推理时直接按 $I_{t,s}$ 排名即可。要注意运算顺序，先对 logits 求平均再做 softmax，一般得不到相同的教师分布。

### 4.2 从完整前缀切到稀疏集合

[DeepSeek-V3.2 报告 §2.1.1](https://arxiv.org/abs/2512.02556) 从已完成 128K 扩展的 V3.1-Terminus 开始继续预训练。两个阶段使用同一个 KL 目标，主要区别在于哪些位置能提供监督。

| 阶段 | 集合 $A_t$ | 更新哪些参数 | 训练量与学习率 |
|---|---|---|---|
| Dense warm-up | 整个可见前缀 | 冻结主干，只训练 indexer | 1000 步 × 16 条 × 128K，约 2.1B token，`1e-3` |
| Sparse training | 选中的 $S_t$，最多 2048 个位置 | 主干用 LM loss，indexer 用 KL loss | 15000 步 × 480 条 × 128K，约 943.7B token，`7.3e-6` |

为何需要预热？假如一开始就只读 top-k，漏掉的重要位置既不参与主 attention，也拿不到这一行 KL 的直接监督。预热时完整前缀都可见，indexer 可以先学到主分支通常关注哪里。切到稀疏训练后，教师的每个 head 都在入选集合内重新归一化，由此得到的目标可能与截取稠密教师的平均分布再归一化不同。

### 4.3 梯度流向

沿用位置 3 的例子，两个主 head 的概率取平均，得到 $(0.5,0.5)$。indexer 将 $(2.5,1.5)$ 做 softmax 后得到约 $(0.731,0.269)$。将教师和选择集合视为常量，KL 对入选 logit 的梯度为 $r_{t,s}-p_{t,s}$。因此梯度下降会压低位置 2 的相对分数，抬高位置 1 的相对分数。

```python
# 接上例，用独立的叶张量观察 KL 对选中分数的梯度。
logits = selected.detach().requires_grad_()
teacher = probs.detach().mean(dim=0)
loss = torch.nn.functional.kl_div(logits.log_softmax(-1), teacher, reduction="sum")
loss.backward()
torch.testing.assert_close(logits.grad, torch.tensor([0.2310586, -0.2310586]))
```

实际训练要保留从 logits 回到 indexer 参数的计算图。断开的是进入 indexer 的主干表示（包括 $h_t$ 和 $c_t^Q$），以及作为 KL 目标的教师概率。前者避免 KL 通过输入投影更新主干，后者避免主 attention 反过来迁就 indexer。主分支用于加权 value 的概率仍须保留梯度，才能由 LM loss 更新。

## 5. DSA 的计算开销

设序列长为 $N$，每个位置最多选 $k$ 个 token。忽略 head 数和维度后，主 attention 的 prefill 计算量从 $O(N^2)$ 降到 $O(Nk)$。indexer 仍要为每个 query 扫描可见前缀，合计约 $N(N+1)/2$ 个候选位置。因此，**固定 top-k 只限制主分支的计算量，整个 prefill 仍有二次项**。

decode 时可以把这两项换算成具体的读取量。设单请求有 131,072 个可见位置，只看一层的一个 query token。假设 index key 按参考实现以 FP8 存放，每 128 个元素配一个 FP32 scale，主 KV 为方便估算统一按 BF16 计。

| 读取对象 | 逻辑读取量 | 结果 |
|---|---|---|
| 扫描全部 index key | 131,072 × (128 + 4) B | 16.5 MiB |
| 读取入选的主 KV | 2048 × (512 + 64) × 2 B | 2.25 MiB |
| 对照组，稠密读取主 KV | 131,072 × (512 + 64) × 2 B | 144 MiB |

仅看主分支，读取量降至原来的 1/64。把 index key 一起算上，两项合计 18.75 MiB，约为稠密主 KV 读取量的 13%。这是每条记录只读一次的估算，未计中间结果、分页、缓存命中和跨卡复制，实际部署也可以量化主 KV。这个例子解释了为什么继续减小 top-k 收益有限。即使把 2048 减半，省下的也只有 1.125 MiB，索引扫描仍占 16.5 MiB。

[V3.2-Exp 技术报告](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) 在相同的长上下文扩展数据分布下比较了稀疏模型与 V3.1-Terminus。两者在多数评测上的表现接近，长上下文下的单 token 成本则有明显差异。看 [V3.2 报告 Fig. 3](https://arxiv.org/abs/2512.02556) 时可以分别比较 prefill 和 decode 曲线，具体的索引打分与 gather 实现见 [Flash sparse attention](../fa/05_flash_sparse_attention.md)。

## 6. DeepSeek 的 KV 压缩

[DeepSeek-V4](https://arxiv.org/abs/2606.19348) 进一步缩短了 indexer 需要扫描的历史。V4-Pro 和 V4-Flash 都支持 1M 上下文，主干大部分层交替采用 CSA 和 HCA。两者都沿序列维压缩 KV，区别在于压缩后是否还需要做选择。

### 6.1 CSA（Compressed Sparse Attention）

CSA 的结构可以概括为「先压缩，再做 DSA」。

![CSA：Token-Level Compressor 先把 KV 序列压缩，Lightning Indexer 在【压缩后的】序列上打分并 top-k，再加一路 Sliding Window KV Entries，最后送进 Shared Key-Value MQA](assets/arxiv/2606.19348_csa_arch.png)

图出自 [DeepSeek-V4，Fig. 3](https://arxiv.org/abs/2606.19348)。中间的 indexer 选择压缩条目的下标，右侧主分支读取对应的压缩 KV，左侧局部窗口补上最近的原始位置。索引和主 KV 各自压缩，二者按条目编号对齐。

**压缩步长与覆盖范围。** 设步长为 $m=4$，按位置 0–3、4–7、8–11 分组。第 0 条表示来自 0–3，第 1 条合并 0–3 和 4–7，第 2 条合并 4–7 和 8–11。除第一条外，每条都覆盖 8 个位置，但相邻条目重叠 4 个位置。因此每新增 4 个 token 就生成一条记录，序列长度缩短到约四分之一。

**每个通道怎样池化。** 报告式 (9)–(12) 给当前组和前一组分别使用两套投影。把两组投影后的内容按位置堆成 $C\in\mathbb R^{2m\times d_c}$，对应的门控 logits 和位置偏置分别记为 $Z$ 和 $B$。对每个通道 $r$，沿位置维归一化再加权求和。

$$
\alpha_{u,r}=\frac{\exp(Z_{u,r}+B_{u,r})}
{\sum_{v=1}^{2m}\exp(Z_{v,r}+B_{v,r})},
\qquad
c^{\mathrm{Comp}}_{i,r}=\sum_{u=1}^{2m}\alpha_{u,r}C_{u,r}.
$$

不同通道可以侧重不同位置。第一组没有前一组，缺失项的 logit 取 $-\infty$。index key 也按同样的步长和覆盖范围池化，得到 $k^{I,\mathrm{Comp}}_i$。此后沿用 DSA 的打分式，只把候选轴从原始位置 $s$ 换成压缩条目 $i$。

$$
I_{t,i}=\sum_{j=1}^{H_I}w_{t,j}
\operatorname{ReLU}\bigl((q^I_{t,j})^\top k^{I,\mathrm{Comp}}_i\bigr),
\qquad 0\le i<\lfloor t/m\rfloor.
$$

例如位置 10 只能在第 0、1 条中选择，因为第 2 条的池化还会用到位置 11。位置 8、9 虽然已经出现，却不在任何可见的压缩条目中，局部窗口正好提供这些位置的原始 KV。入选的压缩条目直接参加主 attention，不会展开为 8 个原始位置。

### 6.2 HCA（Heavily Compressed Attention）

HCA 的压缩率更高，但不做选择。

![HCA：同样的 Token-Level Compressor 但压缩率 m' 大得多、不重叠，并且【没有 Top-k Selector】——所有 query 稠密地看全部压缩 entry](assets/arxiv/2606.19348_hca_arch.png)

图出自 [DeepSeek-V4，Fig. 4](https://arxiv.org/abs/2606.19348)。HCA 每 128 个位置生成一个条目，相邻组不重叠。若已有 131,072 个历史 token 且恰好对齐块边界，HCA 只需读取 1024 条全局记录。相比之下，CSA 有 32,768 个候选条目，V4-Pro 的 indexer 从中选 1024 条。两层在这个长度上读取的全局条目数恰好相同，但 HCA 以较粗粒度覆盖全部历史，CSA 可以将预算集中到少数相关区域。

继续增长到 1,048,576 个历史 token，HCA 要读 8192 个全局条目，CSA 的主分支预算仍为 1024 条，索引候选则增至 262,144 条。两者都另有 128 个位置的局部窗口。

### 6.3 局部窗口与位置编码

CSA 和 HCA 都将全局压缩条目和最近 128 个位置的原始 KV 放在一起做 attention。即使同一段文本同时出现在压缩历史和局部窗口中，两种表示也各有一项分数。它们共用 softmax 的分母，因此 query 可以直接比较局部细节与远处摘要的相关性。

在进入主 attention 前，每个 query head 和共享的压缩 KV 都会经过 RMSNorm。位置编码只作用在最后 64 维。这里的 KV 同时充当 key 和 value，因此位置 $s$ 的旋转 $R_s$ 也会进入加权输出。模型对位置 $t$ 的输出再做一次反向旋转，利用 $R_{-t}R_s=R_{s-t}$，使每个 value 在这些维度上的贡献只携带相对位置。

此外，每个 head 还保留一个可学习的 [attention sink](02_position_and_stability.md)。设 $U_t$ 包含上述两路可见条目，$l'_h$ 是第 $h$ 个 head 的 sink logit。按报告式 (27)，真实条目的权重为

$$
a_{h,t,s} = \frac{\exp(l_{h,t,s})}{\sum_{u\in U_t} \exp(l_{h,t,u}) + \exp(l'_h)}.
$$

分母中多了一项，真实条目的权重和可以小于 1。所有 head 计算完毕后，grouped output projection 先将各组 head 的输出投影到中间维度，再将各组合并映射回 hidden size，以控制宽输出带来的投影开销。

### 6.4 配置

| | V4-Flash | V4-Pro |
|---|---|---|
| 层数 / hidden | 43 / 4096 | 61 / 7168 |
| 前两层 | 纯 sliding-window attention | HCA |
| 其余层 | CSA 与 HCA 交替 | CSA 与 HCA 交替 |
| CSA 压缩率 $m$ | 4 | 4 |
| CSA top-$k$ | **512** | **1024** |
| HCA 压缩率 $m'$ | **128** | **128** |
| indexer query head / head dim | 64 / 128 | 64 / 128 |
| core query head $n_h$ / head dim | 64 / 512 | 128 / 512 |
| query 压缩维 | 1024 | 1536 |
| output projection 组数 / 中间维 | 8 / 1024 | 16 / 1024 |
| sliding window `w_win` | **128** | **128** |

效率方面：RoPE 维用 BF16、其余部分用 FP8，KV cache 因此约减半；**indexer 更进一步用了 FP4**；top-$k$ 也比 V3.2 更小，用来照顾中短上下文的效率。相对 BF16 GQA-8 head-dim-128 的基线，1M 上下文下 KV cache 能降到 **约 2%**。

稀疏训练的课程安排是：序列长度依次从 4K 到 16K、64K，最后到 1M；**前 1T tokens 做稠密 attention 的 warm-up**；到 64K 阶段才引入稀疏；而在切到全稀疏训练之前，还会先做一小段 lightning indexer 的 warm-up。这套流程**和 V3.2 是同一套两阶段哲学，只是把它从 continued training 阶段挪进了预训练阶段**。

### 6.5 CSA2 的跨层复用

[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) 的 CSA2 将生成历史表示和选择历史位置分开调度。Full 层生成主 KV、index key 和 top-k 索引。Reindex 层复用已有的 KV 和 index key，用自己的 query 重新选择位置。Reuse 层连 top-k 结果也一并复用。

具体看报告 Fig. 5 中的 decoder。第一个 Full 层扫描全部可见位置，给自己的主 attention 选出 512 个位置。同时，它按每 8 个位置一块取块内最高分，保留 2048 个块，由此得到一个最多含 16,384 个位置的候选池。后续 Reindex 层只在池内重新打分，各选出自己的 512 个位置。Reuse 层直接沿用最近一次的 512 个下标，仍用自己的主 query 计算 attention 权重。

这里的 16,384 决定后续 indexer 扫描多大范围，512 决定主 attention 读取多少全局条目。固定候选池使后续重排的成本有了上限，第一个 Full 层仍需扫描完整前缀。各层如何共享全局 KV，见 [CED 与跨层 KV](12_cross_layer_kv_yoco.md)。

## 7. QSA 与 MSA 的块级选择

回到开头的 2048-token 预算。假设一段很长的代码里，函数签名、调用点和错误信息分散在不同文件中。逐 token 选择可以分别取回每个线索。按块选择时，只要一处线索入选，附近几行代码也可能随之读入。块越大，能分别定位的线索就越少，但每次读取的数据越连续。

### 7.1 QSA 的小块选择

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 和 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 每 3 层 Gated DeltaNet 配 1 层 Qwen Sparse Attention（QSA）。QSA 的 indexer 用 4 个 query head 和 1 个共享 key head，最多选 512 个块，每块包含 4 个连续 token，块与块之间可以相隔很远。主分支展开这些块，对其中可见的 token 做 attention。Gated DeltaNet 层保留固定大小的状态，QSA 层仍要保留可供检索的历史 KV。

### 7.2 MSA 与 MSA2 {#msa}

[MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json) 的 [MiniMax Sparse Attention（MSA）](https://arxiv.org/abs/2606.13392) 将 64 个 query head 分成 4 个 GQA 组。每组独立打分，取块内可见 token 的最高分作为块分数。每组最多选 16 个 128-token 块，其中一个名额留给当前块。例如两个历史块的最高分分别为 6 和 2，即使第二块平均分更高，剩下一个名额时也会选第一块。这样一个高分 token 就能带入整块，组内 16 个 head 共用这次读取。

M4 的 MSA2 改为选 128 个 16-token 块。总预算仍是 2048 个位置，但可以覆盖更多分散的线索。全部 128 个 query head 共用一份块列表。算子可以沿 head 维组织矩阵乘，即使块变小，取回的 KV 仍能被充分复用。每个位置只缓存一个 256 维向量，全部维度用于 key，其中不参与 RoPE 的 192 维同时作为 value。主 KV 因此从 M3 每层每位置的 1024 个元素降到 256 个。

![MSA2 的跨层索引、按窗口压缩的 index key 和共享 KV 主分支](assets/arxiv/2612.07395_msa2.png)

图出自 [MSA2，Fig. 1](https://arxiv.org/abs/2612.07395)。中间的 indexer 每 4 个位置池化出一个代表 key。一个 16-token 块有 4 个代表 key，分别与 16 个 index query head 打分，取 64 个分数中的最大值作为块分数。右侧主分支仍读取入选块内逐 token 的 KV。**MSA2 压缩的是索引序列，CSA 还压缩了主分支的历史表示。**

图左侧的跨层连线用于提前取数。从第三层开始，第 $n$ 层的 indexer 读取第 $n-2$ 层 attention 之后、MoE 之前的表示，用自己的参数提前选块。按 FP8 计算，每块的主 KV 恰好占 16 × 256 B = 4 KiB。[M4 的 MFlashKV](https://arxiv.org/abs/2612.11484) 可以在中间两次 MoE 和一次 attention 执行期间，从 SSD 异步取回 HBM 中缺失的块。

## 8. 选择粒度与读取量

把几种设计放到一起，先看选中的是哪种条目，再看主分支实际读取什么。下表列出长前缀下单个 query head 的预算，CSA 和 HCA 另有局部窗口。

| 机制 | 选择单位与预算 | 主 attention 读取的历史 |
|---|---|---|
| DSA（V3.2） | 2048 个独立位置 | 逐 token 的 MLA latent |
| QSA（Qwen4） | 512 块 × 4 个位置 | 块内逐 token 的 KV |
| MSA（M3） | 每组 16 块 × 128 个位置 | 该 GQA 组的逐 token KV |
| MSA2（M4） | 全部 head 共用 128 块 × 16 个位置 | 逐 token 的共享 KV |
| CSA（V4） | Flash 选 512 条，Pro 选 1024 条 | 压缩 KV，每 4 个位置生成一条 |
| HCA（V4） | 每 128 个位置生成一条，全部读取 | 压缩 KV，无 top-k |

前四行的名义预算相同，整层读取的字节数却可能相差很大。估算时还要乘上每条 KV 的宽度、元素字节数和独立的 KV 组数，并另计 indexer 扫描。多卡场景下，位置分布还会影响 [Sparse attention CP](../../parallel/04_cp/05_sparse_attention_cp.md) 的跨卡请求和梯度汇聚。

选中的集合会随 query 改变，当前未被选中的位置仍可能被下一个 token 用到。因此，限制每步读取量并不能让历史状态的大小固定下来。[Kimi K3.1 Pro](09_linear_kda_kimi.md) 只在 24 个检索层使用 DSA，其余 69 层用固定大小的 KDA 状态。下一篇从 [linear attention 的三种计算形式](06_linear_foundation.md) 解释这类状态如何更新。
