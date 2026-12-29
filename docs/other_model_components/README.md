# 其他模型组件

一个 token 经过多层 Transformer 时，先前各层写入的信息沿 residual stream 传递。沿着这条路径，可以分别考察层间怎样交换信息、一组权重可以用几次，以及哪些信息可以直接从参数表中取出。

| 专题 | 阅读线索 | 代表模型 |
|---|---|---|
| [Residual](residual/README.md) | 从 identity skip 和 Norm 放置出发，比较多条 residual stream 与沿深度做 attention 的读写方式。 | DeepSeek-V4、Kimi K3 |
| [Looped Transformer](01_looped_transformer.md) | 将一段 Transformer 展开多次，分别计算参数量、执行深度和 KV cache，再看两轮之间如何传递状态。 | Huginn、GLM-5.4 |
| [Engram](02_engram.md) | 从输入 token 确定查表地址，再由上下文控制写入量。地址确定的时机决定了何时可以预取。 | DeepSeek-V4.1-Flash、Hy4.1 Flash |

这三种设计可以组合使用。GLM-5.4 在每轮结束时通过 gate 更新 residual stream，DeepSeek-V4.1-Flash 则让多个 residual 分支共享一次查表的结果。各模型的其余配置见[前沿开源模型架构速览](../frontier_open_models.md)。
