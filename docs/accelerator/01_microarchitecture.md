# 微架构

NVIDIA Blackwell 和真武 M890 都按线程块分配工作，由 warp 发射矩阵和向量指令。昇腾 950 把矩阵运算和向量运算分别交给独立调度的 Cube Core 和 Vector Core。这种差异决定了矩阵乘的部分和存在哪里，以及后续算子如何读取结果。

## 计算单元与数据布局

假设要算一个 128 × 128 的输出块，沿 K 维每轮取 64 个元素。每一轮从左矩阵 A 取 128 × 64，从右矩阵 B 取 64 × 128。两个 BF16 输入块各占 16 KiB。逐轮累加时，FP32 部分和要占 64 KiB，直到最后一轮才把结果写回。

实际硬件会把这个块再切成许多条矩阵指令。无论切得多细，设计者都要给三类数据找位置。输入块要能在多条指令间复用，部分和要跨 K 步保留，下一轮输入最好在本轮计算时就开始搬。下表按职责对齐，便于读后面的图。

| 工作 | NVIDIA Blackwell | 昇腾 950 | 真武 M890 |
|---|---|---|---|
| 为计算分配工作 | SM 驻留 CTA，warp 发射指令 | Cube Core 和 Vector Core 独立调度，混合算子跨核协作 | CU 驻留 block，warp 发射指令 |
| 准备矩阵输入 | TMA 异步搬到 shared memory | MTE 搬到 L1，再到 L0A / L0B | AIU 异步搬到 TSM，再加载寄存器片段 |
| 矩阵乘与累加 | 第五代 Tensor Core，累加到 TMEM | Cube，累加到 L0C | TFU，典型路径累加到向量寄存器 |
| 做归一化与逐元素运算 | warp 通过寄存器执行算术和特殊函数 | Vector Core 使用 Unified Buffer 和向量寄存器 | VALU、SFU 使用向量寄存器 |
| 共享和复用的边界 | SM 内共享存储，cluster 可跨 CTA 协作 | 同一 AI 子系统内有 Cube 与 Vector 直连通路 | block 内用 TSM，多个 CU 在 CE 内共享 L2 |

SM、AI 子系统和 CU 各自包含的硬件不同。用它们的数量比较算力会漏掉每次发射能完成多少运算、片上数据能否及时送达这两项关键差异。

## 调度与片上存储

### Blackwell 的 SM

![Blackwell Ultra SM 内部的四个分区、Tensor Memory 与 TMA](./assets/nvidia_blackwell_ultra_sm_architecture.png){ width="620" }

> 图 1　[NVIDIA Blackwell Ultra 架构，图 2](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/)。从底部的共享存储往上看，每个分区都有调度器、寄存器、Tensor Core 和普通算术单元。

一个 CTA 是 CUDA 的一个线程块，warp 由 32 个线程组成。图中 SM 分成四个分区，每个分区画有 64 KB Tensor Memory，合起来是 256 KB TMEM。最下方另有一块 256 KB 的 L1 与 shared memory 组合存储。它和 TMEM 用途不同，前者的全部容量也不能都分给一个线程块。[Blackwell 调优指南](https://docs.nvidia.com/cuda/blackwell-tuning-guide/)给出计算能力 10.0 的每 SM 上限为 228 KB shared memory、64K 个 32 位寄存器、64 个驻留 warp。

对上面的 128 × 128 输出块，用 TMA（Tensor Memory Accelerator）把 A 和 B 预取到 shared memory，两个流水阶段需要 64 KiB 输入空间。消费方等待相应阶段就绪，再发出 `tcgen05.mma`。一条常用路径让 Tensor Core 直接从 shared memory 取操作数，FP32 累加结果留在 TMEM。等 K 循环结束，[epilogue 才按小块读回寄存器](https://docs.nvidia.com/cutlass/4.8.0/media/docs/pythonDSL/cute_dsl_api/utils_sm100.html)，完成缩放、加偏置或类型转换。这样，64 KiB 部分和在主循环里不必一直占着通用寄存器，最后读出和转换时仍需预算寄存器。

[Rubin 的 TMA 更新](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)允许在搬运指令中覆盖描述符的指针、stride 等字段。在 grouped GEMM 中，多个形状相同、起始地址不同的矩阵可以复用一份布局描述，减少修改和重新读取描述符的开销。

### 昇腾的 AI 子系统

![昇腾 950 的 AI die、I/O die、片上缓存与高速内存](./assets/ascend950-package.webp)

> 图 2　[《昇腾 950 NPU 架构白皮书》图 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=12)。中间两个 AI die 放计算和 L2，两侧 I/O die 引出灵衢端口。

950 把两个 AI die、两个 I/O die 和高速内存合封。满配有 36 个 AI 子系统，共用 128 MB L2。L2 的一条 cache line 为 512 B，可以按 128 B sector 访问。若一个 gather 只用到其中一段，按 sector 取数能减少无用流量。它解决的是离散访问的粒度问题，连续矩阵块仍要靠后面的片上缓冲提升复用。

![一个昇腾 950 AI 子系统中的 Cube、两个 Vector 和各级 SRAM](./assets/ascend950-aicore.webp)

> 图 3　[同一白皮书图 4-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=17)。中间是 Cube，两侧是 Vector，各自有 Scalar 控制单元。

图中每套子系统配一个 Cube Core 和两个 Vector Core。Scalar 负责地址、循环和指令调度。矩阵和向量两条路径有独立的指令流，算子可以让它们并行推进，也要显式安排交接。

- **矩阵路径**。MTE（Memory Transfer Engine）把矩阵块搬入 512 KB L1，再把左右操作数分别送入各 64 KB 的 L0A 和 L0B。Cube 计算得到的部分和留在 256 KB L0C。128 × 128 的 FP32 累加区占 64 KiB，约为 L0C 容量的四分之一。这里的 L1 是软件安排数据进出的片上缓冲，读图时应把它与 GPU 自动管理的 L1 cache 区分开。
- **向量路径**。两侧 Vector 各有 256 KB 的 Unified Buffer 和寄存器文件。950 开放了 [256 B 的向量寄存器](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/programming_model/ai_core_simd_programming/overview.md)。规则的归约和逐元素运算可以用 SIMD 组织，离散索引或复杂分支还可以使用 [SIMT](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/programming_model/programming_model_overview.md)。这里的 UB 指片上缓冲区，与[通信与互联](./02_interconnect.md)中的灵衢总线（UnifiedBus）含义不同。

### 真武的 CE 与 CU

![真武 M890 的计算引擎、三级缓存、片上互联和 ICN 端口](./assets/fig2-1-m890-chip-arch.png)

> 图 4　[平头哥《真武 M890 架构简介》图 2-1 与表 2-2](https://developer.t-head.cn/docs_center/doc_detail/index.html?projectId=48&chapterId=768)。上下各 5 个计算引擎，图中的格子表示物理布局。OAM 配置列出 39 个可用 CU。

命令处理器接收主机提交的工作，全局调度器 GD 把线程块分发给 CU。一个 CE 组织 4 个 CU 槽位，每个 CU 有自己的 L1，同一 CE 内的 CU 共享 L2。10 个 CE 通过片上 Fabric 访问末级缓存 LLC 和内存控制器。若相邻线程块反复读同一块权重，它们是否落到同一个 CE 会改变可复用的缓存层级。

CU 内的调度器把指令发往标量单元 SALU、向量单元 VALU、特殊函数单元 SFU、访存单元 LSU 和张量单元 TFU。地址或循环边界若对整个 warp 相同，就有机会使用标量路径。每个线程各自的索引和中间结果则会占用向量寄存器。按[编程指南](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1224&projectId=39)和 [TIX 规格表](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1042&projectId=39&versionId=98)，一个 warp 有 32 个线程，单 CU 最多驻留 2048 个线程，配有 128K 个向量寄存器和 256 KiB TSM。

M890 有两个容易混淆的缩写。**AIU 搬数据，TFU 做矩阵计算**。AIU 接收基址、形状、步长和坐标，计算二维块中元素的地址并异步写入线程块共享存储 TSM。典型的 `tc02.ldmatrix` 再把操作数分给 warp 各 lane 的寄存器，`tc02.mma` 完成乘加。这一步决定了 A、B 在 TSM 中怎么排、每个 lane 取哪几个元素、能复用多少次。

例如把 8 个小输出块排成 2 行 4 列。在同一个 K 步，若每条 MMA 都独立加载 A 和 B，就要读 16 个片段。让同一行复用 A、同一列复用 B，只需加载 2 + 4 个片段，代价是同时维护 8 组部分和。若进一步加深流水，寄存器不足可能降低驻留 warp 数，甚至产生额外的本地内存访问。

还有一层容易被忽略的带宽约束。TSM 有 32 个 bank，另按连续 1 KiB 在 4 个 group 之间轮转。两个 warp 的起始地址相差 4 KiB 时，即使各自没有 bank conflict，仍可能争用同一组。分析矩阵加载慢的问题时，应同时看跨 warp 的分组冲突、寄存器压力和矩阵指令等待。

### 从单个 block 到一组 block

把同一份 K、V 交给多个 query 头使用时，若每个 block 独立从 HBM 取数，计算块切得越细，对同一份输入的请求就越多。NVIDIA 的 [thread block cluster](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-block-clusters) 让多个 CTA 共同驻留、同步并访问彼此的共享存储。可复用的输入块还可以通过 TMA multicast 送到多个 CTA。

[云栖大会对 V900 的技术介绍](https://yunqi2026.aialways.net/#forum-203)中也有一组相关变化。按演讲整理第 7–8 页，TB-Set 把最多 16 个线程块组织在一起，支持广播、跨块同步和共享存储扩展。评估这种机制时，先计算同一块 K、V 可以少搬几次，再看多个 block 同时驻留会减少多少调度余地。不同架构的同步范围和指令约束仍要分别检查。

## Attention 中的矩阵与向量协作

分块 attention 先算 QKᵀ，再按行更新最大值、指数和归一化因子，最后把概率块与 V 相乘。若第一轮矩阵乘把所有分数写回 HBM，下一步再读回来，流量会随序列长度的平方增长。[FlashAttention](../attention/README.md) 的关键是让分数块在片上被消费，循环中只保留每行的统计量和输出部分和。

![昇腾 950 在 Cube 的 L1 和 L0C 与两侧 Unified Buffer 间传递数据](./assets/ascend950-cv.webp){ width="650" }

> 图 5　[昇腾 950 白皮书图 4-6](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=22)。下方通路把矩阵结果送给向量单元，上方通路可把向量处理后的块送回 Cube 的输入侧。

| 依赖 | Blackwell 的一种实现 | 昇腾 950 的一种实现 | M890 的一种实现 |
|---|---|---|---|
| QKᵀ 算完，softmax 开始 | 从 TMEM 分片读到寄存器 | L0C 通过片上通路送到 Vector 的 Unified Buffer，可随路转换格式 | 从 TFU 累加片段取得分数，按 lane 布局安排归约 |
| 固定 Q 行，遍历 K/V 块并更新该行统计量 | warp 内交换，必要时经 shared memory 协作 | 两侧 Vector 分担行块，保留各行统计量 | warp 内 shuffle，跨 warp 通过 TSM 交换 |
| 概率块进入下一次矩阵乘 | 按下一条 MMA 的操作数布局准备数据 | 从 Unified Buffer 到 Cube L1，继续加载左操作数 | 匹配下一次 MMA 的寄存器布局，必要时通过 TSM 重排 |

三列都可以重叠搬运和计算。设正在处理第 i 块，搬运单元可以预取第 i+1 块。当前缓冲区要等到最后一个读者结束才允许覆盖，下一次矩阵乘要等 softmax 结果可见才能开始。若时间线显示矩阵单元周期性空闲，先找出它等的是输入、向量计算还是缓冲区复用。增加流水深度只直接缓解第一类等待。

## 开发时从哪里查起

| 任务 | NVIDIA | 昇腾 | 真武 |
|---|---|---|---|
| 框架与算子 | CUDA、cuBLAS、cuDNN | [torch_npu](https://github.com/Ascend/pytorch)、CANN、aclnn | [PyTorch for SAIL](https://github.com/t-head/pytorch-for-sail)、acBLAS、acDNN |
| 写融合算子 | CUDA C++、CUTLASS、Triton | [Ascend C](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/advanced_programming/hardware_implementation/basic_architecture.md)、Triton-Ascend | HGGC、[Triton for SAIL](https://github.com/t-head/triton-for-sail) |
| 看时间线和硬件计数器 | [Nsight Systems / Compute](../profiling/README.md) | MindStudio、msProf | [Asight Systems](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1073&projectId=1)、[Asight Compute](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1084&projectId=1) |

真武适配版 PyTorch 沿用 `torch.cuda` 接口。移植时要结合实际构建确认设备，尤其要检查内联 PTX、架构宏和共享内存布局。
