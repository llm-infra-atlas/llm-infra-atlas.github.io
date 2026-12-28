# 通信与互联

跨主机通信也可以走 NVLink、灵衢或 ICN。在同一高速互联域内，进程可以通过映射访问其他主机上的设备显存。即使两张卡位于同一台服务器，数据也可能需要经过第三张卡转发。实际路径取决于互联拓扑。

## 域内拓扑

| 数据从一张卡到另一张卡 | 域内走法 | 扩展时新增的约束 |
|---|---|---|
| GB200 NVL72 | 每颗 GPU 分别连到 18 颗交换芯片，任一对 GPU 都有并行路径 | 离开机柜后受网卡、rail 与上层交换网络约束 |
| Atlas 950 | 芯片可直接互联、经 I/O die 转发或接 UB Switch | 同域可以跨柜，要看柜间光链路和交换级数 |
| M890 | OAM8 多环直连、ICN64 单级交换、ICN 1024 两级交换 | 同组与跨组的路径不同，离开 ICN 域后看 RDMA 出口 |

### 单级交换怎样连通所有卡

![GB200 的每颗 GPU 分别接入 18 个 NVLink Switch](./assets/nvlink5.png)

> 图 1　[NVIDIA DGX GB200 参考架构图 8](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html)。上排是 GPU，下排是交换芯片。省略号展开后，每个 GPU 与每颗交换芯片之间都有一条链路。

GB200 把 9 个交换托盘放在机柜中部，每个托盘有 2 颗交换芯片。看图中的 G1 和 G72，它们可以经 SW-1 通信，也可以经 SW-18 通信。18 条链路并联，每条每方向 50 GB/s，整颗 GPU 就有每方向 900 GB/s。交换芯片之间无需再串一级，源和目标之间只经过一颗交换芯片。

考虑同时发包的两种情况。若 72 颗 GPU 两两配对，所有源、目标都有自己的端口预算。若 71 颗 GPU 都把数据送给 G1，就算每个发送者都空闲，接收端仍然只有 900 GB/s 的单向入口。更多等价路径能分散链路上的拥塞，无法提高同一个目标的端口总量。

![平头哥 ICN64 中八台服务器的 PPU 接入同一交换层](./assets/fig7-2-icn64-topology.png)

> 图 2　[平头哥《真武 M890 架构简介》图 7-2](https://developer.t-head.cn/docs_center/doc_detail/index.html?projectId=48&chapterId=768)。底部的虚线框划出主机，顶部的 ICN Switch 同时服务所有主机。

ICN64 和 NVL72 的共同点是任意两个端点都能经单级交换连通。每颗 M890 有 8 条 ICN Link，每条双向 100 GB/s。假设八台主机各有 8 个连续编号的 rank，rank 0 向 rank 1 和 rank 63 发数据，前者在同一主机，后者跨主机，但两条路径都只经过一级 ICN Switch。只要映射和通信库支持，就可以在整个域内用同一套远端访问方式。

[DeepEP for SAIL 的 ICN64 说明](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1379&projectId=35)给出了软件侧的对应变化。自 2.2 起，ICN peer 数上限可设到 64，把 8 台服务器当作同一个 Intranode 通信域。此时若仍按主机边界把 token 分成机内和机间两条路径，就可能多做一次聚合与转发。

### 直连和多级交换的代价

![真武 OAM8 的四组环形连接](./assets/fig7-1-ring-network-oam8.png){ width="600" }

> 图 3　[真武 M890 架构简介图 7-1](https://developer.t-head.cn/docs_center/doc_detail/index.html?projectId=48&chapterId=768)。沿同色边追踪可以看到四个环。这里画的是物理连线，和 collective 选择的 ring 算法是两个层次。

OAM8 省去了外置交换层。图中左上角 PPU 和右侧相邻 PPU 有直连，去往另一些位置就需要一颗中间 PPU 转发。四个环叠在一起，使任意对最多经过一次中转。长消息可以拆开走不同环，短消息则更容易暴露跳数差异。比较这类拓扑时，最好保留完整的两两时延矩阵，取全卡平均值会掩盖相邻与非相邻的差别。

![真武 ICN 1024 的两级交换网络与分组上联](./assets/fig7-3-icn1024-topology.png)

> 图 4　[真武 M890 架构简介图 7-3](https://developer.t-head.cn/docs_center/doc_detail/index.html?projectId=48&chapterId=768)。每个底部分组至多 32 卡，第一级交换机经不同通道上联到第二级。该图描述架构支持的组网方案。

扩展到 1024 卡时，可以先把至多 32 张卡接成一组。同组流量经过本组的一级交换机，跨组流量依次经过源组一级、二级和目标组一级交换机。**两级交换指设备分成两层，跨组路径实际经过三颗交换芯片。** 一级到二级可用自适应路由选择上联。若两个 rank 频繁交换数据，把它们放在同一组可以减少上联流量。

### 灵衢把直连与交换组合起来

![昇腾 950 芯片直连、组内交换和跨组交换的混合拓扑](./assets/ascend950-superpod.webp)

> 图 5　[《昇腾 950 NPU 架构白皮书》图 4-17](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=36)。底部弧线表示芯片间的直接连接，组间由上层交换机连接。这是一种可选拓扑，产品布线随配置变化。

950 芯片的 I/O die 本身也能转发流量。每个 I/O die 接 9 个 ×4 端口。包到达入口后，路由表决定它应在本卡终止还是从另一个端口发出。对同一 I/O die 内的转发，[图 4-15](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=34)给出的路径经片上网络 NoC 直接到出口，数据不必进 AI die 或落到本卡 HBM。因而中转卡增加的是端口和片上转发压力，不能把所有过境字节都计入它的 HBM 读写量。

把视角放到机柜，[950 液冷系统](https://www.hiascend.com/activities/dynamic-news/783)的 NPU 刀片每片装 8 颗芯片，CPU 刀片每片装 2 颗鲲鹏，计算刀片与灵衢互联刀片正交连接。跨柜走光链路，16 个计算柜通过 4 个互联柜组成 1024 卡域。这里存在两条不同的边界。跨计算柜增加了光链路和交换路径，离开这个超节点才进入集群网络。

950 的跨柜链路采用线性可插拔光模块 LPO，省去模块内的数字信号处理环节。到 [960 的发布设计](https://www.huawei.com/cn/news/2026/9/hc-ascend960-supernode)，光引擎进一步靠近芯片封装，称为 NPO。缩短高速电通道可以降低信号损耗，也改变了散热和维护方式。华为按 4096 卡方案估算，约 5500 个 Hi-ONE 引擎可替代约 4.8 万个 800G 光模块，光互联部分节省超过 550 kW。这里比较的是光电实现，不能从中推导一条消息少了几跳。

## 数据由谁搬运

连接关系只回答了能否到达。以 rank 0 向 rank 1 送一块激活为例，发送方可以直接写对端，接收方也可以在数据准备好后主动读。还可以先提交一个描述符，让搬运引擎执行整块复制。三种走法的有效带宽和计算占用往往不同。

### 映射、发起与完成

远端内存首先要有可访问的地址。拥有缓冲区的进程导出可共享的内存句柄，通信对端导入它，在自己的虚拟地址空间建立映射并取得访问权限。接收者能访问同一块物理内存，并不要求两个进程里的数值地址相等。NVIDIA 的 [IMEX](https://docs.nvidia.com/multi-node-nvlink-systems/imex-guide/overview.html) 和真武的 [PTG-IMEX](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1363&projectId=35) 都涉及跨主机共享设备内存。句柄交换属于准备阶段，后续每个 token 的数据走硬件通路。

![昇腾 UB Memory 由核心发出读写请求，远端进行地址转换和权限校验](./assets/ascend950-load-store.webp)

> 图 6　[昇腾 950 白皮书图 4-13](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=32)。橙色路径从发起端 Core 经地址解码到对端 UMMU。

看图 6，计算核心发出 load、store 或原子操作，UB Memory Decoder 根据地址找到目标，远端内存管理单元 UMMU 做地址转换和权限检查。若计算单元只需读一小段远端元数据，直接访问可以少一次显式拷贝。若下一条指令依赖这次远端读取，往返延迟就会直接落在计算路径上。

![昇腾 URMA 的队列、Doorbell 与远端内存搬运](./assets/ascend950-urma.webp)

> 图 7　[昇腾 950 白皮书图 4-12](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=31)。核心通过 Doorbell 通知搬运单元，橙线表示数据路径。

再看图 7。URMA 把读、写等请求放进 Jetty 队列，发起端写 Doorbell 通知硬件取任务，随后可以继续计算。在真正使用数据之前，软件再检查完成状态。这个模型和 [RDMA 的工作队列与完成队列](../hpc/03_rdma_ib_verbs.md) 相近。长消息可以分块流水，让第 i 块在传输时，接收端已经可以处理第 i−1 块。

无论走哪条路径，都要区分**请求已提交、对端可见、接收方已消费**。例如源端写完 payload 后要按通信库规定的顺序发布 ready 信号，接收端确认后才能读。下一轮复用同一缓冲区前还要等上一轮读者退出。若只等异步提交函数返回就覆盖源缓冲区，接收方可能读到下一轮的数据。

### 同一张 M890 的读写差距

[平头哥 sailbandwidth 指南第 5 节](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1363&projectId=35)的示例适合检查带宽口径。测试里的 CE 是 Copy Engine，负责 DMA 拷贝。它与[计算微架构](./01_microarchitecture.md)中管理 CU 的 Compute Engine 使用了相同的缩写。

M890 的两个 die 各接 4 条 ICN Link，每条单向 50 GB/s。默认测试把数据均分给两个 die，每侧开一条 stream。此时决定上限的是这条 stream 实际能驱动多少链路。

| 拷贝方式 | 发起端 | 默认配置使用的链路 | 单向上限 | 官方示例中的一个观测值 |
|---|---|---|---:|---:|
| CE Read | 目的卡从源卡拉取 | 每 die 一条 | 2 × 50 = 100 GB/s | 单机 0、1 卡 93.16 GB/s |
| CE Write | 源卡向目的卡推送 | 每 die 四条 | 8 × 50 = 400 GB/s | 单机 0、1 卡 384.36 GB/s |

两项都取官方矩阵的第 0 行、第 1 列。若把读速率除以整卡的 400 GB/s，会得到约 23%。按实际启用的两条链路计算，利用率已到 93%。要检验读带宽能否继续提高，应固定卡对和消息大小，增加独立 stream，观察各链路流量是否随之增加。

这个 100 GB/s 上限只适用于上述单对单读配置。从 sailbandwidth v2.3.0 起，M890 超节点的多对一和一对多 CE 读测试默认启用 Split Size 优化。指南第 5.3 节的多对一示例达到约 385 GB/s。比较两个带宽数字前，先对齐端点数量、读写方向和工具版本。

换成算子主动搬运，指南第 5.2 节同一位置的读、写分别为 352.55 和 346.66 GB/s。这条路径可以一边搬一边做重排或归约，代价是占用 CU。选方案时要把同时运行的 GEMM 也计入，不能仅凭拷贝带宽决定。

可以用带宽时延积估算需要保留多少在途请求。假设希望单向读到 400 GB/s，实测往返为 2 μs，则需要约 800 KB 数据同时在途。若每个独立请求携带 512 B，大约要 1563 个请求。这里的时延和请求大小是算例输入。实际诊断要用本机测量值，并检查寄存器压力是否降低了可并发的 warp 数。

[Rubin 的 counted writes](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/) 针对的正是完成通知。接收端可以跟踪一批设备发起的 NVLink 写入何时完成，减少为通知数据到齐而进行的额外同步。在分布式推理中，即使消息很小，每层都要等一次通知，等待也会累积在 decode 的关键路径上。

## 从点对点到 collective

TP 中的 all-reduce 要把多个 rank 的值相加，并让每个 rank 拿到结果。EP 的 all-to-all 则要把不同内容送往不同目标。把加法放到通信硬件上能减轻前者的计算负担，后者往往更依赖接收负载、路由与数据布局。

![昇腾 CCU 的任务管理、数据暂存、归约单元与 URMA](./assets/ascend950-ccu.webp){ width="570" }

> 图 8　[昇腾 950 白皮书图 4-14](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=33)。任务管理部分派发指令，执行部分可以调用搬运或归约单元。

- **NVIDIA**。以 [TensorRT-LLM MultiShot](https://developer.nvidia.com/blog/3x-faster-allreduce-with-nvswitch-and-tensorrt-llm-multishot/) 为例，各 GPU 先分别负责一段输出，收齐这一段的输入并求和。随后 GPU 只发一次结果，由 NVSwitch multicast 在网络里复制给各接收者。这减少了源端重复发送的流量。这个例子中的求和发生在 GPU，复制发生在交换侧。
- **昇腾**。HCCL 可以利用芯片上的 CCU 执行适用的通信任务。软件预先组织算法，硬件把任务分成小块，按依赖调用 URMA 搬运或 Reduce Unit 计算，Memory Slice 暂存中间数据。交给 CCU 的部分可以和 AI Core 上的矩阵乘并行，端口和内存带宽仍需共享。
- **真武**。[PCCL](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1349&projectId=35)覆盖 ICN、RoCE 等传输方式。[MoonEP for SAIL](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1401&projectId=35) 利用 ICN Fabric 映射实现远端读写，能把 token 的目标位置与专家布局一起规划。连续权重预取适合批量 DMA，按目标专家散写的激活则可以交给算子计算偏移后直接写入目标缓冲区。

## 离开高速域之后

![八个 GB200 机柜组成的计算网络，展示四条 rail 和 spine](./assets/gb-net.png)

> 图 9　[NVIDIA DGX GB200 参考架构图 9](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/network-fabrics.html)。底部八个机柜合计 576 GPU，上方是 InfiniBand 计算网络。它与图 1 的机柜内 NVLink 网络承担不同范围的通信。

图 9 中每个托盘有 4 颗 GPU，配 4 张计算网卡。同一位置的网卡归到一条 rail，18 个托盘就给每条 rail 提供 18 个 400 Gb/s 接入端口。通信库可以先在域内聚合，再把不同分片交给不同网卡并行发送。若所有分片都挤在同一张网卡上，增加的其余三条 rail 不会自动分担流量。

昇腾可以通过 UBoE 在以太网上承载灵衢，也有 RoCE 组网方案。950 的两路 400G 以太网端口和灵衢端口复用物理通道。真武的 OAM8 则可经 PCIe Switch 让 RDMA 网卡访问设备显存。即使避免了主机内存中转，这条路径仍受 PCIe 和网卡约束。对 GP9A 这类实例，还要核对[实例出口规格](./README.md)和[调度给任务的实际节点位置](https://help.aliyun.com/zh/ack/ack-managed-and-ack-dedicated/user-guide/using-super-node-zhenwu-ppu-m890-through-network-topology-aware-scheduling)。

### 跨域流量估算

以 128 个 rank 的 all-to-all 为例，每卡一个 rank，每个 rank 向所有目标分配等量数据，包含留在本地的那一份。若源端所在域有 m 个 rank，则跨域数据占比为 (128 − m) / 128。

| 放置方式 | 跨域数据占比 | 最先检查的资源 |
|---|---|---|
| 两个 GP9A，各放 64 个 rank | 两侧均为 50% | 每台主机的 1.6 Tb/s 出口，是否分摊均匀 |
| 两个 NVL72，分放 72 和 56 个 rank | 两侧分别为 43.75% 和 56.25% | 较小一侧每卡的跨域负担，rail 是否均衡 |
| 同一套 Atlas 950 中两个计算柜，各放 64 个 rank | 0%，仍有约一半跨柜 | 柜间灵衢链路、交换路径和接收端热点 |

以两个 GP9A 实例为例，若一个实例待分发的数据共 64 GB，其中 32 GB 需要跨域。按实例出口 12.8 Tb/s 计算，理想发送时间下界为 32 GB ÷ 1.6 TB/s = 20 ms。

实际流量不均匀时，按源和目标所属的域汇总跨域字节数，分别计算各域发送和接收所需的最短时间。其中最大的值就是整个 all-to-all 的一个耗时下界。
