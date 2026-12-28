# 国产卡

本章以 NVIDIA 的 GB200、GB300 和 Vera Rubin NVL72 为参照，比较华为昇腾 950 / 960 与平头哥真武 M890 / V900。单卡部分关注数据在计算单元之间如何流动，多卡部分关注高速互联能覆盖哪些设备，以及跨出这个范围后带宽如何变化。

- **产品规格（本页）**　查[单卡算力和显存](#accelerators)、[超节点配置](#supernodes)与[集群出口带宽](#scale-out)，区分芯片峰值、整机配置和实测结果。
- **[微架构](./01_microarchitecture.md)**　对照 Blackwell 的 SM、昇腾的 AI Core 和真武的 CU，了解矩阵乘的输入和累加结果存在哪里，以及矩阵与向量单元怎样协作完成 attention。
- **[通信与互联](./02_interconnect.md)**　结合 NVLink、灵衢和 ICN 的拓扑图，追踪跨卡读写的路径，比较集合通信的硬件加速方式，估算跨域传输耗时。

## 单卡算力、显存与互联 { #accelerators }

以下规格截至 2026 年 12 月。每行按一颗加速器统计。即使 CPU 和两颗 GPU 组成一个 Superchip，下表也只计其中一颗 GPU。三列算力统一用 PFLOPS，带宽统一用十进制 TB/s，显存容量沿用厂商的 GB 标注。横线表示引用资料里缺少可核对的同口径数字。

| 加速器及配置 | BF16 | FP8 | FP4 | 本地显存 GB | HBM TB/s | 卡间双向 TB/s |
|---|---:|---:|---:|---:|---:|---:|
| [Blackwell · GB200](#nvidia) | 2.5 | 5 | 10 | 186 | 8 | 1.8 |
| [Blackwell Ultra · GB300](#nvidia) | 2.5 | 5 | 15 | 279 | 8 | 1.8 |
| [Rubin · Vera Rubin NVL72](#nvidia) | 4 | 17.5 | 35 | 288 | 19.2 | 3.0 |
| [昇腾 950PR](#ascend)，最高档 | 0.432 | 0.865 | 1.730 | 128 | 1.6 | 2.016 |
| [昇腾 950DT](#ascend)，最高档 | 0.486 | 0.973 | 1.946 | 144 / 96 | 4 | 2.016 |
| [昇腾 960DT](#ascend)，发布值 | — | 2 | 4 | 288 | 9.6 | — |
| [昇腾 960PR](#ascend)，发布值 | — | 2 | 8 | — | — | — |
| [真武 M890P](#ppu) | ≈0.415¹ | 0.83¹ | 1.6¹ | 144 | —² | 0.8 |
| [真武 M890L](#ppu) | — | — | — | 96 | — | 0.8 |
| [真武 V900](#ppu)，发布值 | — | 2.6¹ | 5.2¹ | 216 | — | 1.2¹ |

¹ 真武的低精度算力与 V900 的双向标注取自[云栖大会演讲整理](https://yunqi2026.aialways.net/#forum-203)第 9–10、16 页，M890 的 BF16 由 FP8 吞吐比例推算。NVIDIA 采用 dense Tensor Core，950 采用 Cube 单独计数。960 和 V900 沿用各自发布口径。这几列适合估算数量级，比较模型吞吐仍需固定数据格式、累加精度和稀疏性。

² [M890 系列的官方样例](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1363&projectId=35)单卡本地读约 2.22 TB/s、写约 2.19 TB/s，测试没有区分 P 和 L。这里保留实测参考，避免把读写相加后当成 HBM 峰值。

GB200 和 GB300 使用 HBM3e，Rubin 使用 HBM4。昇腾 950PR 和 950DT 分别搭配 [HiBL 1.0 与 HiZQ 2.0](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)。FP4 一列也有格式差异，例如 NVFP4 和 MXFP4 的缩放粒度不同，权重占用还需计入 scale，见[低精度格式对照](../low_precision/02_blackwell_mxfp_nvfp4.md)。

### 峰值算力与带宽

按 [Roofline 模型](../hpc/00_roofline_model.md)，峰值算力除以 HBM 带宽，得到计算和访存耗时相等时的算术强度。以 FP8 矩阵乘为例，950DT 的分界点约为 243 FLOP/B，950PR 约为 541 FLOP/B，GB200 约为 625 FLOP/B。若算子每读写 1 B 数据完成 300 次浮点运算，按这个模型估算，950DT 受算力限制，另外两者受 HBM 带宽限制。

卡间双向带宽是发送和接收速率之和。以 GB200 为例，双向 1.8 TB/s 对应每方向 900 GB/s。即使同时向多张卡发数据，发送端也要共享这 900 GB/s。

## 从服务器到超节点 { #supernodes }

下表按单个 scale-up 域列出卡数、显存总量和互联带宽。**端口合计**把所有卡的双向速率相加，一次传输会同时出现在源卡和目标卡的统计中。网络的对分带宽还取决于交换设备和连线。

| 系统 | 单个域的组成 | 加速器本地内存合计 | 域内互联 | 双向端口合计 |
|---|---|---:|---|---:|
| GB200 NVL72 | 18 托盘 × 4 GPU，36 Grace CPU | 13.4 TB | NVLink 5 | ≈130 TB/s |
| GB300 NVL72 | 18 托盘 × 4 GPU，36 Grace CPU | 约 20 TB | NVLink 5 | ≈130 TB/s |
| Vera Rubin NVL72 | 72 GPU，36 Vera CPU | 20.7 TB | NVLink 6 | 216 TB/s |
| Atlas 950 SuperPoD 液冷版 | 16 计算柜 × 64 NPU，另有 4 互联柜 | 98,304 GB | 灵衢 2.0 | ≈1.72 PB/s |
| Atlas 950 SuperPoD Flex | 每柜 2 或 4 台计算节点，最多 128 NPU | — | UBL128 单层 Clos | — |
| 昇腾 960 发布配置 | 4096 NPU | 约 1 PB | 灵衢、Hi-ONE 光互联 | — |
| 灵骏 GP9A / GP9AS 裸金属 | 1 台 × 8 PPU | 1152 / 768 GB | ICN | 6.4 TB/s |
| 灵骏 GP9A / GP9AS 超节点 | 8 台 × 8 PPU | 9216 / 6144 GB | ICN64 | 51.2 TB/s |
| 真武 V900 磐久发布方案 | 千卡级互联 | — | ICN Switch | — |

表中口径见 [NVIDIA 机柜硬件](https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html)、[Atlas 950 液冷版](https://www.hiascend.com/zh/hardware/cluster)、[950 Flex](https://www.hiascend.com/cn/hardware/cluster/950flex)、[昇腾 960 发布稿](https://www.huawei.com/cn/news/2026/9/hc-ascend960-supernode)、[阿里云实例规格](https://help.aliyun.com/zh/document_detail/3175802.html)和 [V900 系统介绍](https://developer.aliyun.com/article/1765525)。同一家厂商也会同时提供多种节点形态。例如 M890 的架构支持两级交换扩到 1024 卡，云上一个 GP9A 64 卡实例的高速域仍按 64 卡算。

### 超节点之外的带宽 { #scale-out }

后端网络通常以 Gb/s 或 Tb/s 标网口速率。先除以 8 换成 GB/s 或 TB/s，再看每个网口由几颗卡共享。下面只列计算网络，管理、存储和前端网络另算。

| 参考配置 | 对外接口或网络 | 换算后的预算 |
|---|---|---|
| [DGX GB200](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html) | 每托盘 4 张 400 Gb/s ConnectX-7 | 4 GPU 均摊，每 GPU 50 GB/s |
| [GB300 双平面设计](https://docs.nvidia.com/enterprise-reference-architectures/nvl72-ai-factory-with-gb300-nvl72-dual-plane-networking-architecture.pdf#page=12) | 每托盘 4 张 800 Gb/s ConnectX-8 | 每 GPU 100 GB/s，双端口合计 |
| [Vera Rubin NVL72](https://www.nvidia.com/en-eu/data-center/vera-rubin-nvl72/) | 产品表按双向给出 32.4 TB/s | 每 GPU 双向 450 GB/s，按对称拆分每方向 225 GB/s |
| [昇腾 950 芯片](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13) | 可提供 2 × 400 Gb/s UBoE | 每芯片合计 100 GB/s，与灵衢复用端口，整机按实际配置 |
| [GP9A / GP9AS](https://www.aliyun.com/product/lingjun-hypernode) | 每台 1.6 Tb/s，八台共 12.8 Tb/s | 每台 200 GB/s，8 卡均摊每卡 25 GB/s |

集群规模还要看有多少组这样的出口以及上层交换网络能接多少节点。[华为公开的部署进展](https://www.huawei.com/cn/news/2026/9/new-computing-architecture-peerium)中，2026 年 9 月有 25.6 万卡 Atlas 950 集群在部署。[新一代灵衢组网设计](https://www.huawei.com/cn/news/2026/9/hc-wang-keynote)给出的两层 Clos 四平面上限是 51.2 万卡，结合多轨道可扩至 100 万卡。[阿里云 HPN 8.0](https://help.aliyun.com/zh/document_detail/3175802.html) 列出 12.2 万卡单集群，[V900 系统](https://www.alibabagroup.com/zh-CN/document-2041268239081668608)则提出 50 万卡集群目标。这些规模都包含多个高速域。

## 型号和统计口径

### NVIDIA { #nvidia }

[GB200 产品表](https://www.nvidia.com/en-eu/data-center/gb200-nvl72/)的一颗 Superchip 包含两颗 GPU。把 372 GB 和 16 TB/s 各分一半，得到表中的 186 GB 和 8 TB/s。FP8 一栏给的是稀疏算力，整柜 720 PFLOPS 按脚注折半，再除以 72，得到单 GPU dense 5 PFLOPS。FP4 已给出两档，直接取 dense 一列。

[Blackwell Ultra 数据表第 5 页](https://resources.nvidia.com/en-us-gpu-resources/blackwell-ultra-datasheet)把 GB300 NVL72 和 HGX B300 分列。前者单 GPU 为 279 GB、8 TB/s、最高 1400 W，后者为 270 GB、7.7 TB/s、最高 1100 W。买到不同服务器后不能直接套用同一行参数。

[Rubin 芯片介绍](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)给出 HBM4 最高 22 TB/s、NVLink 6 最高 3.6 TB/s。本篇统一取 [Vera Rubin NVL72 规格表](https://www.nvidia.com/en-eu/data-center/vera-rubin-nvl72/)的 19.2 和 3.0 TB/s。FP4 取 dense 训练档，和推理档带稀疏性的 50 PFLOPS 分开。

### 昇腾 { #ascend }

[950 白皮书表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13)把矩阵计算的 Cube 和向量计算的 Vector 分开统计。PR 高配有 32 个 Cube 和 64 个 Vector，DT 高配有 36 个 Cube 和 72 个 Vector。把两者相加，FP8 分别为 919、1034 TFLOPS。纯 GEMM 应看前面表中的 865、973 TFLOPS。[950PR](https://www.hiascend.com/zh/hardware/processor) 侧重 prefill 与推荐，DT 侧重 decode 和训练。

[Atlas 950 液冷版](https://www.hiascend.com/zh/hardware/cluster)使用 96 GB 的 950DT，实际互联按每卡双向 1.68 TB/s 计算，整套 1024 张卡约 1.72 PB/s。256 TB 是全局统一编址空间。估算能常驻在 NPU 上的权重时用 1024 × 96 GB。整套标称最高 1 EFLOPS FP8、2 EFLOPS MXFP4。[单个 950 NPU 模组的 950 W](https://www.hiascend.com/activities/dynamic-news/783)也只覆盖模组，机柜还要给 CPU、交换和散热等部件供电。

[2026 年 9 月的 960 发布配置](https://www.huawei.com/cn/news/2026/9/hc-ascend960-supernode)为 4096 卡、8 EFLOPS FP8、16 EFLOPS FP4。[960DT 与 960PR](https://jdc.huawei.com/jdc/refactor/viewthread?tid=1186682)分别计划在 2027 年一季度和三季度就绪。对照早期路线图时留意日期，[950 的 8192 卡架构上限](https://www.huawei.com/cn/news/2026/3/mwc-superpod-ai)和[早期 960 的 15,488 卡设计](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)均不同于上表的具体系统。

### 真武 { #ppu }

[真武 M890 架构简介](https://developer.t-head.cn/docs_center/doc_detail/index.html?projectId=48&chapterId=768)列出 39 个可用 CU 和 8 个双向 100 GB/s 的 ICN 端口。[云栖大会平头哥算力峰会资料整理](https://yunqi2026.aialways.net/#forum-203)转述了 144 GB 版 M890 与 V900 的 FP8、FP4 峰值。按 [TIX 手册](https://developer.t-head.cn/docs_center/doc_detail/index.html?chapterId=1042&projectId=39&versionId=98)中 FP8 相对 16 位矩阵运算的峰值比例，M890 同频下的 16 位量级约为 830 ÷ 2 = 415 TFLOPS。未把这组数字套给 96 GB 的 M890L。

[M890 产品单页](https://thead-marketing-public.oss-cn-hangzhou.aliyuncs.com/1784383481261/be3e07e25506b4eeec10d0d865275ad1.pdf)同时列出了面向主机的 PCIe 5.0 ×16 和面向其他 PPU 的 ICN Link。前者双向 128 GB/s，后者双向 800 GB/s，二者不能相加当作卡间带宽。[128 卡服务器发布稿](https://www.t-head.cn/news/newsDetail?id=188)也单独列出了 64 卡全带宽互联的范围。

[阿里巴巴发布稿](https://www.alibabagroup.com/zh-CN/document-2041268239081668608)确认 V900 的 216 GB 显存、1200 GB/s 片间互联和 FP8、FP4 支持。芯片计划于 2027 年一季度量产，[11 月业绩会](https://data.alibabagroup.com/ecms-files/1508695866/b6fa77d7-6eea-435a-845b-11555a75f10f/CN%20Sep%202026%20Q%20-%20Alibaba%20Earnings%20Call.pdf#page=4)给出的超节点集群规模上市时间是二季度。
