# CUDA 底层技术学习路线

用 30 天、每天两篇文章走完 CUDA 的执行模型、内存系统、并行原语、编译器、运行时和多 GPU。每篇从公开源码的文件和函数入手，先写出正确性条件，再用实验改变一个变量，观察模型能否解释结果。最终目标是独立读懂一个 GPU 算子，写出基线、定位瓶颈，并用数据解释优化收益。

第 1–6 天已发布，提供纯 Python 模拟和对应的 CUDA 实验。下表中的后续主题和实验是课程计划。

## 开始之前

- 建议使用带 NVIDIA GPU 的 Linux 环境，安装兼容的 NVIDIA 驱动、CUDA Toolkit 和宿主 C++ 编译器。Windows 可使用已配置 GPU 支持的 WSL2。Apple Silicon 可阅读源码，在远程 NVIDIA GPU 环境运行实验。
- 在实验机检查 `nvidia-smi` 和 `nvcc --version`。前者检查设备和驱动，后者查看已安装的编译工具链。第 1 天实验只依赖 CUDA Runtime、C++ 标准库和 `nvcc`。
- 有 C++ 数组、指针和函数基础即可开始。先检查结果，再测性能。记录 GPU 型号、计算能力、Toolkit 版本、输入形状、编译参数、计时口径和重复次数。
- 第 1 天固定使用 [NVIDIA CUDA Samples v12.8 源码快照](https://github.com/NVIDIA/cuda-samples/tree/db3eea23946bca2e90a75eca2b5b3e07158a9e11)。后续结合 CUDA Samples、CCCL、CUTLASS、NCCL 的公开实现和 NVIDIA 文档。硬件调度与闭源组件的行为通过规范、反汇编和可测现象来解释。

## 完整目录

| 天 | 第一篇 | 第二篇 | 当日实验与验收 |
| --- | --- | --- | --- |
| 01 | [向量加法与线程索引](docs/day01/01-thread-indexing.md) | [矩阵转置与内存合并访问](docs/day01/02-memory-coalescing.md) | 用小网格覆盖非整除输入；比较三种转置并校验矩形输出 |
| 02 | [SIMT 与 warp 活跃掩码](docs/day02/01-simt-and-warp-masks.md) | [分支发散、谓词化与独立线程调度](docs/day02/02-branch-divergence.md) | 比较 warp 内部分支与 warp 间分支，检查反汇编 |
| 03 | [SM 资源、寄存器与 occupancy](docs/day03/01-sm-resources-and-occupancy.md) | [延迟隐藏、指令级并行和吞吐](docs/day03/02-latency-hiding-and-ilp.md) | 扫描 block 尺寸和累加器数量，关联资源占用与耗时 |
| 04 | [Global memory 对齐、步长与 sector](docs/day04/01-global-memory-sectors.md) | [L1、L2 和工作集大小](docs/day04/02-caches-and-working-set.md) | 扫描偏移、步长和工作集，比较有效带宽和计数器 |
| 05 | [Shared memory 的 bank 映射与广播](docs/day05/01-shared-memory-banks.md) | [寄存器溢出与 local memory](docs/day05/02-register-spilling-and-local-memory.md) | 构造不同 bank 冲突和寄存器压力，查找访存指令 |
| 06 | [Host/device 拷贝与页锁定内存](docs/day06/01-host-device-copy-and-pinned-memory.md) | [流、事件与拷贝计算重叠](docs/day06/02-streams-events-and-overlap.md) | 比较 pageable 与 pinned buffer，用时间线检查重叠 |
| 07 | 统一虚拟寻址与指针属性 | Unified Memory 迁移、预取与建议 | 对比首次访问、重复访问和预取后的耗时 |
| 08 | Block barrier 与共享数据的可见性 | Warp barrier、shuffle 与参与掩码 | 对边界 tile 做同步检查，用部分 warp 验证交换 |
| 09 | 原子读改写与竞争 | 内存顺序、作用域和 release/acquire | 对比不同竞争程度，用有界生产者/消费者验证发布 |
| 10 | Cooperative Groups、分组与协作启动 | 异步拷贝、barrier 和流水线 | 查看协作启动资源约束，比较单缓冲与双缓冲 |
| 11 | 树形归约和两阶段归约 | Warp shuffle 与 CUB 归约 | 对照 CPU、分层归约和 CUB，比较误差及吞吐 |
| 12 | Blelloch scan 与块内 prefix sum | CUB DeviceScan 的跨块协调 | 验证非整除输入、inclusive/exclusive 结果 |
| 13 | 直方图、共享原子与分布偏斜 | Stream compaction 与 warp 聚合原子 | 改变热点和保留率，比较原子次数并校验输出 |
| 14 | 归并、分区和并行查找 | Radix sort 与 CUB 的多轮分桶 | 用重复键验证稳定性，测量键宽和分布的影响 |
| 15 | Stencil 的 halo 与块级复用 | Tiled GEMM 的数据重用和边界 | 验证边界处理，计算每个 tile 的数据复用量 |
| 16 | GEMM 的 register tiling | GEMM 的访存和计算流水线 | 比较 tile 形状、寄存器占用和累加吞吐 |
| 17 | Tensor Core 数据类型与 WMMA | CUTLASS/CuTe 的 layout 与 GEMM 分层 | 对照 FP32 参考，记录 Tensor Core 路径的误差和吞吐 |
| 18 | Hopper 的 TMA 与异步数据搬运 | Thread block cluster 与跨块共享内存 | 查验架构能力，在受支持设备上复现实验 |
| 19 | NVCC 的宿主/设备编译流程 | PTX、SASS、fatbin 和 JIT | 导出 PTX 和 SASS，标注访存、谓词及目标架构 |
| 20 | 设备链接与跨编译单元调用 | Driver API 的 context、module 与 launch | 用 Driver API 加载自己编译的模块，校验参数和结果 |
| 21 | Stream-ordered allocator 与内存池 | CUDA Graph 捕获、实例化与更新 | 比较小算子启动开销，验证流间的内存生命周期 |
| 22 | Nsight Systems 时间线与 NVTX | Nsight Compute 指标和 Roofline | 区分 CPU 发射、传输、带宽和计算瓶颈 |
| 23 | Compute Sanitizer 的内存与同步检查 | 浮点误差、归约顺序与可重复性 | 构造最小错误例，比较不同精度和输入分布 |
| 24 | 多 GPU 设备管理与 P2P | NCCL collective 与 ring all-reduce | 探测拓扑与 peer access，对照单机双卡输出及带宽 |
| 25 | 稀疏矩阵 CSR SpMV 与负载不均 | Persistent kernel 与工作队列 | 比较长尾行分布下的负载和吞吐 |
| 26 | 算子融合、访存流量与中间张量 | 稳定 Softmax 与在线归约 | 校验极端输入，比较融合前后的流量与耗时 |
| 27 | Attention 分块与在线 Softmax | Attention 的长序列和非整除尾块 | 实现小型分块前向，与高精度参考对照 |
| 28 | 毕业项目一：矩形 GEMM 正确性基线 | 毕业项目二：Tiling 和第一轮剖析 | 提交 CPU 参考、基础 CUDA 版和 GPU profiling 数据 |
| 29 | 毕业项目三：量化复用和流水线收益 | 毕业项目四：接入 cuBLAS 做基准 | 固定布局、精度和计时口径，比较多个矩阵形状 |
| 30 | 毕业项目五：性能回归与边界覆盖 | 毕业项目六：源码导读和复现实验报告 | 产出可运行实验、profile 记录、优化结论和适用条件 |

[NVIDIA CUDA C++ Programming Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html) · [NVIDIA CUDA C++ Best Practices Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html)
