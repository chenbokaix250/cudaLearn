# 第 4 天 · 第 2 篇｜L1、L2 和工作集大小

前一篇数出了 warp 触及的 sector。这一篇接着问：同一地址被再次读取时，数据还留在哪一级缓存？通过改变两次访问之间经过的数据量，可以观察工作集和复用距离的影响。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/0_Introduction/simpleAttributes/simpleAttributes.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/simpleAttributes/simpleAttributes.cu#L45-L92) | `initAccessPolicyWindow`、`kernCacheSegmentTest` | 两组索引分别回绕小数组和大数组，形成竞争工作集 |
| [同一文件中的工作集分配和 policy window](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/simpleAttributes/simpleAttributes.cu#L138-L199) | `runTest` | 根据标称 L2 容量选缓冲区大小，为小数组设访问策略 |
| [labs/day04/cache_scan.cu](../../labs/day04/cache_scan.cu) | `readWord`、`scan`、`measure` | 比较两种加载缓存提示和多轮顺序扫描的吞吐 |
| [labs/day04/cache_model.py](../../labs/day04/cache_model.py) | `LruCache.touch`、`simulate` | 用小容量的模型逐轮数命中和未命中 |

## 源码里的两个工作集

`runTest` 以设备的 `l2CacheSize` 为基准，把目标缓冲设为约四分之一 L2，把竞争缓冲设为约四倍 L2。`kernCacheSegmentTest` 对伪随机索引按各自容量取模，偶数线程访问小缓冲，奇数线程访问大缓冲。小缓冲比大缓冲有更多机会在短时间内复用同一批地址。这里阅读缓冲区和策略的设置，实验另用只读扫描，以便逐项校验并减少额外的数据竞争。

`runTest` 调用 `cudaStreamSetAttribute` 给小缓冲设置 L2 persisting access policy window。该策略在支持的设备上影响保留优先级，`hitRatio` 指给窗口内访问分配 `hitProp` 的比例提示，实际命中率仍取决于容量与竞争。若配置 L2 保留区，还需检查 GPU 和运行模式的支持。今天的 CUDA 实验用常规缓存策略直接观察容量效应。[CUDA C++ Programming Guide · Device Memory L2 Access Management](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#device-memory-l2-access-management)

## 工作集和复用距离

工作集是某段时间内被访问的不同数据。两次读同一行之间访问越多其他行，复用距离越大；缓存能保留多少行、这些地址映射到哪些位置，决定了第二次读能否命中。L1 位于各 SM，L2 由 SM 共享。同一份总工作集分散到哪些 SM、读多少次、多久重读，会改变观察结果。

本实验的两个模板都按相同方式以 grid-stride 扫描输入，使用无符号部分和保留结果。每次 launch 在 kernel 内重复多轮，`readWord` 用内联 PTX 的 `ld.global.ca` 或 `ld.global.cg`。前者允许 L1/L2 缓存，后者绕过 L1 并使用 L2。缓存操作符是性能提示。[PTX ISA · Cache Operators](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#cache-operators)

## Python 实验

模型把缓存设为全相联 LRU。逻辑行轮流分配给两个假想 SM，每个 SM 可保留 4 行，共用的 L2 可保留 16 行。模型忽略分区、预取和缓存之间的失效通知。

```bash
python3 labs/day04/cache_model.py --working-lines 8
python3 labs/day04/cache_model.py --working-lines 12
python3 labs/day04/cache_model.py --working-lines 24
python3 labs/day04/cache_model.py --working-lines 8 --l1-lines 0
```

第一轮缓存为空。第二轮中，8 行可全部在各自的 L1 命中；12 行超过每个 L1 的容量，但可全部在 L2 命中；24 行按相同顺序扫描会驱逐后续需要的 L2 行，所以模型中再次全部未命中。最后一条绕过 L1，复用转到 L2。改动扫描顺序可以改变复用距离，即使工作集大小相同。

## CUDA 实验

将 `sm_80` 换成设备和 Toolkit 都支持的架构。第一个程序参数是输入工作集的 KiB，第二个是每次 kernel 扫描的轮数，第三个是 event 计时内的 launch 数。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 labs/day04/cache_scan.cu -o build/cache_scan
for kib in 64 1024 4096 32768 131072; do
    ./build/cache_scan "$kib" 8 20
done
nvcc -O2 -std=c++17 -arch=compute_80 --ptx labs/day04/cache_scan.cu -o build/cache_scan.ptx
grep -nE 'ld.global.(ca|cg)' build/cache_scan.ptx
ncu --section MemoryWorkloadAnalysis --cache-control none ./build/cache_scan 4096 8 1
```

程序报告标称 L2 容量、两种模式的平均耗时和逻辑读取吞吐。选取明显小于、接近、大于该设备 L2 的工作集再比较。分析吞吐变化时，结合 L1/L2 命中和 DRAM 读量；逻辑读字节包含缓存重复命中的数据，因此可高于 DRAM 带宽。由于一次预热后才开始计时，这里测量反复访问的表现。极小输入还会减少 grid 的 block 数，应把并行度变化与缓存变化一起考虑。

[上一篇：Global memory 对齐、步长与 sector](01-global-memory-sectors.md) · [返回目录](../../README.md) · [下一篇：Shared memory 的 bank 映射与广播](../day05/01-shared-memory-banks.md)
