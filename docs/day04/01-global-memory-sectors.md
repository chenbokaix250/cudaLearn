# 第 4 天 · 第 1 篇｜Global memory 对齐、步长与 sector

第 1 天用矩阵转置看到了跨行写入。今天固定输出连续，把输入偏移和步长变成两个参数，从地址算出一个 warp 读了几个 sector，再对照 GPU 上的访存表现。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/6_Performance/transpose/transpose.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/6_Performance/transpose/transpose.cu#L82-L135) | `copy`、`transposeNaive` | 前者读写使用同一下标，后者把写地址变成跨行访问 |
| [CUDA C++ Best Practices Guide · 对齐与步长示例](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) | `offsetCopy`、`strideCopy` | 观察改变下标前后的地址分布 |
| [labs/day04/sectors.cu](../../labs/day04/sectors.cu) | `gatherWords`、`main` | 保持输出连续，独立改变输入的偏移和步长 |
| [labs/day04/sectors.py](../../labs/day04/sectors.py) | `sectors` | 枚举 warp 请求和相邻 warp 可复用的 sector |

## 从下标到 sector

上游 `copy` 对读写使用相同的行优先下标，`transposeNaive` 使用 `x + width*y` 读、`y + height*x` 写。沿同一行观察增大的 `threadIdx.x`，读地址相差一个元素，转置写地址相差 `height` 个元素。今天把这个推导移到读取侧，把每个地址公式拆成三部分。

```text
i = warp * 32 + lane
byte_offset = 4 * (offset + i * stride)
sector = floor(byte_offset / 32)
```

在采用 32 字节 sector 的设备上，对单次标量访存指令按活跃 lane 枚举地址，再去重 sector 编号。这里数据是 4 字节自然对齐的标量，基址取 `cudaMalloc` 分配的对齐地址。标量的自然对齐保证每个 word 不跨 sector；即使每个 word 仍对齐，数组起点偏移一个 word 也会改变 warp 的 sector 覆盖。[CUDA C++ Best Practices Guide · Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

| 首个完整 warp | 请求 sector 数 | 请求中有用字节比例 |
| --- | ---: | ---: |
| offset=0, stride=1 | 4 | 128/128 = 100% |
| offset=1, stride=1 | 5 | 128/160 = 80% |
| offset=0, stride=2 | 8 | 128/256 = 50% |
| offset=0, stride=8 | 32 | 128/1024 = 12.5% |

以 offset=1 为例，warp 0 的最后一个 sector 同时是 warp 1 的第一个 sector。两个 warp 共发出 10 个模型 sector 请求，合起来只访问 9 个不同的 sector。重复 sector 可能从缓存满足；实际下游流量还受调度、缓存容量和替换影响。把 warp 请求、L2 请求与 DRAM 字节数分开分析，才能解释偏移实验的时间差。

## Python 实验

在仓库根目录运行，用 `--elements` 保留部分尾部 lane，观察活跃线程数如何改变请求。

```bash
python3 labs/day04/sectors.py --offset 0 --stride 1
python3 labs/day04/sectors.py --offset 1 --stride 1
python3 labs/day04/sectors.py --offset 0 --stride 8
python3 labs/day04/sectors.py --offset 1 --stride 2 --elements 35
```

前三组的首个 warp 分别访问 4、5、32 个 sector。最后一组的第二个 warp 只有 3 个活跃 lane，先手算它们的字节地址再核对输出。

## CUDA 实验

示例使用 `sm_80`，编译时换成设备和 Toolkit 都支持的目标架构。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 labs/day04/sectors.cu -o build/sectors
./build/sectors 0 1 1048579 50
./build/sectors 1 1 1048579 50
./build/sectors 0 8 1048579 50
ncu --section MemoryWorkloadAnalysis ./build/sectors 1 1 1048579 1
```

每组先校验所有结果，再用 CUDA event 测多次启动的平均耗时。有效带宽按每个输出逻辑上读 4 字节、写 4 字节计算。用分析器对比全局读取 request 数、sector 数和 DRAM 字节数，其中每次请求对应的 sector 数最接近 Python 的计数口径。比较不同 stride 时记录 `input_span`，因为实际覆盖的地址范围也随 stride 增长，缓存和地址转换可能同时改变。

[返回目录](../../README.md) · [下一篇：L1、L2 和工作集大小](02-caches-and-working-set.md)
