# 第 5 天 · 第 1 篇｜Shared memory 的 bank 映射与广播

同一个 warp 的 32 个 lane 可能都落在同一个 bank。如果它们请求不同的字，需要分批服务；如果它们都读同一个字，硬件可以把结果广播给所有请求者。沿着共享内存的地址算一遍，就能区分这两种情况。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/6_Performance/transpose/transpose.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/6_Performance/transpose/transpose.cu#L139-L190) | `transposeCoalesced`、`transposeNoBankConflicts` | 跟踪 tile 的写入、块级屏障和转置读取 |
| [labs/day05/banks.cu](../../labs/day05/banks.cu) | `readBanks`、`main` | 固定 tile 容量和算术，改变共享内存读取的 stride |
| [labs/day05/banks.py](../../labs/day05/banks.py) | `group_words` | 按 bank 分组，并把同地址的读去重 |

## 先按地址去重，再按 bank 分组

对实验中的标量 32 位读取，连续 32 位字映射到连续 bank，满 32 个后回绕。把共享数组基址当作第 0 个字，忽略对所有地址相同的 bank 偏移，则 `bank = word % 32`。对每个 bank 数 **不同的字地址**。冲突程度可用最忙 bank 上的不同字数来描述。它是访存服务的模型，kernel 耗时还包含指令发射、其他 warp 的工作和输出写入。[CUDA C++ Best Practices Guide · Shared Memory and Memory Banks](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)

| 完整 warp 的读取方式 | 用到的 bank | 最忙 bank 的不同字数 |
| --- | ---: | ---: |
| `tile[0]`，所有 lane 读同一个字 | 1 | 1（广播） |
| `tile[lane]` | 32 | 1 |
| `tile[2 * lane]` | 16 | 2 |
| `tile[32 * lane]` | 1 | 32 |
| `tile[33 * lane]` | 32 | 1 |

对 32 个活跃 lane 和正整数 stride，最忙 bank 上的字数是 `gcd(stride, 32)`。每前进一个 lane，bank 编号加 `stride mod 32`，经过 `32 / gcd(stride,32)` 步回绕。stride 为零需要单独处理，因为字地址本身重复。若只剩部分 lane，直接枚举更清楚。广播规则应用于读，共享写入应独立保证没有多个线程以普通写覆盖同一地址。

## 回到转置源码

两个上游 kernel 都按行写入 tile，屏障后改为按列读取，局部读取下标是 `tile[threadIdx.x][threadIdx.y + i]`。第二个 kernel 把行跨度从 `TILE_DIM` 改成 `TILE_DIM+1`，改变的是共享内存物理下标，全局读写坐标保持一致。上游 v12.8 采用 16 宽的 tile，warp 会跨两个线程行。上表则跟踪本实验的一维 warp 和每 lane 一个 32 位地址。迁移公式时先写出真实的线性线程号和地址，再分组计算。

## Python 实验

```bash
python3 labs/day05/banks.py
python3 labs/day05/banks.py --stride 0 2 32 33 --lanes 13 --offset 5
```

第一条比较广播、连续读和冲突读。第二条只保留低 13 个 lane，再给所有地址加 5 个字，观察 bank 号如何平移、最忙 bank 的字数又如何变化。

## CUDA 实验

在 NVIDIA GPU 环境中运行，将 `sm_80` 替换为该设备和 Toolkit 支持的架构。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 -lineinfo labs/day05/banks.cu -o build/banks
for stride in 0 1 2 16 32 33; do
    ./build/banks "$stride" 1024 512 20
done
ncu --section MemoryWorkloadAnalysis ./build/banks 32 1024 512 1
ncu --section MemoryWorkloadAnalysis ./build/banks 33 1024 512 1
```

每个 block 先初始化同样大小的 tile，再用 `__syncthreads()` 等待写入完成。每轮读取 `tile[lane * stride + round % 32]`，后半项只把当轮请求共同平移。代码通过 `volatile` 保留循环中的共享内存读取。程序校验每个线程的累加结果，并报告同一配置多次 launch 的平均时间。分析时优先看共享内存 **读** 的请求和冲突指标，再解释总时间。初始化使用的写入在各配置中相同。

[返回目录](../../README.md) · [下一篇：寄存器溢出与 local memory](02-register-spilling-and-local-memory.md)
