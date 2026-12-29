# 第 1 天 · 第 2 篇｜矩阵转置与内存合并访问

行优先矩阵的转置只需完成 `B[x, y] = A[y, x]`。同样的数学操作，线程可以产生连续或高度分散的内存地址。这篇用转置追踪一个 warp 的读写地址，并用共享内存分别处理全局访存与 bank 冲突。

## 源码文件与关键函数

| 源码文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/6_Performance/transpose/transpose.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/6_Performance/transpose/transpose.cu#L124-L191) | `transposeNaive`、`transposeCoalesced`、`transposeNoBankConflicts` | 逐线程转置、共享 tile、padding |
| [同一文件中的 CPU 参考和计时循环](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/6_Performance/transpose/transpose.cu#L302-L580) | `computeTransposeGold`、`main` | 生成参考结果，用 event 计时重复执行的 kernel |
| [labs/day01/transpose.cu](../../labs/day01/transpose.cu) | `transposeNaive`、`transposeTiled<0>`、`transposeTiled<1>`、`benchmark` | 同一 launch 配置下比较三种实现，校验非整除矩形 |
| [labs/day01/transpose.py](../../labs/day01/transpose.py) | `transpose`、`main` | 验证 tile 映射，打印 lane 对应的字节偏移和 bank 数 |

## 沿着 warp 看地址

输入宽 `W`、高 `H` 时，读 `A[y * W + x]`，写 `B[x * H + y]`。同一个 warp 若让 lane 沿 `x` 增长，相邻线程读地址相差 4 字节，写地址相差 `H * 4` 字节。比如 `H = 19` 时，前四个 lane 的写偏移是 0、76、152、228。在支持 32 字节 sector 合并规则的设备上，32 个对齐的连续 float 覆盖 4 个 sector；步长 76 字节的 32 个有效 lane 则触及 32 个不同 sector。这里数的是单次 warp 访问涉及的 sector，实际 DRAM 流量还受缓存命中、对齐和其他 warp 的访问影响。[CUDA C++ Best Practices Guide · Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

上游 `transposeCoalesced` 先让 warp 逐行读入共享 tile，再交换 tile 的 block 坐标和局部读索引，使输出也沿行连续写入。上游用 `cg::sync(cta)` 等待块内线程完成写入，本实验用 `__syncthreads()`。非整除矩形中的部分线程会跳过全局读写，屏障仍由整个 block 到达。输出边界检查通过时，对应的输入坐标也在有效范围内，因此共享内存读取有配对的写入。

## 给共享 tile 加一列

上游固定 `TILE_DIM=16`、`BLOCK_ROWS=16`。实验改用 `32×32` 的逻辑 tile 和 `32×8` 的 block，让一整个 warp 对应一行，每个线程负责四行中的对应位置。在按 32 个 bank、4 字节字宽建模时，bank 编号可写为 `(row * pitch + col) % 32`。从 `tile[threadIdx.x][threadIdx.y + row]` 读列时，lane 变化对应共享内存的行号变化。

- `pitch = 32` 时，各 lane 命中同一个 bank 的不同地址。
- `pitch = 33` 时，bank 编号随行号变化，32 个 lane 分别命中 32 个 bank。

额外一列只改变共享内存行距，三种实现的输出布局相同。固定同一个输入和 launch 配置能帮助区分合并访问与 bank 冲突各自的影响。[CUDA C++ Best Practices Guide · Shared Memory and Memory Banks](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)

## Python 实验

```bash
python3 labs/day01/transpose.py 37 19
python3 labs/day01/transpose.py 37 65
python3 labs/day01/transpose.py 1 33
```

第一组会校验三种转置，并打印首个 warp 前几个 lane 的地址。朴素写入的步长是 76 字节，共享 tile 版本的写入步长是 4 字节。第二组让输出变得更宽，观察朴素写入步长如何变化。最后一组检查只有一列且跨 tile 的输入。Python 的 bank 计数采用完整 32-lane 的列读模型，实际边界块可能只有部分 lane 参与。这里观察地址和布局，GPU 耗时由下面的实验测量。

## CUDA 实验

```bash
mkdir -p build
nvcc -O2 -std=c++17 labs/day01/transpose.cu -o build/transpose
./build/transpose 37 19 20
./build/transpose 4096 3072 50
./build/transpose 4097 3073 50
```

每个版本先执行一次并与 CPU 参考逐项对照，再用同一 stream 中的 CUDA event 包围多次 kernel 启动。三种实现都应输出 `PASS`。程序报告平均每次 kernel 耗时，并用 `2 * W * H * sizeof(float) / seconds / 1e9` 计算有效带宽。分子是逻辑上读一遍、写一遍的数据量。小矩阵主要用于验证边界，分析带宽时比较大矩阵，并重复整条命令观察波动。可以用 `ncu --section MemoryWorkloadAnalysis ./build/transpose 4096 3072 1` 检查当前设备上可见的全局访存和共享内存指标。报告时把计数器观察与有效带宽分开记录。[CUDA C++ Best Practices Guide · Effective Bandwidth Calculation](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation)

练习：保持逻辑 tile 为 32，尝试把 `blockRows` 从 8 改为 16。先推导线程数、每线程处理的行数和每块共享内存容量，再用相同的矩阵形状实测。也可以比较 4096 与 4097 两种宽度，追踪相邻行起点的对齐变化。

[上一篇](01-thread-indexing.md) · [返回学习目录](../../README.md) · [下一篇：SIMT 与 warp 活跃掩码](../day02/01-simt-and-warp-masks.md)
