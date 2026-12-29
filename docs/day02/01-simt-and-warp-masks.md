# 第 2 天 · 第 1 篇｜SIMT 与 warp 活跃掩码

第 1 天用全局索引把元素分给线程。这一篇把视角缩到同一个 warp，观察哪些 lane 有输入、哪些满足谓词，以及它们怎样约定一次协作的参与者。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu#L43-L66) | `filter_arr`、`atomicAggInc` | grid-stride 扫描、在正值分支发现活跃线程、组内选举与广播 |
| [labs/day02/warp_masks.cu](../../labs/day02/warp_masks.cu) | `inspectMasks`、`verify` | 用 ballot 计算显式成员掩码，并对照 CPU 计算 |
| [labs/day02/warp_masks.py](../../labs/day02/warp_masks.py) | `inspect_warp` | 从位图推导成员、紧凑排名和 leader |

## 在 `filter_arr` 里找到实际协作的线程

SM 将一个 block 的线程按线性线程号划成 32 个 lane 一组。SIMT 允许线程有各自的索引、寄存器值与控制流，硬件把执行同一指令的活跃 lane 组织起来执行。对一维 block，`threadIdx.x % 32` 给出 lane，`threadIdx.x / 32` 给出块内 warp。mask 的第 `k` 位对应 lane `k`。在 `filter_arr` 中，每个线程沿 grid-stride 循环读取 `src[i]`，遇到正值才调用 `atomicAggInc`。[CUDA C++ Programming Guide · SIMT Architecture](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#simt-architecture)

进入 `atomicAggInc`，`cg::coalesced_threads()` 在调用位置发现一个活跃线程组。组内 rank 为 0 的线程用一次 `atomicAdd(counter, active.size())` 为组申请连续位置，`active.shfl(res, 0)` 广播起始位置，每个线程再加自己的紧凑 rank。假如一个组由 lane 0、3、6 组成，它们的 rank 是 0、1、2。这个方法保证组内申请的位置互不重复。不同组的原子加法可以按不同顺序完成，因此过滤结果的整体顺序取决于实际执行顺序。发现式线程组的成员来自调用点，不能靠它推断所有满足源代码谓词的 lane 都在同一组。

## 用 ballot 显式约定参与范围

实验固定每个 block 启动 128 线程。所有 lane 都到达两次 `__ballot_sync(0xffffffffu, predicate)`，包括尾部索引越界的线程。第一次投票记录 `index < n`，第二次投票再加上 `index % period == 0`。随后只有第二张位图里的线程进入分支，以同一张位图调用 `__shfl_sync`。leader 是位图最低的置位 lane，因此一定参加广播。组内 rank 是当前位置以下置位的数量。

```text
n = 45, period = 3
warp 1 的 base = 32，合法索引为 32..44，对应 lane 0..12
投票选中索引 33、36、39、42，对应 lane 1、4、7、10
valid = 0x00001fff，selected = 0x00000492，leader index = 33
```

`__activemask()` 返回执行到该位置时的活跃快照。若要记录某个谓词的全体成员，先在共同到达的位置用 ballot，再进入分支。warp shuffle 的调用者都必须在掩码内，掩码里尚未退出的 lane 必须用同一掩码参与对应调用，读取的源 lane 也要参加。需要通过共享内存传递数据时，还应使用与参与范围匹配的同步原语建立内存顺序。[CUDA C++ Programming Guide · Warp Vote Functions](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#warp-vote-functions) · [Warp Shuffle Functions](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#warp-shuffle-functions)

## Python 实验

在仓库根目录运行，只需要 Python 3。

```bash
python3 labs/day02/warp_masks.py 45 3
python3 labs/day02/warp_masks.py 33 100
python3 labs/day02/warp_masks.py 65 1
```

第一条验证稀疏成员和尾部位图。第二条包含有合法元素却无人入选的 warp，也包含完全超出输入范围的 warp。第三条中有效位图与入选位图相同。Python 枚举位图和排名，避免把串行模拟当作硬件调度轨迹。

## CUDA 实验

在带 NVIDIA GPU 的环境运行。将 `sm_80` 换成设备和 Toolkit 都支持的架构，建议使用 Volta（计算能力 7.0）或更新的设备。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 labs/day02/warp_masks.cu -o build/warp_masks
./build/warp_masks 45 3
./build/warp_masks 33 100
./build/warp_masks 65 1
compute-sanitizer --tool synccheck ./build/warp_masks 45 3
```

程序读取所有已启动线程的记录，包括超过 `n` 的 lane，并校验掩码、rank 和广播结果。试着在 Python 中把谓词改成 `i % 5 == 2`，先手算第二个 warp 的位图，再把同样的谓词改到 CUDA kernel 和 CPU 参考里。

[返回目录](../../README.md) · [下一篇：分支发散、谓词化与独立线程调度](02-branch-divergence.md)
