# 第 3 天 · 第 1 篇｜SM 资源、寄存器与 occupancy

一个 kernel 的 grid 可以包含几万个 block，同一时刻驻留在一个 SM 上的 block 却受资源限制。用 occupancy 估算这些 block 提供多少驻留 warp，再用计时判断增加驻留 warp 是否有收益。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/0_Introduction/simpleOccupancy/simpleOccupancy.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/simpleOccupancy/simpleOccupancy.cu#L41-L160) | `square`、`reportPotentialOccupancy`、`launchConfig` | 对照 block 配置、驻留上限与 CUDA event 计时 |
| [labs/day03/occupancy.cu](../../labs/day03/occupancy.cu) | `square`、`measure`、`main` | 查询内核属性并扫描 block 尺寸与动态共享内存 |
| [labs/day03/occupancy.py](../../labs/day03/occupancy.py) | `estimate` | 逐项计算简化资源模型的驻留限制 |

## 从 block 数推到理论 occupancy

上游 `reportPotentialOccupancy` 调用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`，传入 kernel、每 block 线程数及每 block 动态共享内存字节数，得到每 SM 最多驻留多少个该类型的 block。上游样例使用的 block 尺寸是 warp 的整数倍。要处理普通尺寸，先对每个 block 的线程数按 warp 向上取整，再乘驻留 block 数，例如 33 个线程占两个 warp 名额。理论 occupancy 是驻留 warp 上限除以硬件支持的最大驻留 warp 数。[CUDA C++ Programming Guide · Occupancy Calculator](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#occupancy-calculator)

SM 同时受 block 个数、warp 名额、寄存器和共享内存的约束。用于推导的简化式如下。

```text
warps_per_block = ceil(threads_per_block / 32)
resident_blocks = min(
    block 上限,
    floor(warp 上限 / warps_per_block),
    floor(SM 寄存器数 / 每 block 分配的寄存器数),
    floor(SM 共享内存 / 每 block 分配的共享内存)
)
```

零共享内存申请跳过对应除法。每个线程实际用几个寄存器由编译器生成的代码决定，可以用 `-Xptxas=-v` 或 `cudaFuncGetAttributes` 检查。硬件按特定粒度分配寄存器和共享内存，并可能受 SM 分区等细节约束，手算适合定位最可能的瓶颈，具体架构和 kernel 的上限以运行时查询为准。[CUDA C++ Best Practices Guide · Occupancy 与 Register Pressure](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#occupancy)

上游 `launchConfig` 还演示了 `cudaOccupancyMaxPotentialBlockSize`，它给出一个理论配置及充分供给全设备的最小 grid 大小。实际发射的 grid 仍然要覆盖输入。即使理论值高，grid 太小、最后一波 block 不满或 warp 等待数据，都可能降低实际利用率。性能还要看每条指令的产出和访存成本。

## Python 实验

在仓库根目录运行，只需要 Python 3。

```bash
python3 labs/day03/occupancy.py --threads 32 33 128 256
python3 labs/day03/occupancy.py --threads 128 256 --registers 80
python3 labs/day03/occupancy.py --threads 128 256 --shared-kib 32
```

模型定义一个假想 SM，最多 16 个 block、64 个 warp、65536 个 32 位寄存器和 64 KiB 共享内存。第一条可看到 32 线程的 block 即使能驻留 16 个也只有 25% occupancy，128 线程时同样 16 个 block 可占满 64 个 warp 名额。第三条每个 block 申请 32 KiB，最多驻留两个 block。先预测每一行的限制项，再检查输出。

## CUDA 实验

使用有 NVIDIA GPU 的环境，将示例 `sm_80` 替换为设备与 Toolkit 都支持的架构。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 -Xptxas=-v labs/day03/occupancy.cu -o build/occupancy
./build/occupancy 1048579 50
./build/occupancy 1027 100
```

每个可行配置先用 CPU 对照校验，再报告资源上限和平均 kernel 耗时。动态共享内存取 0、16、32 KiB。kernel 不访问这段内存，启动时预留它可以减少某些配置的驻留 block，同时保持 kernel 指令和输入一致。硬件的共享内存与 L1 配置也可能受影响，分析耗时时应记录该设备的特点。[CUDA C++ Best Practices Guide · Effects of Shared Memory](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#effects-of-shared-memory)

固定 `threads=128` 比较共享内存扫描，再比较大 grid 与小 grid 的耗时。小 grid 往往无法用尽所有 SM，因此理论 occupancy 相同也可能呈现不同利用率。如果使用 Nsight Compute，可读取 Occupancy 小节的理论值和 achieved occupancy，再与 event 计时一起记录。

[返回目录](../../README.md) · [下一篇：延迟隐藏、指令级并行和吞吐](02-latency-hiding-and-ilp.md)
