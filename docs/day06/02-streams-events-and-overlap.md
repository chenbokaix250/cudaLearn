# 第 6 天 · 第 2 篇｜流、事件与拷贝计算重叠

同一块数据必须先传到设备、再计算、最后传回主机。不同数据块互不依赖时，GPU 可以在一块数据计算期间搬运另一块。这篇用同一组数据块比较一个 stream 和多个 stream，并在时间线里验证是否发生重叠。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/0_Introduction/simpleStreams/simpleStreams.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/simpleStreams/simpleStreams.cu#L377-L424) | `main`、`init_array`（同文件第 78 行） | 比较串行循环和分块循环，检查每段设备与主机地址 |
| [CUDA Samples v12.8 · Samples/0_Introduction/asyncAPI/asyncAPI.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/asyncAPI/asyncAPI.cu#L98-L130) | `main` | 观察单 stream 上的 H2D、kernel 和 D2H 顺序，以及 CPU 查询完成事件 |
| [labs/day06/overlap.cu](../../labs/day06/overlap.cu) | `runPipeline`、`processChunk`、`measure` | 按块提交三个阶段，用 event 汇合工作流并校验输出 |
| [labs/day06/overlap.py](../../labs/day06/overlap.py) | `schedule` | 建模 stream 和引擎的可用时间 |

## 先画数据依赖

`simpleStreams` 的串行段在循环中启动一个 kernel，再拷贝全部结果。分块段把各段 `d_a` 交给不同 stream，先排入各 kernel，再排入各段 D2H。某个 stream 的拷贝等待同一 stream 上的 kernel，因此块内顺序有保障。不同 stream 各自操作不重叠的地址区间，GPU 有机会调度这些块的计算和传输。上游样例用 stream 0 的 event 包围这些工作，阅读时要结合样例依赖的 legacy default stream 行为。

本实验给每个块提交 `H2D → processChunk → D2H`，并用对照组保持块数、大小、计算轮数和 pinned 缓冲一致。各块按原顺序轮流分配到一个或多个使用 `cudaStreamNonBlocking` 创建的工作流。开始时工作流等协调流的 start event。结束时每个工作流记录自己的 done event，协调流等待全部 done 再记 stop。这个顺序显式指定计时范围，能够覆盖所有拷贝和 kernel，也让 CPU 等待 stop 后才能安全读取输出。[CUDA C++ Programming Guide · Explicit Synchronization](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#explicit-synchronization)

## 什么时候能重叠

非默认工作流、页锁定缓冲和独立块让重叠成为可能。查询 `asyncEngineCount` 可以了解设备支持的异步引擎数量；实际重叠还取决于提交顺序、传输方向、拷贝与计算资源和队列情况。增加流可能提高吞吐，也可能增加提交开销。相同 stream 的三个阶段保持有序；观测重叠时应查看两个不同块的 GPU 活动是否在时间上交叠。[CUDA C++ Best Practices Guide · Asynchronous and Overlapping Transfers with Computation](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)

## Python 实验

模型设一个计算引擎，拷贝可以共用一个 FIFO 引擎，或分别使用 H2D 和 D2H 引擎。它按提交顺序预排操作，不计提交开销。每条操作取 stream 和对应引擎都空闲的最早时刻。

```bash
python3 labs/day06/overlap.py --chunks 6 --streams 1
python3 labs/day06/overlap.py --chunks 6 --streams 3
python3 labs/day06/overlap.py --chunks 6 --streams 3 --copy-engines 1
```

在默认阶段耗时 3、5、3 下，单 stream 需要 66 个单位。3 个 stream 和 2 个拷贝引擎时，模型只需 36 个单位。看表里 chunk 1 的 H2D 和 chunk 0 的 kernel 如何同时开始。改成一个拷贝引擎后，该 FIFO 模型会把前块 D2H 排在后块 H2D 之前，阻碍流水化。实际驱动的调度和硬件限制以 GPU 时间线为准。

## CUDA 实验

把 `sm_80` 换成设备和 Toolkit 支持的架构。参数依次为元素总数、块数、工作流数、每元素的计算轮数。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 -lineinfo labs/day06/overlap.cu -o build/overlap
./build/overlap 4194307 8 4 64
./build/overlap 4194307 16 4 16
nsys profile --trace=cuda --stats=true -o build/day06-overlap ./build/overlap 4194307 8 4 64
```

第一个输入有不能整除的尾部，程序确保前几个块多分一个元素，无需补零。每种配置先预热一次，再报告 `event_span` 和包含 CPU 提交及等待的 `host_wall`。两种配置都应该通过逐元素校验。在 Nsight Systems 打开生成的 `build/day06-overlap.nsys-rep`，对照一条 stream 和多条 stream 的 CUDA GPU 活动行。重点找不同块的 H2D、kernel、D2H 在横轴上是否重叠；CPU 调用快速返回和摘要表中的耗时加总都不能单独证明重叠。[Nsight Systems User Guide · CUDA Trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)

[上一篇：Host/device 拷贝与页锁定内存](01-host-device-copy-and-pinned-memory.md) · [返回目录](../../README.md)
