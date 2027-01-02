# 第 6 天 · 第 1 篇｜Host/device 拷贝与页锁定内存

调用 `cudaMemcpyAsync` 后，CPU 什么时候能继续？设备什么时候拿到数据？这两个问题分别对应提交与完成。页锁定内存影响拷贝可以如何交付给硬件，也影响 CPU 提交拷贝时要做多少工作。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/0_Introduction/simpleStreams/simpleStreams.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/simpleStreams/simpleStreams.cu#L97-L156) | `AllocateHostMemory`、`FreeHostMemory` | 对照新建页锁定缓冲与注册已有缓冲的步骤和释放方式 |
| [CUDA Samples v12.8 · Samples/0_Introduction/asyncAPI/asyncAPI.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/asyncAPI/asyncAPI.cu#L63-L132) | `main`、`increment_kernel`（同文件第 48 行） | 跟踪页锁定输入、异步提交、event 查询与结果检查 |
| [labs/day06/host_copy.cu](../../labs/day06/host_copy.cu) | `runMode`、`measure` | 分别测 pageable 和 pinned 在两个方向的提交与完成 |
| [labs/day06/host_copy.py](../../labs/day06/host_copy.py) | `timeline` | 用一个 H2D 例子演示暂存和 DMA 之间的先后关系 |

## 从主机虚拟地址到 DMA

C++ 标准容器通常使用可分页的主机内存。若驱动需要稳定的 DMA 源，传输可以经过额外的页锁定暂存。上游 `AllocateHostMemory` 展示了两条路径：用 `cudaMallocHost` 直接分配页锁定内存，或用 `cudaHostRegister` 注册现成的地址区间。使用结束后分别调用 `cudaFreeHost`，或先 `cudaHostUnregister` 再按原分配方式释放。该样例的注册分支还请求了映射；普通 H2D/D2H 拷贝只需按接口使用主机缓冲和设备缓冲。页锁定会占用系统资源，较大的长期缓冲应重用并在完成后释放。[CUDA C++ Best Practices Guide · Pinned Memory](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#pinned-memory)

`asyncAPI` 在同一个 stream 中先排入 H2D，再启动 `increment_kernel`，最后排入 D2H 和 stop event。CPU 结束提交后可以执行其他工作，并用 `cudaEventQuery` 查询是否完成。由于数据依赖在同一 stream 内按顺序满足，kernel 读取已到达的设备数据，D2H 也等待 kernel 写完结果。

Runtime 为 pageable 缓冲处理 `cudaMemcpyAsync` 时，调用可能对主机同步，暂存时也可能同步 stream。具体行为取决于路径，不能从函数名推断。程序应等待相应拷贝完成，再修改输入、读取返回结果或释放相关缓冲。[CUDA Runtime API · API Synchronization Behavior](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-runtime-api/api-sync-behavior.html)

## Python 实验

在仓库根目录运行。这个模型假设 pageable H2D 在提交线程完成暂存后启动 DMA，用时间单位展示生命周期，便于手算。

```bash
python3 labs/day06/host_copy.py
python3 labs/day06/host_copy.py --staging 7 --dma 5
```

默认情况下，pageable 路径在时刻 4 返回、时刻 9 完成，pinned 路径在时刻 1 返回、时刻 6 完成。增加暂存开销，查看哪两个时刻跟着后移。真实 CUDA 调用的时间区间需要实测。

## CUDA 实验

将 `sm_80` 换成设备与 Toolkit 支持的架构。参数依次是每次拷贝的 MiB 和每个方向的重复次数。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 labs/day06/host_copy.cu -o build/host_copy
./build/host_copy 1 30
./build/host_copy 32 20
```

每种内存先做一次预热，再分别计时 H2D 和 D2H。两种路径均使用相同的非阻塞 stream。程序在 event 完成后才校验回传内容。

- `submit` 是主机提交循环中 API 调用的平均时间。
- `complete` 从开始提交算起，包含等待 stop event 的时间。
- `stream_span` 来自同一 stream 上的两个 CUDA event，可能包含主机未及时提交时的间隔。程序用这个区间计算拷贝带宽。

对比两种方向和数据量。关注提交与完成之间的差距，如果要分辨 CPU 暂存与实际 DMA 区间，可以在下一篇的 Nsight Systems 时间线里同时查看 CUDA API 和 GPU 活动。

[返回目录](../../README.md) · [下一篇：流、事件与拷贝计算重叠](02-streams-events-and-overlap.md)
