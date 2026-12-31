# 第 3 天 · 第 2 篇｜延迟隐藏、指令级并行和吞吐

一个 warp 的下一条指令要等寄存器结果时，调度器可以发射另一个就绪 warp 的指令。同一线程若有互不依赖的计算，编译器也可以安排其他独立指令先执行。前者利用线程级并行，后者利用指令级并行（ILP）。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/2_Concepts_and_Techniques/scalarProd/scalarProd_kernel.cuh#L48-L96) | `scalarProdGPU` | 找到单个 `sum` 的循环依赖、线程间的部分和以及块内归约 |
| [labs/day03/ilp.cu](../../labs/day03/ilp.cu) | `accumulate<1>`、`accumulate<4>`、`reference`、`measure` | 固定每线程 FMA 次数，比较一条链与四条链 |
| [labs/day03/ilp.py](../../labs/day03/ilp.py) | `simulate` | 计算每条指令何时能发射、等待多少周期 |

## 先读 `scalarProdGPU` 的依赖关系

`scalarProdGPU` 以 thread block 为单位扫描向量对。每个 `iAccum` 计算一份部分和，内层按 `ACCUM_N` 跨步读取元素，再执行 `sum += d_A[pos] * d_B[pos]`。相邻线程可以处理不同的部分和，同一部分和的下一步却需要上一步的 `sum`。部分和写入共享内存后，块内线程再用树形归约和屏障合并。

这个实现同时包含两类延迟。访存要等操作数到达，累加则要等前一次算术的结果。今天的微基准把输入种子从线程索引生成，只在最后做一次全局写入，让比较聚焦于算术依赖链。实际优化点积时，拆成多个部分和还会改变浮点加法顺序，因此要独立验证误差。

## 依赖链与可发射指令

延迟是生产者结果可供消费者使用的等待时间，吞吐是单位时间内能发射或完成多少工作。比如单发射调度器模型中，一条链的结果要等 4 个周期时，下一次依赖它的指令可以在周期 4 发射。如果同一 warp 有四条独立链，周期 0、1、2、3 可以依次处理四条链，周期 4 再回到第一条链。也可以用四个 warp 各提供一条链，填入这些发射机会。

真实 SM 有多个调度器、不同管线和资源约束。驻留 warp 中只有下一条指令就绪的 warp 才能被选中。增加独立累加器可能增大每线程寄存器需求，反过来限制驻留 warp 数。结合寄存器数、驻留上限、反汇编和实测判断取舍。[CUDA C++ Programming Guide · Hardware Multithreading](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#hardware-multithreading)

## Python 实验

```bash
python3 labs/day03/ilp.py --warps 1 --chains 1
python3 labs/day03/ilp.py --warps 1 --chains 4
python3 labs/day03/ilp.py --warps 4 --chains 1
```

默认延迟为 4，每个 warp 执行 32 条指令。前两条均发射 32 条指令，分别在周期 128 和 35 完成；第三条共有 128 条指令，在周期 131 完成。完成时间包含最后一条指令的延迟，因而不能直接按周期数比较不同工作量。观察 `idle_before_last_issue` 和 `instructions/cycle`，看两种方式如何填补发射空位。这里的周期来自模型，不代表某一款 NVIDIA GPU 的计数器。

## CUDA 实验

用目标架构替换示例里的 `sm_80`。两种模式各执行一遍并用 CPU 的 `std::fma` 校验，再用 event 计时。两者每线程每轮都有四条 FMA；四链版本末尾还要合并累加器，运行较少轮次时这笔开销更明显。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 -Xptxas=-v labs/day03/ilp.cu -o build/ilp
./build/ilp 1 256 100
./build/ilp 256 256 50
./build/ilp 1024 1024 50
cuobjdump --dump-sass build/ilp > build/ilp.sass
grep -nE 'accumulate|FFMA' build/ilp.sass
```

对比同一次运行里的一链和四链。逐条追踪 `FFMA` 的目标寄存器是否成为下一条 FMA 的输入，并对照程序打印的寄存器数、每 SM 最大驻留 block 数和 GFMA/s。GFMA/s 只统计循环里的融合乘加，一次 FMA 对应两次浮点运算。以 1 个 block 开始可以看到很少的可调度 warp，整卡吞吐对比用更大的 grid。试着把轮数调小再调大，观察启动和尾部合并的开销在总时间里占比如何改变。

[上一篇：SM 资源、寄存器与 occupancy](01-sm-resources-and-occupancy.md) · [返回目录](../../README.md) · [下一篇：Global memory 对齐、步长与 sector](../day04/01-global-memory-sectors.md)
