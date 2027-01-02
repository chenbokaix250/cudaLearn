# 第 5 天 · 第 2 篇｜寄存器溢出与 local memory

第 3 天用多个独立累加器增加指令级并行。本篇追踪这些值同时存活时需要多少存储，并用两种对照区分寄存器溢出和本来就需要可寻址空间的线程私有数组。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel2.cuh](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel2.cuh#L96-L126) | `CUDAsubroutineInplaceDCTvector` | 找出多个输出共用的中间值及各自最后一次使用 |
| [同一文件的 kernel](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel2.cuh#L195-L228) | `CUDAkernel2DCT` | 确认 `Vect0` 的来源是 block 的共享 tile，别把其读写算成溢出 |
| [labs/day05/spill.cu](../../labs/day05/spill.cu) | `keepStates<8>`、`keepStates<64>`、`indexedArray`、`measure` | 增加跨迭代存活值，另设动态索引的私有数组作对照 |
| [labs/day05/liveness.py](../../labs/day05/liveness.py) | `program`、`peak_live` | 逆向遍历指令，估计同时存活的值 |

## 中间值用到什么时候

在 `CUDAsubroutineInplaceDCTvector` 中，`X07P` 和 `X34P` 一起生成两个临时结果。读完它们的最后一个消费者之后，这两个源值就可以被覆盖。相反，`X07M`、`X61M`、`X25M` 和 `X43M` 反复参与多个奇数位置的输出，它们的使用范围重叠。上游 kernel 对共享 tile 先做行变换，再做列变换，输入和输出所访问的 tile 与临时标量的寄存器分配是两件事。通过源码可以判断值的依赖，实际分配要看目标架构的编译结果。

在一条直线程序中，可以从最后可观察输出开始向前扫描。遇到一条指令，先从集合中移除它定义的值，再加入它读取的值。集合峰值表示这份固定调度里，有多少值在某个指令边界仍会被后续使用。编译器还能重排、合并、重算或复用值，因此这个峰值只是理解压力的模型。

## 识别 local memory 的来源

CUDA local memory 是线程私有的设备内存地址空间。由运行时下标寻址的私有数组、函数栈及寄存器溢出都可能占用它。值被溢出时，编译器把值保存到 local memory，需要它时再加载。local memory 流量可经缓存，如果 warp 内各 lane 访问相同的线程内相对偏移，访问也可以合并。仍应对照动态执行次数判断开销，尤其是循环里的额外读写。[CUDA C++ Programming Guide · Local Memory](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#local-memory)

先看 `ptxas -v` 的每函数寄存器数、stack frame 和 spill stores/loads。再看 SASS 的本地访存，如目标架构上的 `LDL` 或 `STL`。PTX 的 `.local`、`ld.local`、`st.local` 能显示前端已生成的本地存储；后端分配寄存器时还可能产生新的溢出。因此单独查看 PTX 或程序打印的 `localSizeBytes` 都不足以判断有无溢出。[CUDA C++ Best Practices Guide · Register Pressure](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#register-pressure)

## Python 实验

```bash
python3 labs/day05/liveness.py --states 16 --batch 4 --budget 8
python3 labs/day05/liveness.py --states 64 --batch 8 --budget 32
```

玩具程序中每个状态有一条独立递推，最后按相同次序汇总。一次保留全部状态与分批完成拥有相同的计算量，指令的排列不同。第一条的峰值分别是 17 和 5，超过预算的活跃值数只是压力信号，无法用来推算访存指令数。分批可缩短生命周期，同时也减少能并行推进的独立链。

## CUDA 实验

在有 NVIDIA GPU 的环境运行，按设备和 Toolkit 调整示例中的 `sm_80`。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 -Xptxas=-v labs/day05/spill.cu -o build/spill_default
nvcc -O2 -std=c++17 -arch=sm_80 -Xptxas=-v --maxrregcount=32 labs/day05/spill.cu -o build/spill_cap32
./build/spill_default 64 32 30
./build/spill_cap32 64 32 30
cuobjdump --dump-sass build/spill_cap32 > build/spill_cap32.sass
grep -nE 'Function|LDL|STL' build/spill_cap32.sass
```

`keepStates` 让 8 或 64 个状态跨循环保留，并把所有更新结果汇总。比较两份二进制里**同一个** `states-64` kernel 的 spill 报告和时间，这样每线程的算法工作量一致。较低上限可能增加可驻留的 warp，也可能引入溢出。编译器、ABI 和目标架构会影响实际分配，以 `ptxas` 输出为准。若未产生可比较的溢出，记录该结果，再尝试把状态数增加到 128 后重编译两份。

`indexedArray` 使用运行时动态下标读一个 `volatile` 私有数组。检查它有无 local/stack 空间，并与 spill 计数分别记录。三种 kernel 都以 CPU 参考校验，计时只覆盖重复 launch。

[上一篇：Shared memory 的 bank 映射与广播](01-shared-memory-banks.md) · [返回目录](../../README.md) · [下一篇：Host/device 拷贝与页锁定内存](../day06/01-host-device-copy-and-pinned-memory.md)
