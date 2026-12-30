# 第 2 天 · 第 2 篇｜分支发散、谓词化与独立线程调度

同样各有一半线程走路径 A 和路径 B，如果每个 warp 只走一条路径，和每个 warp 都要走两条路径，执行成本可能不同。先从归约源码看线程条件，再用可控的 kernel 拆出这个差异。

## 源码文件与关键函数

| 文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/2_Concepts_and_Techniques/reduction/reduction_kernel.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L102-L190) | `reduce0`、`reduce1`、`reduce2` | 对比交错与连续线程条件、共享内存地址、同步位置 |
| [labs/day02/divergence.cu](../../labs/day02/divergence.cu) | `choosePath`、`runPath`、`chooseShort`、`benchmark` | 固定线程总数和路径比例，只改变 lane 到路径的映射 |
| [labs/day02/divergence.py](../../labs/day02/divergence.py) | `path_masks`、`summarize` | 统计每个 warp 的路径掩码和非空路径数 |

## 把归约每一轮写成掩码

`reduce0` 的条件是 `tid % (2*s) == 0`。第一轮 `s = 1`，每个 warp 的偶数 lane 做加法，掩码是 `0x55555555`；到 `s = 2`，变成 `0x11111111`。虽然活跃 lane 变少，仍可能有多个 warp 要执行这一轮加法。

`reduce1` 把同一轮的工作重新编号为 `index = 2*s*tid`，由连续线程处理。以 128 线程和 `s = 1` 为例，前 64 个线程执行加法：前两个 warp 的掩码全满，后两个 warp 的掩码为空。但共享内存相邻线程访问的下标相差 2，后续轮次步长更大，可能产生 bank 冲突。

`reduce2` 每轮执行 `tid < s`，由连续线程读写连续的一段共享内存。以同一 block 为例，`s = 64` 时仍是两个完整 warp；当 `s = 16` 时，只剩第一个 warp 的低 16 个 lane 做加法。连续映射把部分活跃 warp 限制在末尾轮次的边界。三个版本的 `cg::sync(cta)` 都在条件外，每轮完成后整个 block 才读写下一轮依赖的数据。对比时同时看掩码和地址，才能区分分支成本与共享内存冲突。

## 从 C++ 条件追到机器指令

实验的 `choosePath` 在两种模式下都使用 256 线程的 block，且每个 block 各有 128 个线程进入两条路径。均匀模式让偶数 warp 选 A、奇数 warp 选 B。混合模式让每个 warp 的偶数 lane 选 A、奇数 lane 选 B。每条路径执行同样次数的整数乘加递推，CPU 按线程的输入和分支选择校验结果。编译器保留的控制流、函数调用和指令调度可以在 SASS 里检查。有效 lane 的数量、指令延迟、并行度和发射开销都会影响耗时。

对于短条件，编译器可以把操作放到带执行谓词的指令里，也可以用选择指令从两个值中取一个。PTX 中的 `@%p`、`@!%p` 和 `selp` 是观察线索。再看目标架构的 SASS，定位 `chooseShort` 的谓词、选择或跳转，以及 `choosePath` 中依赖 lane 的分派。kernel 里还有运行时模式选择和循环，看到 `BRA` 本身不足以确定哪个分支发散。[CUDA C++ Best Practices Guide · Control Flow](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#control-flow)

Volta 起，独立线程调度维护每线程的程序计数器与调用栈，硬件可以组织 warp 的部分 lane 推进。即使线程随后执行到同一段源码，也应按原语规定显式同步。块级共享数据用一致到达的块屏障，已知 warp 子组交换共享内存时用匹配掩码的 `__syncwarp`，寄存器交换则按 shuffle 的掩码约定调用。[CUDA C++ Programming Guide · SIMT Architecture](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#simt-architecture)

## Python 实验

```bash
python3 labs/day02/divergence.py 2
python3 labs/day02/divergence.py 8
```

输入 8 时，两种模式都各有 128 个 lane 选择 A 和 B。均匀模式共 8 个非空 warp 路径实例，混合模式有 16 个。这个计数把一个 warp 需要执行的每条路径各算一次，适合预判利用率差异。GPU 上的耗时须结合指令、调度和计时实测解释。

## CUDA 实验

下面以 Ampere 的 `sm_80` 为例，换成设备和 Toolkit 都支持的架构。两种模式各先运行一次并验证，随后用 CUDA event 计时多次 launch。

```bash
mkdir -p build
nvcc -O2 -std=c++17 -arch=sm_80 labs/day02/divergence.cu -o build/divergence
./build/divergence 64 1 50
./build/divergence 1024 64 50
nvcc -O2 -std=c++17 -arch=compute_80 --ptx labs/day02/divergence.cu -o build/divergence.ptx
cuobjdump --dump-sass build/divergence > build/divergence.sass
grep -nE 'choosePath|chooseShort|bra|selp' build/divergence.ptx
grep -nE 'choosePath|chooseShort|BRA|SEL|CALL' build/divergence.sass
```

三项正确性检查都应输出 `PASS`。比较两组输入，观察递推轮数增加后，均匀与混合模式的时间差如何变化。可以交换主程序里的测量顺序再执行，检查预热或频率变化是否影响结论。记录架构、步数、平均耗时，以及实际找到的分派指令。

[上一篇：SIMT 与 warp 活跃掩码](01-simt-and-warp-masks.md) · [返回目录](../../README.md) · [下一篇：SM 资源、寄存器与 occupancy](../day03/01-sm-resources-and-occupancy.md)
