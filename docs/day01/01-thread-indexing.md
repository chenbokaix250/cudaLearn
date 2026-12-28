# 第 1 天 · 第 1 篇｜向量加法与线程索引

给定两个长度为 `n` 的向量，每个输出元素 `C[i]` 只依赖 `A[i]` 和 `B[i]`。向量加法适合作为第一个算子，因为并行正确性可以归结为两个条件：每个有效索引都有线程处理，每个有效索引只由一个线程写入。

## 源码文件与关键函数

| 源码文件 | 关键函数 | 阅读重点 |
| --- | --- | --- |
| [CUDA Samples v12.8 · Samples/0_Introduction/vectorAdd/vectorAdd.cu](https://github.com/NVIDIA/cuda-samples/blob/db3eea23946bca2e90a75eca2b5b3e07158a9e11/Samples/0_Introduction/vectorAdd/vectorAdd.cu#L48-L176) | `vectorAdd`、`main` | 全局索引的构造、尾块保护、设备内存和拷贝、kernel 启动及 CPU 校验 |
| [labs/day01/vector_add.cu](../../labs/day01/vector_add.cu) | `addOnePerThread`、`addGridStride`、`verify` | 用同一组数据比较两种工作分配方式 |
| [labs/day01/vector_add.py](../../labs/day01/vector_add.py) | `assignments`、`check` | 打印线程负责的元素，检查遗漏和重复写入 |

## 从 `main` 走到 GPU

上游 `main` 先在 CPU 端初始化数据，再用 `cudaMalloc` 分配设备缓冲，并用两次 `cudaMemcpy(..., cudaMemcpyHostToDevice)` 传入数据。接着，`vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(...)` 提交一维 grid。尖括号里配置的是 block 数和每个 block 的线程数。kernel 参数里的指针是设备指针。

进入 `vectorAdd` 后，`blockIdx.x` 指明所在的 block，`blockDim.x` 给出每块的线程数，`threadIdx.x` 是块内序号。把它们变成全局索引：

```text
i = blockIdx.x * blockDim.x + threadIdx.x
```

取 `n = 19`、每块 8 线程，向上取整需要 3 个 block。三个 block 对应索引 0–7、8–15、16–23。最后一个 block 只有线程 0、1、2 能写输出，`i < n` 保护其余五个线程。对任意有效索引 `i`，`i / 8` 和 `i % 8` 唯一确定应处理它的 block 和线程，因此可直接证明覆盖与唯一性。8 线程适合手算。GPU 实际以 32 线程的 warp 为调度单位，只有 8 线程的 block 会形成一个部分填充的 warp。常规 block 可以独立地在 SM 上执行，应用程序不依赖 block 的先后顺序。[CUDA C++ Programming Guide · Thread Hierarchy 与 SIMT](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#thread-hierarchy)

上游随后用 `cudaGetLastError()` 检查启动，并且在同步的设备到主机拷贝完成后校验结果。实验代码额外显式调用 `cudaDeviceSynchronize()`，帮助区分启动时报错和执行期间出现的错误。测纯 kernel 耗时时，应把同步与拷贝的口径写清楚。第 2 篇会用 CUDA event 做这件事。[CUDA Runtime API · Error Handling](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-runtime-api/group__CUDART__ERROR.html)

## 用 grid-stride 循环改变工作分配

把已启动的线程总数记为 `S = gridDim.x * blockDim.x`。线程 `t` 处理 `t, t + S, t + 2S, ...`，遇到 `n` 停止。每个 `i` 对 `S` 的余数是它所属的线程，所以同一个 grid 可以处理任意更大的输入，并保持唯一写入。同一轮中相邻线程仍处理相邻元素，这一点会直接影响下一篇的访存分析。

以 1 个 block、8 个线程处理 19 个元素为例，线程 0 处理 0、8、16，线程 3 处理 3、11。grid 的大小现在是可调参数。一个 block 足以证明覆盖成立，要充分利用多个 SM，实验时还要扩大 grid 并测量吞吐。

## Python 实验

在仓库根目录运行，只需要 Python 3。

```bash
python3 labs/day01/vector_add.py 19 8 1
python3 labs/day01/vector_add.py 19 8 2
python3 labs/day01/vector_add.py 1003 128 3
```

前两条命令把 stride 从 8 改为 16。观察线程 0 的索引从 `[0, 8, 16]` 变为 `[0, 16]`，而两次都验证每个元素恰好写一次。最后一条同时覆盖非整除尾块和多轮循环。Python 串行枚举线程归属，输出可以验证索引推导。

## CUDA 实验

```bash
mkdir -p build
nvcc -O2 -std=c++17 labs/day01/vector_add.cu -o build/vector_add
./build/vector_add 1003 128 3
./build/vector_add 1024 256 4
./build/vector_add 1 64 1
```

第一组预期输出 `PASS n=1003 threads=128 one_per_thread_blocks=8 grid_stride_blocks=3`。第二组让两种写法各启动 1024 个线程，第三组只允许一个线程写入。需要进一步检查设备越界时，可以运行 `compute-sanitizer --tool memcheck ./build/vector_add 1003 128 3`。

练习：把 `fullGrid` 暂时改成向下取整，再运行第一组输入。预测哪些元素会漏写，并用实验里的哨兵值校验你的推导。完成后恢复原公式。

[返回学习目录](../../README.md) · [下一篇：矩阵转置与内存合并访问](02-memory-coalescing.md)
