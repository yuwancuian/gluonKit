# Gluon 编译与运行排错

通用条目以 Triton 3.8.0 为参考。先在 traceback 中找最早指向算子源码或目标指令的错误，结合输入、布局与当前编译器分支检查原因。

## 通用排错（布局与目标资源）

| 报错特征 | 先查什么 | 可验证的改法 |
|---|---|---|
| `threads_per_warp` / warp 线程数不合法 | 检查各维线程数乘积以及目标执行组宽度 | 令 `prod(threads_per_warp)` 匹配目标 `warp_size`，例如 NVIDIA 为 32，MetaX Wave64 为 64 |
| `num_warps` 与 `warps_per_cta` 不匹配 | 对照启动参数与张量布局 | 令 `prod(warps_per_cta) == num_warps`，重新编译该启动配置 |
| `arange`、`load`、`store` 缺布局或广播失败 | 检查一维坐标扩展后的轴、形状和父布局 | 二维 tile 可从同一父布局为行、列坐标分别派生 `SliceLayout(1, parent)`、`SliceLayout(0, parent)`。[广播与示例](gluon-api-common.md) |
| `OutOfResources: shared memory` | 检查每个 block 的 tile 和 stage 总占用 | 用目标环境的 `gk probe` 查看适配器返回的单块共享内存上限 `smem_per_block_optin`，减小 tile 或 stage 数并重新编译 |

## 通用排错（JIT 语法与环境）

| 报错特征 | 先查什么 | 可验证的改法 |
|---|---|---|
| `mp is already defined. constexpr cannot be reassigned.` | 是否在 `gl.static_range` 中多次以 `mp: gl.constexpr = ...` 绑定同名变量 | 循环不变量移到循环外。随迭代变化的值写入表达式，或使用普通局部赋值 |
| `'In' object has no attribute '__name__'` | JIT 函数是否使用了 `x in (1, 2, 4)` | 将该判断展开，例如 `(x == 1) \| (x == 2) \| (x == 4)` |
| `'Tuple' object has no attribute 'func'` | JIT 函数是否直接用 `for x in (1, 2, 4)` 遍历元组 | 对这组三个值用 `for i in gl.static_range(3)`，循环体内令 `x = 1 << i` |
| `ValueError: @jit functions should be defined in a Python file` | 是否通过 `python -c` 定义临时 kernel，JIT 无法取得函数源码 | 将带 `@gluon.jit` 的函数写进 `.py` 文件，运行或导入该文件 |
| `Read-only file system: '.../.triton'` | 直接运行 Python 时，确认 Triton 缓存目标是否可写 | 从仓库根目录使用目标环境的 `gk check <eval.py>`，校验通过后再 bench。单独调试 Python 时可设 `TRITON_CACHE_DIR=.gluonkit/triton_cache` |

## NVIDIA 专用排错

| 报错特征 | 先查什么 | 可验证的改法 |
|---|---|---|
| `mma_v2` 的输入类型或布局不合法 | 检查 A、B 是否仍在普通加载布局，以及各自的 operand index 和 parent | 从共享 tile 用对应的 `DotOperandLayout` 加载 A、B，再调用 MMA。[sm86 乘数和累加器布局](nvidia/nvidia-sm86.md) |
| `cp.async does not support transfers smaller than 4 bytes; calculated this as 2 bytes`，有时随后出现 `failed to legalize operation 'ttg.async_copy_global_to_local'` | 检查指针、行步长和 mask。行主序 FP16 GEMM 中 A 的 K 或 B 的 N 为奇数时，相邻行起点相差奇数个 FP16 元素 | 若该路径无法保证至少 4 字节连续拷贝，用 `gl.load(ptr, mask=mask, other=0)` 后接 `tile.store(value)`，保留 stage 间所需的同步。对承诺支持奇数尺寸的接口，用触发问题的尺寸校验 |

## MetaX C 系列排错参考

先核对目标设备、mcTriton 分支和编译产物。下表中的 `pipeline` 和 `scenario` 是需要在当前普通 Triton 编译路径确认的候选配置。Gluon 路径按实际支持的接口和生成指令验证。[FlagGems MetaX 优化指南](https://flagos-ai.github.io/FlagGems/zh-cn/optimization/metax/)

| 现象 | 诊断与修复 |
| --- | --- |
| `num_warps` 较小但占用率仍低 | 从编译产物或资源报告检查寄存器溢出和 Private Memory 分配。目标工具链支持时可用 `--resource-usage`。再检查动态索引访问的局部数组和未内联函数。 |
| 小 M GEMM 吞吐低 | 先核对有效计算量和流水线开销。已确认选项可用的 mcTriton `tl.dot` 路径，可分别试 `pipeline="null"` 和使用 `pipeline="basic"` 的两级流水。Gluon 显式流水可从减少缓冲级数开始验证。 |
| 大 tile 共享内存不足 | 核对每块的共享内存分配和 stage 数，先试缩小 `BK` 或减少 stage。当前 mcTriton 分支支持时，可另外对照 `scenario="reduceSmemUsage"`。 |
| 共享内存 Bank 冲突 | 按目标指令的事务划分，分别核对写入和读出的 lane 地址。可单独试列填充或 swizzle，复核地址分布、向量对齐和时延。[C600 Bank 分析](metax/metax-c600-fp16-gemm.md#gemm-a-tile-的-bank-conflict) |
| 部分写入（Partial Write）导致写带宽低 | 检查 64 字节边界和有效写入范围，优先合并相邻 lane 的写回，尽量写满对齐的 64 字节段。散列写入可检查经共享内存重排后合并写回的收益。 |
| L2 有效带宽低于预期 | 检查 2 的幂次步长是否使访问集中到部分 L2 切片。允许调整存储布局时，可单独试小幅 padding 并复测。 |
| Warp 归约 `lane_idx` 范围错误 | 完整 Wave64 的 lane 范围用 `thread_idx % warp_size`。算法明确分成两个独立半 Wave 时，再按 32 个 lane 计算组内索引。 |
