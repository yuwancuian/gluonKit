# MetaX C600 上的 FP16 GEMM

计算 `C[M,N] = A[M,K] @ B[K,N]`。A、B、C 都是行主序连续 FP16 矩阵，累加器为 FP32。一个 CTA 计算 `64 × 64` 的输出块，沿 K 轴每次取 32 个元素。本设计要求 M、N、K 均为正整数，输入在当前设备上，线性元素偏移在有符号 32 位范围内。

本文给出参考设计、关键代码片段和验证方法。普通 Triton 路径用 `tl.dot` 让编译器选择矩阵指令。Gluon 路径显式控制 Wave64 布局和两个共享内存缓冲区，用 `gl.dot_fma` 验证数据流。设计参考 [MetaX 的 C600 构建目标 `xcore1500`][arch] 和 [FlagTree 的 Wave64 配置][driver]，尚待 C600 实机编译和测速。

[Gluon 通用核心功能][common] · [MetaX 专用扩展](metax-c600.md)

## 导入与布局

```python
import torch
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import (
    BlockedLayout, DotOperandLayout, SliceLayout, SwizzledSharedLayout,
)

cta_barrier = gl.barrier if hasattr(gl, "barrier") else gl.thread_barrier
```

上游 Triton 3.8.0 用 `gl.barrier()`，所查 FlagTree 版本用 [`gl.thread_barrier()`][bar]。这里仅使用 CTA 内同步。每个 Wave 有 64 个 Lane，`threads_per_warp` 两个分量的乘积为 64。每个 CTA 有 4 个 Wave，共 256 个线程。先核对实际设备和编译目标，再在仓库根目录检查布局。`gk layout` 需要选用 [`metax` 适配器][reg]。

```bash
python - <<'PY'
import torch, triton
with torch.cuda.device(0):
    print(torch.cuda.get_device_name(0))
    print(triton.__version__, triton.runtime.driver.active.get_current_target())
PY
gk layout "BlockedLayout([1,8],[16,4],[4,1],[1,0])" --shape 64,32 --hardware
gk layout "BlockedLayout([1,8],[8,8],[4,1],[1,0])" --shape 32,64 --hardware
gk layout "BlockedLayout([2,2],[8,8],[2,2],[1,0])" --shape 64,64 --hardware
```

| 数据 | 该示例的选择 |
|---|---|
| A 的加载布局 `LA` | `BlockedLayout([1,8], [16,4], [4,1], [1,0])`。每个 Lane 沿 K 连续取 8 个 FP16。一个 Wave 覆盖 `16 × 32`，4 个 Wave 沿 M 排列，覆盖 `64 × 32`。 |
| B 的加载布局 `LB` | `BlockedLayout([1,8], [8,8], [4,1], [1,0])`。每个 Lane 沿 N 连续取 8 个 FP16。一个 Wave 覆盖 `8 × 64`，4 个 Wave 沿 K 排列，覆盖 `32 × 64`。 |
| FP32 累加器与输出 `LC` | `BlockedLayout([2,2], [8,8], [2,2], [1,0])`。一轮覆盖 `32 × 32`，沿 M、N 各重复两次，从而覆盖 `64 × 64`。每个 Lane 持有 16 个 FP32 累加值。C 沿用 `LC` 写回。 |
| A、B 的乘数布局 | `DotOperandLayout(0, LC, 0)` 和 `DotOperandLayout(1, LC, 0)`。末项是 `k_width`，上游验证器对 [Blocked 父布局要求其为 0][width]。读取后先转 FP32，使乘数类型与 [FMA 累加类型][fma] 一致。 |
| 共享 tile | A 用 `SwizzledSharedLayout(8, PER_PHASE, 4, [1,0])`，B 用 `SwizzledSharedLayout(8, 1, 8, [1,0])`。只改变 A 的 `PER_PHASE`，分别取 1 和 2。双缓冲的 A、B 各占 `2 × 2048 × 2 B = 8192 B`，合计 16 KiB。编译器临时空间另计。 |

## 共享内存双缓冲与矩阵乘加

1. 用 `gl.program_id(0)` 和 `gl.program_id(1)` 选择输出块。A 的行、K 索引分别使用 `SliceLayout(1, LA)` 和 `SliceLayout(0, LA)`。B 的 K、列索引分别使用 `SliceLayout(1, LB)` 和 `SliceLayout(0, LB)`。
2. 用 `gl.allocate_shared_memory` 分配 `[2, BM, BK]` 和 `[2, BK, BN]`。`_fill` 通过 `gl.load(..., mask=..., other=0.0)` 加载 A、B，写入 `sa.index(t % 2)` 和 `sb.index(t % 2)`。K 尾块补零，避免越界项参与有效输出的累加。
3. 首块写入后执行 `cta_barrier()`。主循环把下一块写入另一槽，再读当前槽。每轮末尾所有线程都执行屏障，既保证下一块可读，也保证当前槽可以被后续写入复用。
4. 从共享内存按 `DotOperandLayout` 读出 A、B，执行 `gl.dot_fma`。最后用 `LC` 生成输出行列索引，将累加器转成 FP16 并带 mask 写回。若改用其他输出布局，需同时转换结果和输出索引。

下面是 Gluon 主循环片段。`_fill` 按输出块和 K tile 计算 A、B 的加载地址，用各自的边界 mask 补零，并将两块数据分别写入 `sa` 和 `sb` 的 `t % 2` 槽位。片段中的布局和缓冲尺寸采用上表的设置。

```python
acc = gl.full([BM, BN], 0.0, gl.float32, layout=LC)
tiles = gl.cdiv(K, BK)
_fill(A, B, sa, sb, rows, cols, ak, bk, 0, M, N, K, BK)
cta_barrier()
for t in range(tiles):
    if t + 1 < tiles:
        _fill(A, B, sa, sb, rows, cols, ak, bk, t + 1, M, N, K, BK)
    a = sa.index(t % 2).load(DotOperandLayout(0, LC, 0))
    b = sb.index(t % 2).load(DotOperandLayout(1, LC, 0))
    acc = gl.dot_fma(a.to(gl.float32), b.to(gl.float32), acc)
    cta_barrier()
```

**如何确认原生 MMA。** [FlagTree 的 dot 降级代码][macadot] 对 Blocked 结果调用 `convertFMADot`。符合条件的 `MACAMmaEncodingAttr` 才进入 `convertMMAMACA`。检查普通 Triton 版的 TTGIR 累加器布局，在 LLIR 中找 [`llvm.mxc.mma.f32.16x16x16f16`][mma]，再从最终目标指令确认 FP16 MMA。单独出现 `tt.dot` 只能证明表达了矩阵乘法。

**如何确认异步搬运。** 本例 Gluon 代码显式分配两个槽，使用普通加载和共享写入，实际重叠程度需看编译结果。[mcTriton 的 `pipeline="cpasync"`][tr] 是循环内 `tl.dot` 的调优选项。所查 [FlagTree 后端][pipe] 分开处理普通 Triton 与 Gluon。比较 `basic` 和 `cpasync` 时，先核实当前分支支持的参数写法，再检查从全局内存到共享内存的目标指令及等待位置。每个 Lane 的 8 个 FP16 共 16 B，尾块 mask、基地址和行步长都可能使实际搬运宽度变小。

## 校验与对照实验

1. 用普通 Triton 的 `tl.dot` 作为原生矩阵指令的候选对照。为 Gluon 路径比较 A 的 `per_phase=1` 和 `per_phase=2`，固定 B 的布局、tile 大小和输入。
2. 用 CPU FP32 矩阵乘法转 FP16 作数值参考。建议覆盖 `K = 1、32、33、95、128、129`，检查单块、跨块、奇偶轮换和尾块。再选部分 `M` 或 `N` 不能被 64 整除的形状，校验读写边界。
3. 先为目标实现准备同目录配对的评测脚本，运行 `gk check`，再用 `gk dump-info` 查看实际产物。对照测试可选 `M=1024、N=1024、K=512` 和同设备的 `torch.matmul`，按同一计时口径建立基线后测速。原生 MMA 通过目标产物确认，`compute_mode="fp16"` 只选择 Roofline 的峰值档位。

## C600 环形预取的等待条件

设 `T = cdiv(K, 32)`，第 `t` 个 K tile 使用槽 `t % 2`。以 `K=95` 为例，共有 3 个 tile。最后一块只有 31 个有效的 K 元素。

| 阶段 | 本轮写入 | 本轮读取 | 屏障后的状态 |
|---|---|---|---|
| 预取 | tile 0 → 槽 0 | 无 | 槽 0 可读 |
| `t=0` | tile 1 → 槽 1 | 槽 0 → tile 0 | 槽 1 可读，槽 0 可复用 |
| `t=1` | tile 2 → 槽 0，尾部补零 | 槽 1 → tile 1 | 槽 0 可读，槽 1 可复用 |
| `t=2` | 无 | 槽 0 → tile 2 | 全部有效 tile 已累加 |

`T=1` 时只预取 tile 0，主循环跳过新块写入，直接读取槽 0。最后一轮的屏障便于保持代码一致，可在确认所有共享访问已经结束后单独测试去除它的收益。

若项目分支提供 MX 异步搬运绑定，可按 [MXMACA 内建函数指南第 3.1.4、3.1.10 节][builtin] 核对依赖。下表是 **MACA C++ 接口**，不能直接写入 Gluon kernel。

| 全局内存到共享内存 | 单次搬运 | 配对等待 |
|---|---:|---|
| `__builtin_mxc_ldg_b32_bsm` | 4 B | `__builtin_mxc_barrier_and_wait1(scope, flag)` |
| `__builtin_mxc_ldg_b64_bsm` | 8 B | `__builtin_mxc_barrier_and_wait2(scope, flag)` |
| `__builtin_mxc_ldg_b128_bsm` | 16 B | `__builtin_mxc_barrier_and_wait4(scope, flag)` |

搬运返回的 `flag` 标识对应操作的依赖。`wait4` 中的 4 对应 4 个 32 位字。消费一个 tile 前需要覆盖 A、B 的全部搬运依赖。`scope=0` 仅提供内存栅栏，跨 Wave 共享时需满足 `scope=1` 的线程块同步语义。若显式启用 `is_async=true`，还须遵循该接口的 `arrive` 同步要求。不能由两个缓冲槽直接推导出等待计数为 1。

## GEMM A tile 的 bank conflict

写入端用 `LA`，读出端用 `DotOperandLayout(0, LC, 0)`。当前 [MetaX 适配器][banktool] 使用 NVIDIA 的离线冲突计算器。C600 的地址分布按 [FlagGems 的 C 系列参考模型][banks] 估算，假定 32 个 bank、每个 bank 宽 4 B，并以 tile 基址所在 bank 为 0。

A 为 `64 × 32` FP16，每行 64 B。设 `p = per_phase`，由 [SwizzledSharedLayout 的异或规则][swizzle] 得到以下映射。

```python
phase = (r // p) % 4
physical_k = k ^ (8 * phase)
byte_offset = 2 * (32 * r + physical_k)
bank = (byte_offset // 4) % 32
```

写入样本取第一个 Wave 的 Lane 0–7，它们覆盖 A 的前两行，每个 Lane 写入 8 个 FP16。读取样本固定 `k=0`，取前 8 行，观察同列元素的分布。将这些坐标代入上面的公式即可离线复算表中地址。

| A tile 访问样本 | `per_phase=1` | `per_phase=2` |
|---|---|---|
| 写入时 Lane 0–7 的起始 bank | `0, 4, 8, 12, 20, 16, 28, 24` | `0, 4, 8, 12, 16, 20, 24, 28` |
| 上述 8 个 Lane 完整写入覆盖的 bank 数 | 32 | 32 |
| 读取 `A[0:8, 0]` 的 bank 编号 | `0, 20, 8, 28, 0, 20, 8, 28` | `0, 16, 4, 20, 8, 24, 12, 28` |
| 同列 8 个地址覆盖的 bank 数 | 4 | 8 |

`per_phase=2` 让这组同列地址分布得更分散。实际读取中，哪些 Lane 同时访问哪些元素，取决于读出布局和目标指令的事务划分。比较两个 `per_phase` 方案时，先核对共享写入、共享读取、寄存器和溢出，再用同一输入重复计时。切换到原生 MMA 后，须按新的操作数布局重新检查读出路径。

[编译与运行排错][trouble] · [FlagTree MetaX 编译阶段][stages] · [沐曦 MXMACA 内建函数指南][builtin]

[arch]: https://github.com/MetaX-MACA/flashattn/blob/8f279843ce18cb5c1c9e695267e28060d0b6273c/CMakeLists.txt#L36-L47
[driver]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/driver.py#L551-L556
[stages]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/compiler.py#L568-L578
[width]: https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/IR/Dialect.cpp#L2917-L2923
[macadot]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/plugin/lib/TritonMETAXGPUToLLVM/DotOpToLLVM.cpp#L36-L48
[mma]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/plugin/lib/TritonMETAXGPUToLLVM/DotOpToLLVM/MMAMACA.cpp#L28-L50
[builtin]: https://developer.metax-tech.com/api/client/document/preview/1395/split_files/%E6%8E%A5%E5%8F%A3%E4%BB%8B%E7%BB%8D.html
[tr]: https://developer.metax-tech.com/api/client/document/preview/551/C500_mcTritonUserGuide_CN.html
[pipe]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/compiler.py#L336-L445
[reg]: ../../../src/gluonkit/backends/registry.py
[bar]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/python/triton/experimental/gluon/language/_core.py#L556-L561
[common]: ../gluon-api-common.md
[trouble]: ../troubleshooting.md
[fma]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/lib/Conversion/TritonGPUToLLVM/DotOpToLLVM/FMA.cpp#L42-L59
[banktool]: ../../../src/gluonkit/backends/metax/backend.py#L79
[banks]: https://flagos-ai.github.io/FlagGems/zh-cn/optimization/metax/
[swizzle]: https://github.com/triton-lang/triton/blob/v3.8.0/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td#L30-L91
