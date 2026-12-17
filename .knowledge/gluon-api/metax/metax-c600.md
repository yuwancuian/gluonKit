# B. MetaX 专用扩展（MXC600）

沐曦曦云 C600 采用 [XCORE 1.5 架构][xcore]，支持 FP8 矩阵运算和张量转置指令。在 [MetaX FlashAttention 的构建配置][arch] 中，C600 对应 `xcore1500`。设备端通过 `from triton.experimental.gluon import language as gl` 使用 Gluon 接口。以 [FlagTree 的 MetaX 后端][driver] 为例，运行时目标为 `maca`，每个 Wave 有 64 个 Lane。GluonKit 用 `metax` 选择工具适配器，编译目标由 Triton 运行时决定。

下表对照上游 [Triton 3.8.0][gl]、[FlagTree `c6dac32`][fl] 与沐曦 [MXMACA 内建函数指南][builtin] 整理。已查的 Gluon 导出表中未见 C600 专用 Python 子模块、MMA 布局类或主机端 TMA 描述符。`gl.` 表示 Gluon 接口，`tl.` 表示 `triton.language` 接口，`__builtin_mxc_*` 表示 MACA C++ 内建函数。项目所用 mcTriton 分支尚未在 C600 实机核验，实际指令取决于目标架构、编译器版本、dtype 与 layout 组合。

## 专用类型、布局与主机描述符

| 类别 | 模块与符号 | 说明与约束 |
|---|---|---|
| Wave64 分布式布局 | `gl.BlockedLayout`、`gl.SliceLayout`、`gl.DistributedLinearLayout` | 在 Wave64 目标上，`threads_per_warp` 各维乘积为 64，`warps_per_cta` 各维乘积与 `num_warps` 一致。例如 `gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])` 每个 Wave 覆盖 4 行 × 64 列，4 个 Wave 沿行方向排列。 |
| 矩阵操作数与累加器 | `gl.DotOperandLayout`、`gl.BlockedLayout`，后端内部的 `MACAMmaEncodingAttr` | [通用 FMA][dot] 用 Blocked 累加器，A/B 的 `operand_index` 分别为 0/1，`parent` 与累加器布局相同，[`k_width=0`][width]。原生 MMA 的布局由后端识别，`MACAMmaEncodingAttr` 是编译器内部属性。 |
| 共享内存布局 | `gl.SwizzledSharedLayout`、`gl.PaddedSharedLayout`、`gl.SharedLinearLayout` | 分别表达地址重排、填充和显式线性映射。按写入与读出两侧的实际访问顺序选择，分别检查布局转换、共享内存用量和目标指令。 |
| 设备端共享内存描述符 | `gl.shared_memory_descriptor`、`gl.shared_memory_descriptor_type`，由 `gl.allocate_shared_memory` 创建描述符 | 双缓冲可用 `[2, BM, BK]` 分配 A，`[2, BK, BN]` 分配 B。`.index(stage)` 选取缓冲区，`.slice(...)` 选取子区间，`.store(value)` 写入，`.load(layout)` 按指定布局读出。选取缓冲区本身不触发搬运。 |
| 主机端参数与描述符 | 张量指针、`shape`、`stride`、`gl.constexpr` 布局参数 | 基线沿用[沐曦 C500 Gluon 示例][demo]的指针传参方式，在 kernel 中计算偏移与 mask，线程布局按 C600 重新选取。若项目分支提供专用描述符，需按其构造函数确认对齐、步长单位和支持的 dtype。 |

## 专用操作与辅助接口

| 功能域 | 模块与入口 | 使用时需要理解的约束 |
|---|---|---|
| 矩阵乘加与指令选择 | Gluon 的 `gl.dot_fma`，普通 Triton 的 `tl.dot`，MACA 的 `__builtin_mxc_mma_16x16x16f16`、`__builtin_mxc_mma_16x16x16bf16` | FP16/BF16 输入、FP32 累加。[FlagTree 的 dot 降级][macadot]对 Blocked 结果调用 `convertFMADot`。K 不为 1、结果为 MACA MMA 布局且通过 `supportMMA` 才调用 `convertMMAMACA`。FP16 路径可在 LLIR 中查 `llvm.mxc.mma.f32.16x16x16f16`。 |
| C600 低精度矩阵乘加 | MACA 的 `__builtin_mxc_mma_16x16x32i8`，FlagTree 的 `mma_16x16x32f8`、`mma_16x16x32bf8` | 内建函数指南第 3.6 节将 INT8 的 K=32 版本限定为 `xcore1500` 及以上，累加类型为 INT32。FlagTree 对[同格式 FP8 输入][types]分别把 E4M3FN、E5M2 映射到 [`f8`、`bf8` 路径][mma]，累加类型为 FP32。表中的 `mma_*` 名称用于查后端源码。 |
| 全局内存到共享内存 | MACA 的 `__builtin_mxc_ldg_b32_bsm`、`__builtin_mxc_ldg_b64_bsm`、`__builtin_mxc_ldg_b128_bsm` | 分别搬运 4、8、16 B。数据写到共享内存，返回值是用于建立等待依赖的标志。`is_async=true` 时需显式管理完成条件。通用 Gluon 可用 `gl.load` 与描述符 `.store` 表达同步路径。 |
| 局部等待与跨 Wave 同步 | MACA 的 `__builtin_mxc_barrier_and_wait1`、`__builtin_mxc_barrier_and_wait2`、`__builtin_mxc_barrier_and_wait4` | 分别接收 32、64、128 位搬运返回的标志。`scope=0` 只提供内存栅栏，适用于没有跨 Wave 共享的情况。跨 Wave 消费使用 `scope=1`，同时提供线程块屏障。复用缓冲区前还要保证上一轮读取完成。 |
| 队列等待与线程块屏障 | MACA 的 `__builtin_mxc_arrive`、`__builtin_mxc_arrive_gvmcnt`、`__builtin_mxc_arrive_bsmcnt`、`__builtin_mxc_barrier_ex` | `gvmcnt` 与 `bsmcnt` 分别限制全局和共享内存队列中允许剩余的未完成操作数。`barrier_ex(1)` 提供指令屏障与共享内存栅栏，`barrier_ex(2)` 仅提供指令屏障。队列计数不能按异步拷贝组数解释。 |
| 共享内存转置读取 | MACA 的 `__builtin_mxc_load_shared_trans_4x16`、`__builtin_mxc_load_shared_trans_8x16`，以及 `_i64`、`_v4i16` 或 `_v8i8` 变体 | 要求 `xcore1500` 及以上。[沐曦 FlashAttention][copy] 使用 `4x16_i64` 变体。检查原始共享布局、读取后的 Lane 分配与 MMA 操作数是否匹配。`gl.permute` 只表达维度置换，是否生成转置读取需查目标代码。 |
| 打包运算与类型转换 | MACA 的 `__builtin_mxc_pk_add_f32`、`__builtin_mxc_pk_mul_f32`、`__builtin_mxc_pk_fma_f32`、`__builtin_mxc_pk_fma_bf16`、`__builtin_mxc_cvt_f32totf32` | 前三项处理成对的 FP32 值，后两项要求 `xcore1500` 及以上。从普通逐元素表达式开始，检查编译器是否将两路独立计算打包。TF32 转换会改变输入精度，需单独校验误差。 |
| 流水线与编译选项 | [mcTriton 的 `triton.Config`][tr]，`pipeline`、`scenario`、`num_stages` | 对循环内 `tl.dot`，`basic` 使用基础多缓冲，`cpasync` 尝试直接搬入共享内存。`scenario` 可按需测试 `roll`、`unroll`、`unprefetch`、`fullstage`、`storeCoalesce`。[FlagTree 的 Gluon 入口][pipe]跳过普通 Triton 的 `make_ttgir`，需单独确认这些选项对 Gluon 的效果。 |
| Wave 内交换与归约 | Gluon 的 `gl.max`、`gl.sum`、`gl.reduce`，MACA 的 `__builtin_mxc_mov_shfl`、`__builtin_mxc_bsm_bpermute`、`__builtin_mxc_readfirstlane` | 当一行只由一个 Wave 处理时，可在该 Wave 内完成行归约。多个 Wave 处理同一行时，需要合并各自的局部结果。检查编译产物中的交换、共享读写与屏障。 |

## 全局访存缓存提示与 C600 Softmax 对照实验

`gl.load(..., cache_modifier=".cg")` 与 `gl.store(..., cache_modifier=".cs")` 在 C600 上的缓存行为尚未确认。所查 [FlagTree 访存降级代码][ldst] 在写回处仍保留缓存策略待实现的注释。即使前端接受参数，也要检查目标代码是否改变，不能据此推断绕过 L1 或流式写回。

该后端按指针连续性和元素位宽选择向量宽度，上限为 128 位，mask 对齐还会限制宽度。FP16 每个元素 2 B，每线程连续 8 个元素正好为 16 B。测试时应同时检查输入、输出基址及行步长，避免因切片偏移失去对齐。

以下为 **C600 待测方案**。输入和输出均为连续 `4096 × 4096` FP16 矩阵，按行计算 Softmax，最大值、指数和求和采用 FP32。基线每个 CTA 使用 4 个 Wave 处理一行，列布局为 `gl.BlockedLayout([1], [64], [4], [0])`。各变体均从基线独立修改，保持输入、计时方式和编译环境一致。

| 改动 | 编译证据与核对项 | 均值（µs） |
|---|---|---:|
| 默认版 | 核对 4096 个 CTA、每 CTA 256 个线程，记录读写宽度、归约屏障、寄存器和共享内存用量 | 待测 |
| 读取使用 `.cg` | 仅改变 `gl.load`。记录编译器是否接受该参数，对比 LLIR、目标加载指令与缓存策略位 | 待测 |
| 写回使用 `.cs` | 仅改变 `gl.store`。对比目标写回指令及缓存策略位，若被拒绝则记录编译错误 | 待测 |
| 每线程连续元素从 1 增至 8 | 列布局改为 `gl.BlockedLayout([8], [64], [4], [0])`。检查 16 B 对齐及最终读写宽度，统计是否发生拆分 | 待测 |
| 每个 CTA 处理 4 行，每个 Wave 独立归约一行 | 使用 `gl.BlockedLayout([1, 1], [1, 64], [4, 1], [1, 0])`，网格改为 1024 个 CTA。每个 Lane 平均处理 64 个元素，基线为 16 个。对比跨 Wave 屏障、寄存器占用和溢出 | 待测 |

先用 `torch.softmax(x.float(), dim=-1).half()` 校验输出。C600 同卡对照采用独立的设备事件计时方案。建议每版预热 20 次，再分 5 轮各采样 100 次，排除编译与主机数据传输，固定并记录缓存策略，报告每轮均值与轮间波动。仅比较通过校验的版本。若要直接对照仓库的 sm86 延迟，先统一设备计时口径、采样次数和 L2 处理方式。当前 C600 各变体均待实测。[sm86 Softmax 计时记录](../../../bench-Nvidia3050/softMax/README.md)

使用 `gk dump-info` 前核对 [GluonKit 后端选择][reg]，在 MX 工作副本中选择 `metax`。[MetaX 适配器][dump] 尝试导出 `ttgir`、`llir`、`maca`。[所查 FlagTree 版本的 Gluon 编译阶段][stages] 为 `ttgir → mlir → llir → mcfatbin`。缺少 `.maca` 时，先查看编译结果的 `kernel.asm.keys()`，再对实际二进制做反汇编。[换目标时的通用验证步骤][verify]

## 复导出、兼容别名与设备数学库

- **模块与复导出**　上游 Triton 3.8.0 与所查 FlagTree 版本均从 `gl` 顶层导出常用布局和共享内存接口。`xcore1500` 是构建目标，`maca` 是该后端的运行时标识。项目分支若新增架构模块，以其 `__init__.py` 和实际导出符号为准。
- **同步接口的版本差异**　上游 Triton 3.8.0 用 `gl.barrier(cluster=False)` 做线程块同步，所查 FlagTree 版本提供 [`gl.thread_barrier()`][bar]。二者在这里都用于 CTA 内同步。未核实 C600 上的跨 CTA cluster 语义。
- **MACA 设备数学库**　常用运算可直接调用 `gl.exp`、`gl.exp2`、`gl.log`、`gl.rsqrt`。查询特殊函数时使用 `gl.extra.libdevice`。FlagTree 的 [Python 模块映射][map] 复用 `triton.language.extra.cuda.libdevice`，编译器默认配置的[设备库][math]包含 `maca_mathlib.bc` 与 `ext_maca_mathlib.bc`。具体函数支持需结合签名、链接结果和数值误差判断。

在项目根目录使用 C600 目标环境中的 `python` 和 `gk`，先核对设备名、编译目标与 Wave 宽度，再查询导出符号。

```bash
python - <<'PY'
import triton
import torch
print(triton.__version__, triton.__file__)
print(torch.cuda.get_device_name())
print(triton.runtime.driver.active.get_current_target())
PY
gk api list gluon
gk api list gl
gk api show --full BlockedLayout DotOperandLayout dot_fma
gk api show --full load store
gk api list triton.language.extra.libdevice
```

C600 上的 FP16 GEMM 可先用 `tl.dot` 建立原生矩阵指令的对照，再用 `gl.dot_fma` 验证索引、尾块 mask 和布局。检查 TTGIR 的累加器编码、LLIR 的 `llvm.mxc.mma.*` 以及最终目标指令，确认矩阵计算路径后再比较共享内存转置读取与双缓冲的收益。[通用核心功能][common] · [排错表][trouble]

使用在线参考时，分别核对目标服务器上的 mcTriton 版本与 MXMACA SDK 版本。[MXMACA 内建函数指南][builtin] · [mcTriton 功能与配置][tr] · [FlagTree MetaX 编译后端][stages] · [上游 Gluon 导出表][gl]

[arch]: https://github.com/MetaX-MACA/flashattn/blob/8f279843ce18cb5c1c9e695267e28060d0b6273c/CMakeLists.txt#L36-L47
[driver]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/driver.py#L551-L556
[stages]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/compiler.py#L568-L578
[gl]: https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/experimental/gluon/language/__init__.py
[fl]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/python/triton/experimental/gluon/language/__init__.py
[dot]: https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/experimental/gluon/language/_core.py#L748-L767
[width]: https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/IR/Dialect.cpp#L2917-L2923
[macadot]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/plugin/lib/TritonMETAXGPUToLLVM/DotOpToLLVM.cpp#L36-L48
[mma]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/plugin/lib/TritonMETAXGPUToLLVM/DotOpToLLVM/MMAMACA.cpp#L28-L50
[types]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/plugin/lib/TritonMETAXGPUToLLVM/DotOpToLLVM/MMAMACA.cpp#L129-L159
[builtin]: https://developer.metax-tech.com/api/client/document/preview/1395/split_files/%E6%8E%A5%E5%8F%A3%E4%BB%8B%E7%BB%8D.html
[tr]: https://developer.metax-tech.com/api/client/document/preview/551/C500_mcTritonUserGuide_CN.html
[pipe]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/compiler.py#L336-L445
[ldst]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/plugin/lib/TritonMETAXGPUToLLVM/LoadStoreOpToLLVM.cpp
[dump]: ../../../src/gluonkit/backends/metax/backend.py#L89
[reg]: ../../../src/gluonkit/backends/registry.py
[math]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/compiler.py#L230-L248
[map]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/third_party/metax/backend/compiler.py#L301-L305
[bar]: https://github.com/flagos-ai/FlagTree/blob/c6dac326cb4955ef4f5e5ed6065aa5cca2ea23c0/python/triton/experimental/gluon/language/_core.py#L556-L561
[common]: ../gluon-api-common.md
[trouble]: ../troubleshooting.md
[copy]: https://github.com/MetaX-MACA/flashattn/blob/8f279843ce18cb5c1c9e695267e28060d0b6273c/csrc/mctlass/include/cute/arch/copy_sm80.hpp#L201-L213
[demo]: https://github.com/MetaX-MACA/mcoplib/blob/39511c53f37e309128284b5fd0097cbe3ee721de/mcoplib/triton_dequantize_k_cache_gluon.py
[verify]: ../gluon-api-common.md#换目标时验证访存与归约
[xcore]: https://static.cninfo.com.cn/finalpage/2025-12-11/1224867078.PDF#page=141
