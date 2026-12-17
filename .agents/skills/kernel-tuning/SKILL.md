---
name: kernel-tuning
description: Systematic GPU kernel performance tuning loop using gk probe, check, bench, and dump-info. Use when optimizing a Gluon kernel for speed while preserving numerical correctness.
---

# Gluon Kernel 性能调优闭环

当实验涉及更换归约、布局、矩阵指令或异步搬运原语时，按目标从 [AGENTS.md 的 Gluon API 知识库](../../../AGENTS.md#gluon-api-知识库) 选读对应平台页与通用页。

## 标准调优流程

1. **摸底（会话开始跑一次）**
   - 在目标 Python 环境中运行 `gk probe`。记录设备名、软件版本、`arch`、`sm_count`、`warp_size` 与单块共享内存上限。MX 同时核对 Triton 真实编译目标。[环境配置](../../../README.md#11-配置环境)
   - `gk bench` 读取当前工作目录的 `.gluonkit/peaks.json`。开始前按设备与评测字段核对峰值，调优期间保持峰值配置不变。[峰值配置](../../../scripts/README.md)
   - 换设备、评测条件或计时口径后，使用对应设备的峰值并建立新基线。可用独立工作目录保存 `.gluonkit/`。选择 `--parent` 时，核对父记录的设备、评测和计时口径。
2. **建基线**
   - 先跑 `gk check <eval.py>`，通过后跑 `gk baseline <eval.py>` 测量 `ref()`，再用 `gk bench <eval.py> --note "baseline"` 测量初始算子。需要编译产物时运行 `gk dump-info <eval.py>`。
   - 首次在 MX 测速时，确认 `torch.profiler` 能采集并关联 `ref()` 和 `run()` 的设备 kernel 事件。核对 kernel 名、正耗时和 trace 中与评测相符的调用次数。每次调用可能发射多个 kernel，计时会累计这些 kernel 的时长。若需用目标 profiler 或独立设备计时，同时测量 `ref()` 与 `run()` 并单独记录该计时口径。
   - 记录基线 `history_id`、`kernel.name`、`kernel.avg`、`kernel.std`、`kernel.min`、`kernel.median`、`baseline.avg_ms`、`metrics.speedup` 和 `summary`。MX 的驻留块、占用率和受限因子是模型估算，结合目标编译器或 profiler 的资源信息判断。[CLI 契约](../../../AGENTS.md#cli-命令与输出契约)
   - `gk baseline` 已有同名文件时直接返回。`gk bench` 读取基线计算 `speedup`，读取时不校验设备、脚本路径或文件内容。不同评测任务使用不同名称。若同名任务需要刷新，先移走对应的 `.gluonkit/baseline/baseline_<name>.json`，再重跑 `gk baseline <eval.py>`。
   - `gk` 将 Triton 编译缓存固定写入 `.gluonkit/triton_cache`（沙盒可直接写入）；首次编译略慢，后续仅在算子源码或编译常量变化时重编（需要强制重编可传 `TRITON_ALWAYS_COMPILE=1`）。
3. **提假设并单点改动**
   - 每次只改一个明确变量（例如只改 tile size，或只改 pipeline stage 数），记录“改了什么、预期改善什么”。
4. **先校验后测速（不可跳过）**
   - 每次修改后都用同一条 `gk check <eval.py>` 验证约定的主用例，按原评测的容差与 `ref()` 比较。校验失败先修复或回退。
   - **按算子的输入约定决定是否补测。** 若 shape、dtype 和布局固定，主用例通过即可，无需另测奇数宽度。若算子承诺支持任意行宽，本轮又修改了尾块处理，就补测一个不能被 tile 宽度整除的行宽。若补测发现 bug，把能复现它的输入留作普通回归测试。
   - 按实际输入和本轮 tile 逐维判断边界。例如当 `K` 能被 `BK` 整除时，可省去对应 K 维尾块 mask，但流水线收尾仍要等待并消费最后已预取的 tile。调整 tile 后重新检查整除关系和访存对齐，对实际出现的尾块保留保护。
   - 再跑 `gk bench <eval.py> --note "<改动说明>" --parent <上次id>`。
5. **噪声判断与留存**
   - 结合 `gk bench` 返回的 `kernel.std`、`kernel.min`、`kernel.median` 判断波动显著性（例如对比均值差与 `kernel.std`，以及 `kernel.median` 与 `kernel.avg` 是否存在长尾离群）。
   - **判断阈值：单次改动提速小于 2%–3% 或未显著超出测量标准差 `kernel.std` 时不算确认收益**；若接近临界值，连续复测 2–3 次观察稳定性。
   - 确认明显更快 -> 保留当前版本（以此次 `history_id` 作为后续 `--parent`）；变慢或无效 -> 用 `gk restore <id>` 回退单轮算子实验，切下一个假设。
6. **按需诊断**
   - 性能未按预期提升时，先看 `gk bench` 返回的 `summary`（含 `limiting_factor`），需要检查中间表示/汇编时再跑 `gk dump-info <eval.py>`；需要看发射空隙或执行轨迹时跑 `gk bench <eval.py> --trace`。

## 瓶颈诊断与优化杠杆

| 观测现象（来自 `bench` / `dump-info` / 中间产物） | 根因定位 | 优先尝试的优化手段 |
|---|---|---|
| `n_spills > 0`（或后端产物出现 local/scratch 溢出） | 寄存器溢出到慢速局部存储 | 减小 `BM`/`BN`/`BK`、减少同时活跃变量或 stage 数、消除冗余 `convert_layout` |
| `blocks_per_sm` / `occupancy_pct` 低 | 结合 `summary.limiting_factor` 核对寄存器、共享内存、warp 数或驻留块上限。MX 若 `shared_bytes=null`，则 `allocated_shared_bytes=0` 也按数据缺失处理 | 用目标编译器或 profiler 核对资源瓶颈。寄存器受限可减少活跃变量或调整 `num_warps`，共享内存受限可减小 tile 或 `NUM_STAGES` |
| `shared_bytes` 接近设备单 block 上限 | 共享内存限制并发 block 或多级缓冲 | 收紧 `NUM_STAGES` 或调整 tile 形状，避免超出设备上限 |
| 中间 IR 中循环内存在多余 `convert_layout` | 寄存器布局不匹配触发隐藏 shared 中转或高开销指令 | 统一加载、计算、写回的 layout 链路，尽量把转换推到循环外（如 epilogue） |
| 多级预取在主循环每步等待全部传输完成 | 核对等待范围是否超出了当前 tile 的依赖 | Ampere 按异步拷贝组的提交顺序推导等待深度。MX 按所用搬运和同步接口核对槽位何时可读、何时可覆写，再从编译产物确认重叠。[Ampere 等待深度](../../../.knowledge/gluon-api/nvidia/nvidia-sm86.md#ampere-环形预取的等待深度) · [C600 等待条件](../../../.knowledge/gluon-api/metax/metax-c600-fp16-gemm.md#c600-环形预取的等待条件) |
| 访存吞吐低 / shared memory bank conflict | 检查向量宽度和 shared 读写布局 | 核对 `size_per_thread`、地址对齐和指令宽度。NVIDIA 可用离线估算比较 swizzle。MX 分开分析共享写入和读出的地址及事务，再用目标指令和实测核对。[NVIDIA Bank 示例](../../../.knowledge/gluon-api/nvidia/nvidia-sm86.md#gemm-a-tile-的-bank-conflict) · [C600 Bank 分析](../../../.knowledge/gluon-api/metax/metax-c600-fp16-gemm.md#gemm-a-tile-的-bank-conflict) |
| `metrics.tflops` 远低于基线且无 spill | Tile 过小、数据复用低或计算单元 wave 利用不均 | 增大 tile 并匹配 `warps_per_cta`；核对 grid 与设备计算单元数（`sm_count`）的 wave 匹配度 |

## 停止条件

- 达到目标性能（例如稳定超越基线 `metrics.speedup >= 1.0`），或核心杠杆（tile、multi-stage 流水、swizzle、warp 排布、epilogue）已探索充分且连续尝试无 >2–3% 净收益。
- 结束前务必确认 `eval_*.py` 未被改动且最终版本通过 `gk check`。
