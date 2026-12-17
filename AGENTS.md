# GluonKit Agent 指南

使用 `gk` CLI 开发并调优与评测脚本 `eval_<name>.py` 同目录配对的 Gluon GPU kernel `<name>.py`，在保证数值正确的前提下提升性能。

> 命令规则以本文件与当前环境的 `gk --help` 为准。目录结构与模块职责见 [README.md](README.md)。

## 一些高性能算子实现

仓库根目录下的 `bench-*/` 是维护者的历史开发记录，里面有一些算子的高性能实现，必要时可以参考。

## Gluon API 知识库

Gluon 是 Triton 的底层 GPU 编程接口。每个 program 处理一个 tile，layout 描述元素在线程和寄存器上的分布。本仓库按 Triton 3.8.0 整理了两类资料，按当前任务选读即可。[上游 API 参考](https://triton-lang.org/main/gluon/api/index.html)

- **A. 通用核心功能**。写计算、归约、布局、访存、同步或编译启动逻辑时，读[通用核心功能与逐行求和示例](.knowledge/gluon-api/gluon-api-common.md)。
- **B. 平台扩展**。使用硬件专有能力时，到 `.knowledge/gluon-api/<平台>/` 查。NVIDIA 的资料在 [.knowledge/gluon-api/nvidia/](.knowledge/gluon-api/nvidia/)，从[NVIDIA 专用扩展](.knowledge/gluon-api/nvidia/nvidia.md)或 [sm86 FP16 GEMM 实例](.knowledge/gluon-api/nvidia/nvidia-sm86.md)进入。- **MetaX MXC600**。目标设备为沐曦 C600 时，先阅读 [MetaX 专用扩展](.knowledge/gluon-api/metax/metax-c600.md)。涉及矩阵乘法、共享内存、流水线及 Bank Conflict 时，参考 [C600 FP16 GEMM](.knowledge/gluon-api/metax/metax-c600-fp16-gemm.md)。接入新平台时，在同级创建该平台目录并从这里链接。

遇到编译或运行错误时，按错误消息查[排错表](.knowledge/gluon-api/troubleshooting.md)。未收录的原语或版本差异，先在目标环境用 `gk api list gl` 和 `gk api show --full <symbol>` 核对定义，再用目标设备校验 dtype 和 layout 组合。

## Skills

有独立触发场景和操作步骤的任务放在 `.agents/skills/`，`.claude/skills` 指向同一目录。新增 API、平台差异和报错案例时，更新知识库里对应的参考页。

- 编写、修改 Gluon kernel 或排查编译错误时，使用 [gluon-api](.agents/skills/gluon-api/SKILL.md) 选择参考页并核实接口。
- 做性能实验、比较结果或回退版本时，使用 [kernel-tuning](.agents/skills/kernel-tuning/SKILL.md)。

## 环境与后端注册

- 在目标 Python 环境中运行 `gk`。使用项目虚拟环境时可直接调用 `.venv/bin/gk`。
- 通过注册表的 `DEFAULT_BACKEND` 选择工具适配器，仓库默认 `nvidia`，MX 工作副本选择 `metax`。GPU 命令使用 PyTorch 的 `cuda:0`。真实编译目标由 Triton 驱动决定，按 README 核对设备名和 `get_current_target()`。[后端注册表](src/gluonkit/backends/registry.py) · [环境配置](README.md#11-配置环境)
- `gk` 将 `TRITON_CACHE_DIR` 固定设为当前目录下的 `.gluonkit/triton_cache`。
- 若沙箱限制设备或驱动访问，按运行环境的权限使用 `nvidia-smi` 或 `mx-smi` 核对设备，并在实际 GPU 环境中获取 `gk probe` 或 PyTorch 设备属性。

## CLI 命令与输出契约

除 `gk api` 输出纯文本外，所有命令固定向 `stdout` 输出单行 JSON：`{"result": "success" | "failed", "info": ...}`（失败时 `info` 包含完整 traceback 与捕获的输出）。

| 命令 | 用途 | 关键返回（`info`） |
|---|---|---|
| `gk probe` | 查询设备属性和软件版本。MX 的 `platform` 由适配器给出，`arch` 可能为 `unknown`，`sm_count` 是计算单元数量，`smem_per_block_optin` 是适配器返回的单块共享内存上限 | `device_name`, `platform`, `arch`, `compiler_version`, `torch_version`, `warp_size`, `sm_count`, `smem_per_block_optin`, `vram_bytes` |
| `gk layout "<expr>" --shape 64,64 [--hardware]` | 离线查看 `BlockedLayout` 和 `SliceLayout` 的元素映射。按适配器宽度校验 `threads_per_warp` 乘积，支持各维为正的 2 的幂的 shape，`cga_layout` 须为空 | 格式化映射文本 |
| `gk bank-conflicts --register-layout "<expr>" --shared-layout "<expr>" --shape 64,32 --dtype float16` | 离线估算 `SwizzledSharedLayout` 的 Bank 冲突。MX 适配器复用 NVIDIA 分析，模块未设置 MX 目标属性。MX 调优见 [C600 Bank 地址分析](.knowledge/gluon-api/metax/metax-c600-fp16-gemm.md#gemm-a-tile-的-bank-conflict) | `bank_conflicts_count` 是当前分析模型下每个 wavefront 的额外访问次数，`0` 表示模型未算出额外访问。MX 实际冲突需按目标指令和事务核对 |
| `gk check <eval.py>` | 触发 JIT 编译并校验与 `ref()` 数值一致（默认 `atol=rtol=1e-2`） | `passed`, `atol`, `rtol`, `max_abs_err`, `max_rel_err` |
| `gk baseline <eval.py>` | 测量 `ref()` 并存入 `.gluonkit/baseline/baseline_<name>.json`。按评测文件名 `<name>` 索引，已存在时直接返回，不校验设备、路径或文件内容 | `file`, `device_key`, `measured_at`, `baseline` |
| `gk bench <eval.py> [--note "..."] [--parent <id>] [--trace]` | 按与 `baseline` 相同的计时口径测量 `run()`，读取已存基线计算 `speedup` 并记录实验 | `history_id`, `trace_path`, `kernel`, `metrics`, `baseline`, `peaks`, `summary` |
| `gk api list [module]` / `gk api show [-m module] [--full] <symbol>...` | 离线查询本机 `triton.experimental.gluon` 的真实 API（无需 GPU）。**例外：输出纯文本，不是 JSON 信封**；`--full` 输出完整 docstring 与源码文件行号 | 纯文本 |
| `gk dump-info <eval.py>` | 运行一次，导出后端产物到 `.gluonkit/dump_info/<eval名>/<kernel名>/<hash>/` | 按 kernel 名组织的 `artifacts` 和 `summary`。编译器未提供对应产物时，该路径为 `null` |
| `gk history [<kernel_or_eval>] [--limit N]` | 查看已记录的 `bench` 实验摘要与资源占用。`.gluonkit/history.jsonl` 是 `gk bench` 生成的原始实验记录，可直接读取 | `total`, `records`（`id`, `parent_id`, `trace_path`, `note`, `avg_ms`, `median_ms`, `min_ms`, `p95_ms`, `std_ms`, `delta_vs_parent_pct`, `speedup`, `tflops`, `gbps`, `roofline`, `bound_by`, `roofline_model`, `summary`） |
| `gk restore <id>` | 按历史快照恢复对应的 `kernel` 文件（支持唯一 ID 前缀） | `id`, `kernel_path`, `kernel_source_hash`, `previous_hash`, `changed` |

选择 `metax` 后可用以下命令查看 Wave64 布局。实际 kernel 的布局与启动配置仍需在目标上编译校验。

```bash
gk layout 'BlockedLayout([1,8],[16,4],[4,1],[1,0])' --shape 64,32 --hardware
```

**计时与基线。** `baseline` 和 `bench` 固定预热 10 次、采样 100 次。每次采样前写缓冲区以尝试驱逐 L2（`flush_l2=true`），该操作排除在 kernel 计时之外。每次调用的耗时为归属该调用的设备 kernel 时长之和。MX 复用 `torch.profiler` 的 CUDA activity 与事件关联逻辑，首次测速须核对 `ref()` 和 `run()` 的事件、kernel 名、调用次数和正耗时。使用其他计时工具时，按其自身口径记录结果。[首次计时检查](.agents/skills/kernel-tuning/SKILL.md#标准调优流程)

不同任务使用不同评测文件名。更换评测、设备或计时口径时，用对应设备的峰值并新建基线。可使用独立工作目录保存 `.gluonkit/`，也可先移走对应的旧基线再测。`--parent` 关联同设备、同评测、同计时口径的历史记录。

**产物与资源。** NVIDIA 尝试导出 `ttgir`、`llir`、`ptx`，MX 尝试导出 `ttgir`、`llir`、`maca`。遇到缺项时可核对 `kernel.asm.keys()`。`summary` 包含 `n_regs`、`n_spills`、`n_max_threads`、`shared_bytes`、`allocated_shared_bytes`、`num_warps`、`blocks_per_sm`、`occupancy_pct` 和 `limiting_factor`。在 MX 上，后面三个字段是基于固定资源参数的模型估算，`blocks_per_sm` 表示每计算单元的估计驻留块数。若 `shared_bytes` 为 `null`，即使 `allocated_shared_bytes` 为 `0` 也应按数据缺失处理。

**测速字段。** `kernel` 包含 `name` 和毫秒计的 `avg`、`median`、`min`、`p95`、`std`。`metrics` 包含 `speedup`、`tflops`、`gbps`、`roofline`、`bound_by` 和 `roofline_model`。`roofline` 是相对所选理论峰值的百分比，数据不足时为 `null`，工作集命中 L2 时可能超过 100%。`bound_by` 为 `compute`、`memory` 或 `null`，`roofline_model` 为 `dual_roofline`、`memory_only`、`compute_only` 或 `null`。

`peaks` 是本次从 `.gluonkit/peaks.json` 选用的理论峰值（`{"tflops": ..., "gbps": ...}`）。NVIDIA 可用 `python scripts/init_peaks.py` 生成配置，MX 按实际设备和评测字段手动填写。[峰值配置说明](scripts/README.md)

## 评测脚本契约（`eval_<name>.py`）

评测脚本须与待测算子 `<name>.py` 同目录配对、实际导入 `<name>.py`，并定义 `prepare(device)` 返回任务字典（不同评测任务的 `<name>` 须保持唯一，避免共用同一 `.gluonkit/baseline/baseline_<name>.json`；字段逻辑见 [checker.py](src/gluonkit/core/checker.py)、[roofline.py](src/gluonkit/core/roofline.py) 与 [examples/gemm/eval_gemm.py](examples/gemm/eval_gemm.py)）：

| 字段 | 是否必填 | 作用与写法建议 |
|---|---|---|
| `"run"` | **必填** | 无参 `lambda`（如 `lambda: gemm(a, b)`）。会在 `check` / `dump-info` / `bench` 里被反复调用，里面只放算子调用，不要放构造数据、`.to(device)` 等操作，也不要原地修改输入张量。 |
| `"ref"` | `check` / `baseline` 必填 | 无参 `lambda`（如 `lambda: torch.matmul(a, b)`），作为数值真值和 `speedup` 基准。返回值结构、shape、dtype 需与 `run()` 一致。 |
| `"atol"` / `"rtol"` | 可选（默认 `1e-2`） | 传给 `torch.testing.assert_close` 的绝对/相对误差容限（见 `check_task`）。`fp32` 算子可收紧到如 `1e-5`，低精度或大归约按需调整。 |
| `"flops"` | 可选 | 算子的理论浮点运算次数（如 GEMM 为 `2 * M * N * K`，乘加各算 1 次）。 |
| `"compute_mode"` | 写了 `flops` 时必填 | 决定去 `.gluonkit/peaks.json` 查哪一档算力峰值，预置：`"fp16"`、`"bf16"`、`"tf32"`、`"fp32"`。 |
| `"bytes_moved"` | 可选 | 理论最小全局显存读写字节数（读入输入 + 写出输出，元素个数 × 单元素字节数，例如 `float16` 乘 `2`、`float32` 乘 `4`）。纯访存算子可只填此项，走 `memory_only` 模型。 |

## 硬规则

1. **禁止篡改评测条件**：调优期间只修改算子文件（如 `examples/gemm/gemm.py`），禁止修改 `eval_*.py` 中的输入、参考实现 `ref`、容差 `atol`/`rtol`、`flops`/`bytes_moved` 或 `compute_mode`。调优期间也不要修改 `.gluonkit/peaks.json` 或重跑 `scripts/init_peaks.py`（保持前后轮 roofline 分母一致）。
2. **先 `baseline` / `check` 后 `bench`**：首次对某 `eval_<name>.py` 测速前，需先执行 `gk baseline <eval.py>` 生成 `.gluonkit/baseline/baseline_<name>.json`。每次修改算子后**必须先通过 `gk check`**，再执行 `gk bench`；未过 `check` 的测速结果视为无效。
3. **禁止盲猜 Gluon API**。写代码前查 `gluon-api` skill。遇到未覆盖的原语时，使用目标环境的 `gk api list` 和 `gk api show --full` 查签名和源码位置。
4. **单变量迭代与版本保留**：每次修改只验证一个明确假设。通过校验且确认更快后保留。退化或失败时用 `gk restore <id>` 撤销本轮算子改动，保留工作区已有修改。`bench --parent <id>` 用于关联实验记录，可用 `gk history` 回顾多轮指标与资源变化。
5. **按算子输入约定处理边界**：任务明确固定 shape、dtype 和布局时，可据此特化，并用原评测的 `gk check` 校验数值。选定 tile 能整除的维度可省去对应边界 mask，有余数的维度仍须处理尾块。向量化或异步拷贝还需满足实际地址与步长的对齐要求。若接口承诺支持多种尺寸，则保留相应边界处理，按支持范围补测非整除尺寸或 `K < BK`。
