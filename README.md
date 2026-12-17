# GluonKit (`gk`)

面向 AI Agent 与本地开发者使用的 SIMT GPU Gluon kernel 开发、分析与性能调优工具链。

> 本文档说明项目的使用方式、目录结构与 `src/gluonkit` 模块职责。Agent 调优使用的命令行规则与硬约束以 [AGENTS.md](AGENTS.md) 和 `gk --help` 为准。

---

## 1. 使用方式

### 1.1 配置环境

GluonKit 需要 Python >= 3.10。下文的 `python` 和 `gk` 均来自当前激活的目标环境。使用项目虚拟环境时，也可直接调用 `.venv/bin/python` 和 `.venv/bin/gk`。

**NVIDIA。** 仓库默认选择 `nvidia`。按项目声明安装 `torch` 与 `triton==3.8.0`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

**MetaX。** 先进入目标节点已经配好驱动、MX PyTorch 和带 Gluon 的 Triton 的环境。在仓库根目录安装 CLI，使用 `--no-deps` 跳过项目声明的运行时依赖安装，保留厂商提供的 PyTorch 和 Triton。

```bash
python -m pip install -e . --no-deps
command -v gk
gk api list gl
```

在 MX 工作副本的后端注册表中将 `DEFAULT_BACKEND` 设为 `"metax"`，再启动 `gk`。这个设置选择 GluonKit 的工具适配器。GPU 任务使用 PyTorch 的 `cuda:0`，Triton 编译目标由该设备和当前环境的 Triton 驱动决定。[后端注册表](src/gluonkit/backends/registry.py)

```bash
mx-smi
gk probe
python - <<'PY'
import sys

import torch
import triton
from triton.experimental import gluon
from triton.runtime import driver

print("Python", sys.executable)
print("PyTorch", torch.__version__, torch.__file__)
print("Triton", triton.__version__, triton.__file__)
print("Gluon", gluon.__file__)
with torch.cuda.device(0):
    print("GPU", torch.cuda.get_device_name(0))
    print("Triton target", driver.active.get_current_target())
PY
```

核对设备名和 Triton 目标，再按目标选择布局与指令。C600 平台页采用的 FlagTree 分支报告 `maca` 和 Wave64。若 `gk probe` 的 `arch` 为 `unknown`，结合设备名和实际 Triton 目标核对。[MetaX C600 平台说明](.knowledge/gluon-api/metax/metax-c600.md)

### 1.2 初始化本机理论峰值

`gk bench` 读取工作目录下的 `.gluonkit/peaks.json`。NVIDIA 可运行初始化脚本生成峰值。MetaX 按实际设备规格与评测字段手动填写峰值。[峰值配置说明](scripts/README.md)

```bash
# NVIDIA
python scripts/init_peaks.py
```

换 GPU、平台或计时口径时，使用对应的峰值并重新建立参考基线。经常在两端开发时，可从各自的工作副本启动命令，各用一套 `.gluonkit/`。已有同名基线文件时，`gk baseline` 会直接返回旧记录。

### 1.3 启动 Agent 开发与调优

在仓库根目录启动 Coding Agent（会自动加载 [AGENTS.md](AGENTS.md) 与 `.agents/skills/`），直接下达任务即可。推荐将实战算子放在 `kernels/` 下（已加入 `.gitignore`）。

**NVIDIA Ampere 示例任务**

> 参考 `examples/gemm/`，在 `kernels/gemm/` 里用 Gluon 实现并调优 FP16 GEMM。先通过 `gk check`，再和同设备的 `ref()` 比较性能。

**MetaX C600 示例任务**

> 在 C600 上用 Gluon 实现或调优 FP16 GEMM。先核对 Triton 编译目标、Wave 宽度和当前 Gluon API，按 C600 参考资料选择布局、尾块处理和共享内存方案。为目标算子准备同目录配对的 `eval_<name>.py`，用 `gk check` 验证输入与容差。需要测速时，确认能采集目标 kernel 的设备事件，再建立同设备参考基线。

[C600 平台说明](.knowledge/gluon-api/metax/metax-c600.md) · [C600 FP16 GEMM 实现参考](.knowledge/gluon-api/metax/metax-c600-fp16-gemm.md)

---

## 2. 目录结构

```text
gluonKit/
├── AGENTS.md                         # Agent 入口规则与 CLI 契约（SSOT）
├── README.md                         # 本文档：使用方式、目录结构与模块参考
├── pyproject.toml                    # 包配置与 CLI 入口 gk = "gluonkit.cli:main"
├── .agents/skills/                   # Agent Skills（gluon-api、kernel-tuning；.claude/skills 软链至此）
├── .knowledge/gluon-api/             # Gluon API 与硬件平台知识库
│   ├── nvidia/                       # NVIDIA 平台资料
│   └── metax/                        # MetaX C600 平台资料与 GEMM 实现参考
├── scripts/
│   ├── README.md                     # .gluonkit/peaks.json 格式说明与理论峰值口径
│   └── init_peaks.py                 # NVIDIA 理论峰值初始化脚本
├── examples/gemm/                    # NVIDIA Ampere FP16 GEMM 示例
│   ├── gemm.py                       # FP16 矩阵乘、FP32 累加
│   └── eval_gemm.py                  # 示例评测脚本（prepare 入口，同目录配对 gemm.py）
└── src/gluonkit/
    ├── __init__.py                   # __version__ = "0.1.0"
    ├── cli.py                        # argparse 入口、环境变量初始化与命令分发
    ├── output.py                     # stdio 重定向、traceback 格式化、浮点保留位与 JSON 输出
    ├── executor.py                   # 各命令调度、任务加载、资源摘要采集与源码快照校验
    ├── interfaces/
    │   ├── backend.py                # Backend Protocol 协议定义
    │   └── types.py                  # Output / ProbeResult / ProfileData / BenchResult
    ├── core/
    │   ├── storage.py                # .gluonkit/ 原子 JSON 读写与路径规范化
    │   ├── gluon_api.py              # Gluon API 自省（支持 --full，纯文本，无需 GPU）
    │   ├── checker.py                # check_task：torch.testing.assert_close 校验与误差统计
    │   ├── baseline.py               # BaselineStore（.gluonkit/baseline/*.json 固定基线读写）
    │   ├── bencher.py                # measure_baseline / bench_task：独立基线测量与算子测速汇总
    │   ├── roofline.py               # load_peaks / save_peaks / resolve_peaks / calculate_roofline：.gluonkit/peaks.json 读写与 Roofline 计算
    │   └── history.py                # History：.gluonkit/ 实验记录、摘要读取与快照恢复
    └── backends/
        ├── __init__.py
        ├── registry.py               # 后端静态注册表（通过 DEFAULT_BACKEND 切换后端，默认 "nvidia"；DEFAULT_DEVICE = "cuda:0"）
        ├── nvidia/
        │   ├── backend.py            # NvidiaBackend（warp_size = 32）
        │   ├── probe.py              # GPU 设备属性与 PyTorch/Triton 版本探测
        │   ├── layout.py             # AST 白名单解析与 Triton layout 映射渲染（支持传入 warp_size）
        │   ├── bank_conflicts.py     # 离线构建 Gluon IR 调用 gl.bank_conflicts
        │   ├── dump_info.py          # 拦截 CompiledKernel 导出 IR、occupancy 与受限因子计算
        │   └── profiler.py           # torch.profiler 事件关联计时、P95 统计与 trace 导出
        └── metax/
            ├── __init__.py
            └── backend.py            # MetaxBackend（warp_size = 64）
```

---

## 3. 常用 CLI 与运行时目录

**环境与 API 查询**

```bash
gk probe
gk api list gl
gk api show --full load store
```

**NVIDIA Ampere GEMM 命令示例**

```bash
gk check examples/gemm/eval_gemm.py
gk baseline examples/gemm/eval_gemm.py
gk bench examples/gemm/eval_gemm.py --note "baseline"
gk dump-info examples/gemm/eval_gemm.py
gk history examples/gemm/eval_gemm.py --limit 5
# 改动算子并通过 check 后，用同设备同口径的记录串联实验
# gk bench examples/gemm/eval_gemm.py --note "v2" --parent <history_id>
# gk restore <history_id>
```

**MetaX 算子验证与测速**

将 `<eval.py>` 换成目标算子实际使用的 `eval_<name>.py`，先执行 `gk check <eval.py>`。评测脚本须实际导入同目录的 `<name>.py`，才可用 `gk bench` 记录实验。建立参考基线、核对计时事件和导出产物的具体要求见 [AGENTS.md 的 CLI 契约](AGENTS.md#cli-命令与输出契约)。

运行时在工作目录下生成 `.gluonkit/`，该目录已加入 `.gitignore`。

- `.gluonkit/triton_cache/` 存放 Triton 编译缓存。
- `.gluonkit/history.jsonl` 存放每次 `gk bench` 的实验记录。
- `.gluonkit/peaks.json` 存放本机硬件理论峰值。NVIDIA 可用 `init_peaks.py` 生成，MetaX 按设备规格手动配置。
- `.gluonkit/baseline/baseline_<name>.json` 存放 `ref()` 的基线测量结果。
- `.gluonkit/sources/<sha256>.py` 存放评测脚本与算子源码快照。
- `.gluonkit/dump_info/<eval_stem>/<kernel>/<hash>/` 存放后端编译产物。NVIDIA 尝试导出 `ttgir`、`llir`、`ptx`，MetaX 尝试导出 `ttgir`、`llir`、`maca`。产物以编译器实际提供的键为准。
- `.gluonkit/traces/bench-*/trace.json` 存放 `gk bench --trace` 导出的 Chrome trace。
