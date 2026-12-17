---
name: gluon-api
description: Write, port, or debug Gluon GPU kernels. Use for Gluon API semantics, layouts, memory, synchronization, JIT launch, target-specific instructions, and compile errors.
---

# Gluon API

从 [AGENTS.md 的 Gluon API 知识库](../../../AGENTS.md#gluon-api-知识库) 按任务选页。通用原语查通用页，目标相关的指令和布局查对应的平台目录。

## 核实未知 API（严禁凭记忆编造）

在目标 Python 环境中，用 `gk api` 查询符号签名、可用子模块和参数约束。查询无需 GPU，输出为纯文本。查不到的符号写到 stderr，命令以退出码 1 结束。

```bash
# 查看当前 gl 导出的原语、布局和子模块
gk api list gl

# 核对布局和 FMA 矩阵乘加，包括 MetaX C600 参考中的用法
gk api show --full BlockedLayout DotOperandLayout dot_fma

# 查询 NVIDIA Ampere 专用符号
gk api show -m language.nvidia.ampere mma_v2 async_copy.async_load
```

用 `--full` 返回的源码位置核对具体定义。也可运行 `python -c 'from triton.experimental import gluon; print(gluon.__file__)'` 定位当前安装包。改动 kernel 后，用 `gk check` 验证目标设备上的 dtype、布局和输入组合。
