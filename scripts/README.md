# Hardware Peak Initialization

本目录存放一次性硬件理论峰值初始化脚本，用于生成 `.gluonkit/peaks.json` 供 `gk bench` 计算 Roofline。

## NVIDIA 自动初始化

```bash
python scripts/init_peaks.py
```

`init_peaks.py` 针对已支持的 NVIDIA GPU 按硬件规格计算理论上限。显存带宽按 `mem_clock × 2 × bus_width / 8` 计算，计算算力按 `sm_count × flops_per_sm_per_clock × max_sm_clock` 计算。未入表型号和锁频场景可按下文手动配置。

## 输出格式（`.gluonkit/peaks.json`）

配置可用 `peaks` 对象保存峰值。可选的 `device_key` 记录来源设备，格式为 `<platform>:<arch>:<device_name>`。当前读取逻辑使用峰值数字，设备匹配需自行核对。以下为 NVIDIA 格式示例。

```json
{
  "device_key": "nvidia:sm86:NVIDIA GeForce RTX 3050 6GB Laptop GPU",
  "peaks": {
    "gbps": 168.024,
    "tflops_bf16": 21.504,
    "tflops_fp16": 21.504,
    "tflops_fp32": 10.752,
    "tflops_tf32": 10.752
  }
}
```

- `gbps` 是理论显存带宽，单位为 GB/s。评测声明 `bytes_moved` 时需要该键。
- `tflops_<compute_mode>` 是所选计算路径的理论稠密算力，单位为 TFLOP/s。评测声明 `flops` 时，按 `compute_mode` 找对应的键，例如 `tflops_fp16`。

## MetaX 手动配置

1. 在目标工作副本运行 `gk probe` 核对设备，再按实际 GPU SKU、频率和计算精度查设备规格，记录峰值的来源。
2. 在当前工作目录的 `.gluonkit/peaks.json` 填入评测所需的键，值须为正的有限数字。例如只声明 `bytes_moved` 的 Softmax 需要 `gbps`。同时声明 `bytes_moved` 和 `flops` 且 `compute_mode="fp16"` 的 GEMM 需要 `gbps` 和 `tflops_fp16`。
3. 选取与评测约定一致的算力口径。若把 FP16 矩阵单元理论峰值用作 `gl.dot_fma` 路径的分母，结果表示相对该理论峰值的比例。矩阵单元是否在执行应从目标编译产物或 profiler 核实。
4. 换设备或更改运行配置时，在建立本轮基线前复核峰值和来源设备。同一轮性能比较保持峰值配置一致。
