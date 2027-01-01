# C 测速报告（Qwen2.5-VL 本地部署）

> 模型 `models/qwen2.5-vl-3b-instruct`；图像上限 `max_pixels=702464`；真实推理；GPU RTX 5070 Laptop 8GB（总显存 8151 MiB）。

## 1. 实测时延与显存（按组）

| 组 | 样本数 | 单张均值 ms | p50 ms | p95 ms | 最大 ms | 是否 ≤ 预算 | 峰值显存 GB |
|---|---|---|---|---|---|---|---|
| B1 | 40 | 4844 | 4888 | 5295 | 5627 | ✅ | 2.56 |
| B2 | 40 | 4351 | 4352 | 4537 | 4569 | ✅ | 2.62 |
| B3 | 37 | 4347 | 4348 | 4468 | 4545 | ✅ | 2.62 |
| B4 | 37 | 4324 | 4321 | 4434 | 4515 | ✅ | 2.64 |

合计 **154** 张；三组均值 4324–4844 ms。预算口径：单张 ≤ 8 s、峰值 ≤ 7.0 GB。

## 2. 配置与时延的权衡（同一张 2952×1316 全景片）

| max_pixels（≈视觉 token 上限） | max_new_tokens | 实际输入 token | 输出 token | 单张 ms | 峰值显存 GB |
|---|---|---|---|---|---|
| 1280×784 ≈ 1280 | 96 | 1497 | 73 | 9174 | 2.71 |
| 896×784 ≈ 896 | 96 | 1158 | 73 | 7940 | 2.55 |
| 768×784 ≈ 768 | 64 | 1016 | 64 | 7043 | 2.49 |
| 640×784 ≈ 640 | 64 | 870 | 64 | 6850 | 2.44 |

观察：**解码占大头**——输出 ~70 token 时约 85–100 ms/token；把图像从 1280 降到 640 只省 ~2.3 s，而少输出 10 个 token 就能省近 1 s。原因：bnb 4bit 在 sm_120 上按 dequant→bf16 matmul 走，没有专用 4bit GEMM kernel，所以每 token 都要读一遍 2 GB 级的权重。

## 3. 结论

- 时延：p95 全部 ≤ 8 s；
- 显存：峰值 全部 ≤ 7.0 GB；
- 达标配置：`max_pixels=702464` + `max_new_tokens=—`；若需要更快，把 `max_new_tokens` 降到 64 并去掉 markdown 代码块（模型仍会加围栏，真实做法是在 prompt 里要求只输出花括号开头的一行）。

## 4. 复现命令

```bash
# 三组全量（200 条）
.venv\Scripts\python.exe vlm_gate.py --group all --out results\phase1\vlm_output
# 只跑 pilot（每组 10 条）
.venv\Scripts\python.exe vlm_gate.py --group all --limit-per-group 10 \
    --out results\phase1\vlm_output_pilot
```
