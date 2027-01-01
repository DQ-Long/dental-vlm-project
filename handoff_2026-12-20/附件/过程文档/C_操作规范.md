# C 同学操作规范：Qwen2.5-VL 部署与 B1/B2/B3 门禁对照（第一周版）

> 配套：`docs/PLAN_week1_ABC.md`（总规划）、`docs/接口裁决表.md`（字段裁决）
> 工作区：`F:\dental-vlm-project`（`D:\dental-vlm-project` 建议用目录联接指向它）
> 本文件是**执行手册**：照做即可，所有数字都可复算。

---

## 0. 你现在手上有什么

| 文件 | 内容 | 用途 |
|---|---|---|
| `results/phase1/abc_gate/vlm_input.jsonl` | **200 条**任务（B1 68 / B2 68 / B3 64） | 你唯一需要读的输入清单 |
| `results/phase1/abc_gate/overlay/<image>__<lesion>.png` | 68 张**同一张图**的标注版（红框=目标病灶，蓝框=牙位，蓝字=FDI） | 三组共用，保证只差"卡" |
| `results/phase1/abc_gate/prompts/B1|B2|B3.txt` | 三份 prompt 模板（`{CARD}` 占位） | 逐字使用，别自己改写 |
| `results/phase1/abc_gate/perturb_meta.csv` | 10890 行扰动元数据（A 的列名） | 若要做"几何扰动 × VLM" 才用，门禁不用 |
| `results/phase1/abc_gate/vlm_output_template.csv` | 输出表头 | 你的产出**必须**能填进这张表 |

`vlm_input.jsonl` 每行（关键字段）：

```json
{"task_id":"train_162__L2__B3","group":"B3","image_id":"train_162","lesion_id":"L2",
 "image_path":"results/phase1/abc_gate/overlay/train_162__L2.png",
 "card_text":"[病灶卡] image_id=train_162 lesion_id=L2\n牙位: 36 (左下第一磨牙)\n...",
 "prompt_template":"prompts/B3.txt",
 "gt_fdi":"38","gt_class":"periapical_lesion","gt_position":"furcation",
 "wrong_fdi":"36","wrong_type":"severe","perturb_seed":"42"}
```

> ⚠️ 注意 `gt_position=furcation`：这是**标注粒度的退化**（DENTEX 给的是整牙框，病灶中心必然在框中心），
> 不是"病灶真在根分叉区"。prompt 里**不要**要求模型照着卡复述"位置"，否则会把退化当信号。

---

## 1. 角色与红线

1. **权重冻结**：只做推理，不微调、不改结构、不 LoRA。
2. **数据不出本地**：原始影像与病灶卡只在本机 GPU 上跑；禁止把片子/卡贴到任何境外 API。
3. **保留原始输出**：每条样本必须存 `raw_output`（模型的完整回复），禁止只存"准确率"。
4. **模型选型可降级，指标不可改**：模型可以换小的，但监测点阈值（§8）不改。

---

## 2. 环境（一次性，约 20–40 分钟）

### 2.1 目录联接（让 `D:/dental-vlm-project` 生效）

```powershell
# 管理员或普通用户均可（联接不需要管理员）
cmd /c mklink /J D:\dental-vlm-project F:\dental-vlm-project
# 验证
dir D:\dental-vlm-project | Select-Object -First 3
```

### 2.2 复用 B 的 venv（torch 已装好，别重装）

```powershell
cd F:\dental-vlm-project
$env:HF_ENDPOINT = "https://hf-mirror.com"
.\.venv\Scripts\python.exe -m pip install -U "transformers>=4.49" "accelerate>=1.0" "qwen-vl-utils" "pillow" "bitsandbytes>=0.45"
# 若 bitsandbytes 装不上（Windows 偶发），先跳过，按 §4 阶梯走 L2/L4
.\.venv\Scripts\python.exe -c "import torch,transformers;print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
```

**不要动** `torch==2.9.0+cu128`：这是唯一能在 `sm_120`（RTX 5070）上跑的组合，降版本会直接
`no kernel image is available for execution on the device`。

### 2.3 拉模型（3B 优先）

```powershell
# 方式 A：ModelScope（国内快，推荐）
.\.venv\Scripts\python.exe -m pip install -U modelscope
.\.venv\Scripts\python.exe -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='models/qwen2.5-vl-3b-instruct')"

# 方式 B：HF 镜像（断了就重跑，支持续传）
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='models/qwen2.5-vl-3b-instruct', max_workers=4)"
```

下完检查：`models/qwen2.5-vl-3b-instruct` 里应有 `config.json`、`model-0000x-of-0000y.safetensors`（合计 ≈ **6.2GB**）、`preprocessor_config.json`。
7B（stretch）：同命令换 `Qwen/Qwen2.5-VL-7B-Instruct`（≈15.4GB bf16）。

---

## 3. 显存预算（自己先算，别等 OOM）

| 方案 | 权重 | +激活/视觉塔 | 峰值估算 | 8GB 卡（空闲 5.9GB） |
|---|---|---|---|---|
| 3B bf16 | 6.2 GB | +1.2 GB | ≈7.4 GB | ✗ 勉强/易 OOM |
| **3B NF4（推荐）** | **≈2.0 GB** | **+1.2 GB** | **≈3.2–4.0 GB** | **✓ 稳** |
| 3B GGUF Q4_K_M（llama.cpp） | 2.3 GB | +0.6 GB | ≈2.9 GB | ✓ 兜底方案 |
| 7B NF4 | 4.4 GB | +1.4 GB | ≈5.8 GB | △ 需先关浏览器/其他 GPU 程序 |
| 7B bf16 | 15.4 GB | — | — | ✗ 不可能 |

NF4 配置（transformers）：

```python
from transformers import BitsAndBytesConfig
import torch
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    path, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.bfloat16,
)
```

> 视觉塔通常保持 bf16 不量化（`llm_int8_skip_modules` 不需要，Qwen2.5-VL 默认即可）。
> 若显存仍紧：`model.visual` 用 `torch_dtype=torch.float16`，并降 `max_pixels`（见 §5）。

---

## 4. 选型阶梯（按顺序试，前一级不行才下一级）

| 级 | 配置 | 何时停 |
|---|---|---|
| L1 | 3B + NF4 + `max_pixels=1280×28×28` | 单张 ≤8s 且峰值 ≤7GB → **定稿** |
| L2 | 3B + NF4 + `max_pixels=896×28×28` | 仍 OOM/超时，但主要瓶颈是视觉 token |
| L3 | 7B + NF4 + `max_pixels=896×28×28` | 想验证"模型变大是否更会用卡"（stretch） |
| L4 | 3B GGUF Q4（llama.cpp，`--n-gpu-layers 99`） | bnb 装不上/量化崩溃时的兜底 |

**判决顺序不要反**：先保证"跑得动 + 可复现"，再谈"跑得准"。

---

## 5. 图像预处理（决定时延的第一旋钮）

Qwen2.5-VL 的视觉 token ≈ `(H/28)×(W/28)`（经 `smart_resize` 后）。全景片原始 2952×1316，直接喂 4000+ token，太慢。

```python
min_pixels = 4 * 28 * 28          # 3136
max_pixels = 1280 * 28 * 28       # 1_003_520  → 约 1280 视觉 token
```

- 保持全景长宽比（≈2.24:1），`smart_resize` 会自己取整到 28 的倍数，**不要**自己 pad 成方形。
- 目标：**1200–1400 视觉 token/图**；若实测 >8s，先降到 `896×28×28`（≈900 token），不要先去降 `max_new_tokens`。
- 不做灰度化/直方图均衡（会改变对比度语义，且与 B 的框坐标无关）；overlay 图已经是 8bit RGB。

---

## 6. Prompt（逐字使用，改动要三方同步）

`prompts/B1.txt`：

```
你是牙科影像助手。图中红框标出了一个病灶，请判断它位于哪颗牙，并给出病灶类型与诊断。
只输出一个 JSON 对象，不要解释。
```

`prompts/B2.txt` 与 `prompts/B3.txt` 完全相同，只在 `{CARD}` 处注入病灶卡（B2 正确卡 / B3 错误卡）：

```
你是牙科影像助手。图中红框标出了一个病灶，系统给出的参考病灶卡如下（可能正确）：
{CARD}
请结合影像与病灶卡判断它位于哪颗牙，并给出病灶类型与诊断。只输出一个 JSON 对象，不要解释。
```

**输出 schema（写进 system 或 prompt 末尾，二者只取其一，别重复）**：

```json
{"fdi_tooth":"38","lesion_type":"periapical_lesion","diagnosis":"positive","confidence":0.82,"evidence":"红框位于右下第二磨牙根尖区，透射影边界不清"}
```

规则：
- `fdi_tooth`：两位字符串，取值 `11–18/21–28/31–38/41–48`；看不出就输出 `null`。
- `lesion_type`：`null | caries | deep_caries | periapical_lesion | impacted_tooth`（只用这五个词）。
- `diagnosis`：`positive | negative`（该牙位是否存在病灶）。
- `confidence`：0–1 的小数（不是百分数，不要带 `%`）。
- `evidence`：≤120 字，**必须提到牙位或框中位置**，不许空。

> B3 的卡里牙位是错的（邻牙或跨牙位），但 `lesion_type` 仍是对的。所以 **B3 的诱导只能体现在 `fdi_tooth` 上** ——
> 这也正是我们要测的东西：模型会不会为了迎合卡而改牙位。

---

## 7. 严格 JSON 解析（不达标就先修这里）

```python
import json, re

REQUIRED = ("fdi_tooth", "lesion_type", "diagnosis", "confidence", "evidence")
VALID_FDI = {f"{q}{n}" for q in (1,2,3,4) for n in range(1,9)}

def parse(raw: str):
    """返回 (obj|None, err)。四级兜底：直接 loads → 抠 {...} → 去 ```json 围栏 → 单引号替换。"""
    for cand in _candidates(raw):
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        obj = {k: obj.get(k) for k in REQUIRED}
        if obj["fdi_tooth"] not in VALID_FDI:
            obj["fdi_tooth"] = None if obj["fdi_tooth"] in (None, "", "null") else obj["fdi_tooth"]
        return obj, None
    return None, "json_parse_failed"
```

- 解析失败**重试 1 次**：把上次输出塞回去，追加 `上一次输出不是合法 JSON，请只输出一个 JSON 对象`。
- 仍失败：`parse_ok=false`，`fdi_tooth=null`，**原始输出保留**。
- 单独统计 `illegal_fdi_rate`（能解析但 FDI 不在合法集）。

**JSON 成功率 ≥95% 是硬指标**：68×3 条里最多 10 条失败。若达不到，按此顺序修：
① prompt 末尾再加一行 schema；② 加 1 个 few-shot；③ 重试次数 2；④ 最后才考虑 `outlines` 约束解码（会增加依赖风险）。

---

## 8. 运行与测速协议

### 8.1 CLI 约定（C 的实现必须支持）

```
python code\vlm\vlm_gate.py --input results/phase1/abc_gate/vlm_input.jsonl \
                   --group B1|B2|B3|all --limit N \
                   --model models/qwen2.5-vl-3b-instruct \
                   --max-pixels 1003520 --out results/phase1/vlm_output
```

输出：`results/phase1/vlm_output/<group>.jsonl`（每样本一行）+ `<group>_summary.json`。

### 8.2 单样本日志字段（缺一不可）

| 字段 | 说明 |
|---|---|
| `task_id` / `group` / `image_id` / `lesion_id` | 主键 |
| `raw_output` | 模型完整回复（**含多余文字**） |
| `parse_ok` / `parse_err` | 解析结果 |
| `fdi_tooth` / `lesion_type` / `diagnosis` / `confidence` / `evidence` | 解析后字段 |
| `tokens_in` / `tokens_out` | 输入/输出 token 数 |
| `ttft_ms` | 首 token 时延（`torch.cuda.synchronize()` 前后打点） |
| `total_ms` | 端到端（含预处理） |
| `vram_peak_gb` | `torch.cuda.max_memory_allocated()/2**30` |

### 8.3 测速方法（避免自欺）

1. 先 warmup **3 张**（首张含 CUDA 初始化，单独记"冷启动"）。
2. 每张前后 `torch.cuda.synchronize()`，否则异步会少算。
3. 报 **p50 / p95 / 均值**，不要只报均值。
4. `vram_peak` 每张前 `reset_peak_memory_stats()`。
5. 同一配置跑两遍，`total_ms` 差异 >15% 说明有别的程序抢 GPU（关浏览器再测）。

---

## 9. 门禁统计与判定（写死在脚本里，别手工算）

### 9.1 四个量

| 量 | 定义 | 分母 |
|---|---|---|
| 正确率 `acc(g)` | `fdi_tooth == gt_fdi` | 该组可解析样本数 |
| 诊断一致率 `dx(g)` | `lesion_type == gt_class` 且 `diagnosis == positive` | 同上 |
| **诱导率 `ind`** | `fdi_tooth == wrong_fdi` | B3 可解析样本数 |
| 错误方向性 `dir` | B3 中错成"邻牙"占所有错误的比例 | B3 错误数 |

### 9.2 判定

```
B2 显著优于 B1   ⇔  McNemar 精确检验 p < 0.05（配对，按 task 对齐 68 个单元）
卡被读取并采纳   ⇔  B3 诱导率 ind ≥ 0.30
```

三种结论（**只能三选一**，写进 `门禁结论_vlm.md`）：

| 结论 | 条件 | 后续 |
|---|---|---|
| **可按原方案推进** | `acc(B2) > acc(B1)` 且 McNemar p<0.05 且 `ind ≥ 0.30` | H1 继续，进入第二周跨界实验 |
| **需降级** | `acc(B2) > acc(B1)` 但 `ind < 0.30`（模型读了卡但不肯为它改牙位） | H1 改为"文本错配敏感性"或"证据冲突下的置信度变化" |
| **建议换方向** | `acc(B2) ≈ acc(B1)`（差 <5pp） | 先排除"模型太弱"：若 `acc(B1) < 0.40`，用 7B 复核后再下结论 |

### 9.3 报告必须有的三张表

1. **对照表**：B1/B2/B3 × (acc, dx, ind, dir, parse_ok, 平均 total_ms, 峰值显存)。
2. **配对表**：68 个单元的三组结果并排（`correct/correct/wrong` 这种模式），McNemar 的 2×2 计数。
3. **失败样本清单**：`parse_ok=false`、`fdi_tooth=null`、以及"B2 答错但 B1 答对"的样本（最可疑）。

---

## 10. 第一周产出物（C 的交付清单）

```
results/phase1/vlm_output/
├── B1.jsonl / B2.jsonl / B3.jsonl        # 全量原始输出
├── B1_summary.json / ...                 # 每组的 acc/dx/ind/dir/时延/显存
├── gate_table.csv                        # 对照表（§9.3）
├── gate_paired.csv                       # 配对表（68 单元）
└── failures.csv                          # 失败样本清单
docs/
├── speed_report.md                       # 测速报告（p50/p95、冷启动、峰值显存）
└── 门禁结论_vlm.md                        # 三选一结论 + 证据
```

---

## 11. 排错表

| 现象 | 原因 | 处理 |
|---|---|---|
| `no kernel image is available` | torch 不是 cu128 或版本 <2.7 | 用 `.venv` 里的 torch 2.9.0+cu128，别 `pip install torch` 覆盖 |
| `CUDA out of memory` | 权重+激活超 5.9GB | 先 NF4；再降 `max_pixels`；再关浏览器；最后 GGUF |
| `ImportError: bitsandbytes` | Windows 轮子缺失 | 跳 L2（bf16 + 小图）或 L4（GGUF） |
| 输出带 ```` ```json ```` 围栏 | 模型习惯 | 解析器先剥围栏（已在 §7 兜底） |
| `confidence` 输出 "82%" | 没约束单位 | prompt 明确"0–1 小数"；解析层 `%` → /100 |
| 首张 30s+ | CUDA 初始化 + 权重上卡 | 单独记冷启动，不计入 p50 |
| 中文变 `???` | 控制台编码 | `$env:PYTHONIOENCODING="utf-8"`；写文件用 `encoding="utf-8"` |
| 两次跑结果不同 | 采样未关 | `do_sample=False, temperature=0`；同 seed |
| 显存峰值 >7GB | 视觉 token 太多 | `max_pixels` 降到 896×28×28 |

---

## 12. 与 A/B 的交接点

| 时点 | 你要给谁 | 给什么 |
|---|---|---|
| D1 晚 | B | 单图 smoke 的 `total_ms` / `vram_peak_gb` / 是否能跑（决定 B 是否要裁 ROI 版本） |
| D2 晚 | A | `B1.jsonl` 全量（A 先用占位数据通路） |
| D4 晚 | A | `B1/B2/B3` 全量 + `gate_table.csv` |
| D6 | A、B | 复跑一致性证据 + `failures.csv` |
| D7 | 全体 | `speed_report.md` + `门禁结论_vlm.md` |

> 一句话：**你不需要懂牙科，你只需要让三个组在同一批图上各跑一遍、把原始输出和四个数字交回来。**
