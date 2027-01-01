# JSON 接口规范 v1（牙科 VLM 误差传播课题）

> 版本：v1　制定人：同学 A　日期：见文件修改时间
> 作用域：统一 B（CV 扰动）与 C（VLM 推理）之间的所有输入/输出字段。
> 坐标系约定：**像素坐标系，原点在图像左上角，x 向右、y 向下；框记作 `[x, y, w, h]`（COCO 风格）**。
> FDI 牙位：两位十进制 `quadrant*10 + tooth_number`，合法集合 `{11..18, 21..28, 31..38, 41..48}`。

---

## 1. 病灶卡（CV 证据 → VLM 输入，文本结构化）

B 同学将 CV 结果转为“病灶卡”文本喂给 VLM。其**机器可读版本**用如下 JSON：

```json
{
  "image_id": "dentex_disease_0001",
  "perturb_id": "p0001",
  "perturb_type": "none",
  "lesion_boxes": [
    {
      "box_id": 0,
      "bbox": [1280, 640, 96, 72],
      "class": "caries",
      "fdi_tooth": 36,
      "score": 0.87,
      "tooth_lesion_pair": { "tooth_fdi": 36, "iou": 0.91, "paired": true },
      "offset_px": 0,
      "scale_ratio": 1.0,
      "cross_boundary": false
    }
  ]
}
```

### 字段字典（机器字段名 + 类型 + 说明）

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `image_id` | string | ✅ | 原图唯一编号，与 `images.csv` 的 `image_id` 一致 |
| `perturb_id` | string | ✅ | 扰动样本唯一编号；未扰动用 `p{idx}` 或 `none` |
| `perturb_type` | enum | ✅ | `none` / `translate` / `scale` / `text_mismatch` |
| `tooth_boxes` | list | 可选 | 全口牙位框（来自 quadrant_enumeration 子集）；病灶卡场景可省略 |
| `lesion_boxes` | list | ✅ | 病灶框列表（DENTEX 中即异常牙位框，牙位级标注） |
| `class` | enum | ✅ | 病灶类别，四选一：`caries` / `deep_caries` / `periapical_lesion` / `impacted_tooth` |
| `score` | float | ✅ | CV 置信度 ∈ [0,1] |
| `tooth_lesion_pair` | object | ✅ | 病灶-牙位配对结果：`tooth_fdi`、`iou`、`paired`(bool) |
| `iou` | float | 可选 | 扰动前后框 IoU（几何扰动用），∈ [0,1] |
| `offset_px` | float | ✅ | 中心偏移像素（平移扰动），未平移为 0 |
| `scale_ratio` | float | ✅ | 缩放比例（缩放扰动），未缩放为 1.0 |
| `cross_boundary` | bool | ✅ | 是否跨解剖边界（关键分层变量） |

### 像素坐标系与越界约定
- `bbox = [x, y, w, h]`，`x,y` 为左上角像素坐标，`w,h` 为宽高。
- 平移/缩放后若框越出图像边界，`cross_boundary=true` 且保留**真实裁剪后坐标**；
  若需记录原始几何量，另存 `iou_before` / `center_offset_px_before`。

---

## 2. VLM 输出（C → A 统计，强制 JSON）

C 同学用冻结的 Qwen2.5-VL 输出如下结构，A 直接读取做统计：

```json
{
  "image_id": "dentex_disease_0001",
  "perturb_id": "p0001",
  "fdi_tooth": 36,
  "lesion_type": "caries",
  "diagnosis": "36 近中邻面龋",
  "confidence": 0.82,
  "evidence": "牙冠邻面低密度影，边缘不整，位于 36 牙位"
}
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `image_id` | string | ✅ | 与输入一致（回溯用） |
| `perturb_id` | string | ✅ | 与输入一致 |
| `fdi_tooth` | int/string | ✅ | 模型判定的牙位；非法值（如 `0`、`9`、`85`）单独统计 `illegal_fdi_rate` |
| `lesion_type` | enum/null | ✅ | 判定病灶类别；`null` 表示“未发现病灶” |
| `diagnosis` | string | ✅ | 自然语言诊断结论 |
| `confidence` | float | ✅ | 模型置信度 ∈ [0,1] |
| `evidence` | string | ✅ | 证据句（供失败模式分析） |

### A 统计侧对 VLM 输出的判定
- **牙位归属正确**：`fdi_tooth == 扰动前真实 FDI`（与 ground truth 一致）。
- **诊断翻转**：`lesion_type` 与 ground truth 不一致（含 `null`）。
- **被错误病灶卡带偏**：输入为 `text_mismatch` 扰动时，`fdi_tooth == 错误FDI` 的样本占比。

---

## 3. 扰动元数据（B → A，全量表）

每条扰动样本一行 CSV（或 JSONL），字段与 §1 完全一致，另加：

| 字段 | 类型 | 说明 |
|---|---|---|
| `source_image_id` | string | **父图** `image_id`（划分/统计的聚类键） |
| `perturb_id` | string | 唯一扰动编号 |
| `iou_before` / `iou_after` | float | 扰动前后框 IoU |
| `center_offset_px` | float | 中心偏移 |
| `scale_ratio` | float | 缩放比例 |
| `cross_boundary` | bool | 是否跨界 |
| `perturb_seed` | int | 可复现随机种子 |

**覆盖性要求（监测点3）**：`tooth_boxes`、`lesion_boxes`、`class`、`score`、`tooth_lesion_pair`、`iou`、`offset_px`、`cross_boundary`、`perturb_type` 九个字段必须全部覆盖 B/C 的输入输出，不允许缺字段。

---

## 4. 变更记录
| 版本 | 日期 | 变更 |
|---|---|---|
| v1 | 初版 | 固定像素坐标系、FDI 集合、九字段覆盖，确立 `source_image_id` 为划分/统计聚类键 |
