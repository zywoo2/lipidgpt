# 条件编码标注数据指南

## 文件结构

```
data/labeled/
├── text_condition_pairs.jsonl    ← 主标注文件（用户在此添加标注样本）
├── ANNOTATION_GUIDE.md           ← 本说明文档
└── examples/                     ← 完整示例（选读）
    ├── example_50_pairs.jsonl
    └── annotation_template.json
```

## 标注格式

每行是一个JSON对象，表示一对 (自然语言需求 ↔ 结构条件)：

```json
{
  "text": "电离脂质需要靶向肝脏，转染效率>60%，毒性<10%",
  "condition": {
    "target_tissue": "liver",
    "transfection_efficiency_min": 0.6,
    "toxicity_max": 0.1,
    "head_group": ["ionizable_amine"],
    "linker": ["ether"],
    "tail_length": "C18"
  },
  "source": "literature",
  "annotator": "your_name",
  "timestamp": "2026-03-29T12:00:00Z"
}
```

## condition 字段说明

### 组织靶向 (target_tissue)
- `liver`：肝脏靶向
- `lung`：肺靶向
- `lung_endothelium`：肺血管内皮（SORT 策略常见）
- `spleen`：脾脏靶向
- `intracellular`：细胞内递送
- `tumor`：肿瘤靶向
- `brain`：脑/BBB 靶向
- `bone_marrow`：骨髓 / HSC
- `lymph_node`：淋巴结（疫苗常用）
- `T_cell`：T 细胞（CAR-T 场景）
- 多靶向如需，用列表：`["liver", "spleen"]`

### 性能指标
- `transfection_efficiency_min` / `transfection_efficiency_target`：最低/目标转染效率 [0, 1]
- `transfection_efficiency_max`：最高转染效率 [0, 1]
- `toxicity_max`：最高毒性阈值 [0, 1]
- `stability_min`：最低物理稳定性 [0, 1]（可选）
- `serum_stability_min`：最低血清稳定性（秒，可选）
- `pka_range`：`[low, high]` 区间，常见 `[6.2,6.5]`、`[6.5,6.8]`、`[6.8,7.0]`
- `selectivity_ratio_min`：靶向选择性比（如 `tumor_over_liver`）

### 分子特征
- `head_group`：头部基团列表
  - `ionizable_amine`：离子化胺（主流）
  - `acetamide`：乙酰胺（Wang 2024 高性能窗口）
  - `guanidinium`：胍基（强磷酸结合）
  - `piperazine`：哌嗪（pKa 调谐）
  - `imidazole`：咪唑（质子海绵）
  - `zwitterionic`：两性离子（低蛋白冠）
  - `quaternary_ammonium`：永久阳离子（毒性参考用）
  - `dendrimer`：树枝状（SORT/肿瘤）
  - 可多选：`["ionizable_amine", "piperazine"]`

- `linker`：连接子列表
  - `ester`：酯键（主流、可降解）
  - `ether`：醚键（稳定）
  - `amide`：酰胺（稳定）
  - `amine`：胺连接（膜破坏）
  - `disulfide`：二硫键（胞内还原响应）
  - `carbamate`：氨基甲酸酯（可降解）
  - `ketal`：缩酮（酸敏）
  - `thioether`：硫醚（氧化响应）
  - 可多选：`["ester", "ether"]`

- `tail_length`：尾链长度
  - 单值：`C12`, `C14`, `C16`, `C18`, `C20`
  - 区间：`C16-C18`
  - 不饱和：`C18_unsat`、`tail_unsaturation: 2`
  - 支链/不对称：`C10_branched`、`C18_C12_asymmetric`

- `biodegradability`：生物可降解性（可选，`true` / `false`）

### 参考脂质 / 改进目标（可选）
- `reference_lipid`：参照的标准脂质名（`MC3`、`SM-102`、`ALC-0315`、`P1`、`C12-200`、`Lipid5`、`cKK-E12`、`TT3`、`A18-Iso5`、`BAMEA-O16B`、`5A2-SC8` 等）
- `improvement`：改进目标字典，常见键：
  - `transfection_gain_min`：效率相对提升下限
  - `toxicity_reduction_min`：毒性相对下降下限
  - `serum_stability_gain_min`：血清稳定性相对提升下限
  - `efficiency_parity`：true 表示至少持平

### 负例 / 权衡型样本
用于教模型"拒绝 + 偏好"：
- `is_negative_example: true`：表示这是一条约束/拒绝样本
- `rejection_rule`：拒绝规则字符串（如 `toxicity_gt_15pct`、`no_permanent_cation`、`no_non_degradable`）
- `avoid_head_group` / `avoid_linker`：需要避免的基团
- `constraint`：权衡偏好（`toxicity_priority` / `efficiency_priority` / `stability_priority` / `selectivity_priority`）

### 结构 / 方法提示（可选）
- `structural_hint`：如 `cone_shaped_3d`、`exposed_head_group`
- `prediction_method`：如 `AGILE`、`AGILE+CG_MD`
- `validation`：如 `coarse_grain_md`
- `payload`：如 `long_mrna`、`sirna`、`crispr_cas9_plus_sgrna`、`sarna_vaccine`
- `sort_strategy` / `helper_lipid`：SORT 递送策略相关

## 简单快速标注示例

**最小需求**（7个字段）：

```jsonl
{"text": "脂质需靶向肝脏，高效率低毒性", "condition": {"target_tissue": "liver", "transfection_efficiency_min": 0.6, "toxicity_max": 0.1, "head_group": ["ionizable_amine"], "linker": ["ether"], "tail_length": "C18"}, "source": "manual", "annotator": "your_name", "timestamp": "2026-03-29T12:00:00Z"}
```

**详细示例**（包含所有可选字段）：

```jsonl
{"text": "设计生物可降解的电离脂质，用于肺部递送，转染效率60-80%，血清稳定性>1小时", "condition": {"target_tissue": ["lung", "intracellular"], "transfection_efficiency_min": 0.6, "transfection_efficiency_max": 0.8, "toxicity_max": 0.08, "serum_stability_min": 3600, "head_group": ["ionizable_amine"], "linker": ["ester"], "tail_length": "C14-C16", "biodegradability": true}, "source": "hypothesis", "annotator": "user@lab.org", "timestamp": "2026-03-29T14:30:00Z"}
```

## 使用流程

1. **初始标注**（第0周）
   - 复制下方模板，填入 50 条 (文本, 条件) 对
   - 保存到 `data/labeled/text_condition_pairs.jsonl`

2. **首轮训练**（第0-2周）
   - 运行 `python -m src.main --config configs/default.yaml`
   - 模块B会加载这50条，生成 `data/processed/condition_encoder_report.json`

3. **查看不确定度建议**（第2周）
   - 模块F会生成 `data/processed/active_learning_candidates.jsonl`
   - 选出其中20-30条最有争议的样本，补充标注第二轮

4. **迭代**
   - 每轮加上新标注后重新运行主流程
   - 逐轮改善模型性能

## 示例数据集位置

- **50条初始样本（自动生成）**：运行后查看 `data/labeled/text_condition_pairs.jsonl`
- **不确定度排序候选**：运行后查看 `data/processed/active_learning_candidates.jsonl`

## 常见错误

| 错误 | 原因 | 修复 |
|------|------|------|
| JSON parse error | 没有转义引号 | SMILES等含引号的字符需 `\"` |
| Missing field | 忘记 source/annotator | 每行必须有 `text`, `condition`, `source`, `annotator`, `timestamp` |
| Invalid head_group | 填错名字 | 必须是预定义列表中的值 |

## 下一步

标注好 50-100 条后，提交给项目，系统会：
1. 验证 JSON 格式
2. 用模块B微调
3. 生成不确定度排序列表
4. 建议下一轮优先标注的样本
