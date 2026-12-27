# gpt-detecter

用 DSH `run_code` 的原始代码风格特征，估计该次调用是否达到“合格”工具调用量（实际工具调用数 `n ≥ 5`）的本地工具与 Python 包。

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> 这是基于实际工具调用数 `n ≥ 5` 的统计估计，不是模型身份验证、标准 IQ 或服务端性能证明。**训练数据、真实会话文本、真实代码示例与逐调用预测均不随仓库分发。**

## v0.2.0 重要更正

v0.1.0 把“2026-12-18/19 两天”整体标为满血、其余日期全标为降智，再用 `run_code` 风格特征训练分类器。结果是模型主要学到了日期区间之间的整体风格差，非满血日期的 `p_degraded` 几乎全贴近 1；那张每日验证图看起来像“完美验证”，实际基本是把日期标签重画了一遍，不能代表逐调用判定能力。

v0.2.0 改为用**原始 DSH 调用日志里的实际工具调用数**做标签：`n ≥ 5` 为合格，`n < 5` 为非合格。训练只使用原始 `run_code` 特征和原始日志标签，**没有用模型输出当训练标签**。

## 模型输出口径

- `p_qualified`：模型给出的**模型合格率**，即该次调用满足 `n ≥ 5` 的校准概率
- `p_degraded = 1 − p_qualified`：模型给出的**降智置信度**
- `is_degraded = p_degraded ≥ threshold`（默认 0.5）
- `confidence = max(p_qualified, p_degraded)`；`high ≥ 0.8`，`medium ≥ 0.6`，否则 `low`
- `prediction`：`qualified` 或 `degraded`

这样可与平均工具数、多工具占比（`n ≥ 2`）统一为“越高越好”。

## 训练与数据

- 训练数据来自本地 DSH 会话中 2026-12-12 至 2026-12-27 的 10,142 次 `gpt-6.3-astra` `run_code`。
- 标签：实际工具调用数 `n ≥ 5` 共 3,533 条；`n < 5` 共 6,609 条。
- 特征：默认 `code_only` 只使用 `run_code` 的代码与描述；`full_style` 额外使用 assistant 文本、reasoning、工具块和输出 token 统计。
- **公开仓库不包含原始训练数据、真实会话文本、真实代码样例、调用 ID 或逐调用预测。** `examples/` 只有明确标注的合成演示样本，`reports/` 只有聚合验证图。
- 训练复现脚本为 `training/train_astra_detector.py`，需要你自备原始特征 JSON；说明见 [training/README.md](training/README.md)。

## 验证：时间留出（训练不看测试日期）

发布模型用全部 10,142 条训练；下表的验证模型只用更早日期训练：

| 模型 | 训练 ≤12-25 → 测试 12-26/27（4,084 条，合格率 26.35%） | AUC | AP | Brier | ECE | Accuracy | Precision | Recall | 训练 ≤12-26 → 测试 12-27 AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_only`（默认） | 6,058 → 4,084 | 0.8903 | 0.7147 | 0.1232 | 0.0586 | 0.8193 | 0.6322 | 0.7509 | 0.9262 |
| `full_style` | 6,058 → 4,084 | 0.8931 | 0.7140 | 0.1215 | 0.0596 | 0.8247 | 0.6413 | 0.7593 | 0.9273 |

随机 5 折会混合日期，只作为乐观参考，不作为主要验证。

### 逐小时拟合情况

![模型合格率与实际 n≥5 占比逐小时对照](reports/astra_model_qualification_2627_20261227.png)

图中蓝柱是平均实际工具数 `n`，绿线是实际多工具占比（`n≥2`），橙线是模型逐调用 `1 − p_degraded` 的小时均值，灰虚线是实际 `n≥5` 占比。

- **12-27 拟合较好**：模型合格率 21.6%，实际 20.8%；小时相关 0.988，平均偏差 3.3 个百分点；07 时唯一一条实际 `n=29`，模型合格率 99.1%。
- **12-26 偏差明显**：模型合格率 43.4%，实际 34.1%；小时相关 0.228，平均偏差 21.1 个百分点；04–09 时模型预测 31%–46% 合格，实际只有 7%–24%，整体高估。
- 因此模型目前属于**可用的初筛/估计工具**，不是逐调用精确判定；尤其对 12-26 这类低合格率时段会偏乐观。

## 重要限制

- **有实际工具调用数 `n` 时，优先直接使用 `n`。** `n` 是实际事件计数；模型只是用代码风格估计 `n ≥ 5` 的概率。
- `static_tool_calls` 只数代码里静态出现的 `tools.*(...)`；循环、`.map(...)` 和 helper 复用会展开多次实际调用，静态计数会低估，模型也可能因此判断偏差。
- 目标阈值 `n ≥ 5` 是一个操作上的合格线，不等于标准 IQ、模型身份或服务端质量；换阈值、换模型或换任务分布后需要重新训练/校准。
- 训练数据来自单机 DSH 会话；其他客户端、其他模型或新时间窗口上应先做本地时间留出验证。

## 安装与使用

要求 Python >= 3.10。从仓库根目录：

```powershell
python -m pip install -e .
gpt-detecter detect --json examples/synthetic_full_power_like.json
gpt-detecter detect --json examples/synthetic_degraded_like.json
gpt-detecter detect --code-file path/to/run_code.txt --description "任务描述"
gpt-detecter info
```

`examples/` 中的两个 JSON 都是**合成演示样本**，不代表真实会话记录。也支持 stdin JSON 批量：

```powershell
Get-Content examples/synthetic_degraded_like.json -Raw | gpt-detecter detect --stdin
```

Python API：

```python
from gpt_detecter import detect_record
r = detect_record({'code': code, 'description': desc})
print(r['prediction'], r['p_qualified'], r['p_degraded'], r['confidence'])
```

输出 JSON 包含：`model`、`target`、`is_degraded`、`prediction`、`p_qualified`、`p_degraded`、`confidence`、`confidence_level`、`threshold`、`key_features`、`note`。加 `--include-all-features` 输出完整特征；`--threshold` 可调判定阈值。

## 目录结构

```text
gpt-detecter/
  gpt_detecter/
    features.py       # 代码风格特征提取
    detector.py       # 模型加载、合格率/降智置信度、判决
    cli.py / __main__.py
    artifacts/        # code_only/full_style 模型、特征库、聚合指标
  examples/           # 合成演示样本（无真实数据）
  reports/            # 聚合验证图（无逐条预测）
  training/           # 训练复现脚本与 schema 说明（不含训练数据）
  tests/              # 合成样例上的特征、模型与 CLI 测试
  LICENSE
```

## 训练复现

训练数据因隐私原因不随仓库分发。`train_astra_detector.py` 可用你自备的特征 JSON 复现流程；完整说明见 [training/README.md](training/README.md)。

```powershell
python -m pip install -r requirements.txt
$env:GPT_DETECTER_DATA = "path/to/astra_run_code_features.json"
python training/train_astra_detector.py
python -m unittest discover -s tests -v
```

运行时依赖：`numpy`、`joblib`、`scikit-learn`；训练另需 `pandas`。

## License

MIT © 2026 Cong0707