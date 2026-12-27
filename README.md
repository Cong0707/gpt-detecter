# gpt-detecter

检测 DSH `run_code` 是否呈现 **GPT-6.3-Astra 降智风格** 的本地工具和 Python 包。输入一次 `run_code` 的代码与描述（可选 assistant 文本、思考长度和输出 token），输出校准后的降智概率、风格置信度和关键特征。

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> 本工具基于 2026-12-18/19 满血期 `run_code` 的风格参考分布，**不是**模型身份验证、标准 IQ 或服务端性能指标。**训练数据、真实会话文本、真实代码示例、逐条预测均不随仓库分发。**

思路借鉴 [lm.ikale.io（Dubias）](https://lm.ikale.io/#/library)：先建立参考特征库，再把待测样本与参考分布比对。Dubias 用随机整数指纹识别模型身份；本项目用 `run_code` 的代码风格指纹检测是否降智。

## 特性

- 可安装的 Python 包与 CLI：`gpt-detecter`
- `code_only`（默认快速模型）：只使用 `run_code` 代码与描述特征，不需要上下文或 token 信息
- `full_style`：在 `code_only` 基础上加入 assistant 文本长度、reasoning 长度、工具块数量、输出 token 等
- 传统可解释模型：**HistGradientBoosting + isotonic 概率校准**
- 无网络请求、无 API key、无生产系统写入

## 数据与隐私

- 训练数据来自本地 DSH 会话中 2026-12-12 至 2026-12-27 的 10,142 次 `gpt-6.3-astra` `run_code`。
- 满血标签（golden）：**2026-12-18、2026-12-19 两天**，共 410 次；其他日期 9,732 次标为 degraded / 非满血。
- **公开仓库不包含原始训练特征数据、逐调用 `desc`、真实任务文本、真实代码样例、调用 ID 或逐条预测 CSV。** `examples/` 里只有明确标注的合成演示样本；`reports/` 只保留聚合验证图。
- 训练复现脚本 `training/train_astra_detector.py` 需要对应用户自备的特征 JSON；见 [training/README.md](training/README.md)。

## 满血 vs 降智：最明显的指纹

| 特征（中位数） | 12-18/19 满血 | 12-25~27 降智 |
|---|---:|---:|
| code_len | 6,668 | 561 |
| static_tool_calls（静态 `tools.x(...)` 次数） | 9 | 1 |
| unique_tools | 7 | 1 |
| helper_defs（本地 helper 定义） | 8 | 0 |
| await_count | 10 | 2 |
| question_marks | 23 | 0 |
| slice_count | 11 | 0 |
| tool_inspect_calls | 8 | 1 |
| quote_single | 202 | 14 |
| colon_count | 66 | 4 |

传统规则（可直接人工快速判断）：

- `static_tool_calls >= 5` 且 `code_len >= 2500` → 判为满血风格：golden 覆盖率 **91.2%**，precision **60.9%**，F1 **0.730**；12-25~27 只有 **0.1%** 被误判为满血。
- `static_tool_calls >= 5` 单独：recall 93.7%，但 precision 只有 22.7%，因此必须同时看代码量。

## 模型与置信度

满血样本只有 410 条且集中在两天；深度模型容易学到任务和时段特征，因此使用可解释特征 + 传统树模型 + 概率校准。

- `p_golden`：该 `run_code` 属于 12-18/19 满血风格的概率
- `p_degraded = 1 - p_golden`
- `is_degraded = p_degraded >= threshold`（默认 0.5）
- `confidence = max(p_golden, p_degraded)`；`high >= 0.8`，`medium >= 0.6`，否则 `low`

验证结果（12-18/19 为 positive）：

| 模型 | 5 折 CV AUC（95% CI） | CV AP | CV ECE | 跨 segment 留出 AUC | 跨 segment Brier / ECE | 未来留出 mean p_golden |
|---|---:|---:|---:|---:|---:|---:|
| `code_only`（默认） | 0.9963（0.9922–0.9996） | 0.9793 | 0.0010 | 0.9580 | 0.0779 / 0.0517 | 0.0688 |
| `full_style` | 0.9978（0.9942–0.9996） | 0.9839 | 0.0007 | 0.9651 | 0.0682 / 0.0447 | 0.0624 |

- 5 折 CV（`code_only`）：accuracy 99.5%，golden precision 95.0%，golden recall 92.9%。
- 跨 segment 留出（训练不含 seg25，测试 seg25 的 12-19 满血 vs 12-20~22 非满血）：AUC 0.958，accuracy 91.4%，precision 78.4%，recall 71.3%，Brier/ECE 0.0779/0.0517；这比 5 折 CV 更接近真实泛化。
- 未来时段留出（2026-12-20 之后）：`code_only` 仅 4.5% 被判为满血，mean `p_golden` 0.0688。

### 重要限制：有实际工具调用数 `n` 时以 `n` 为准

- 默认模型的 `static_tool_calls` 只统计代码里静态出现的 `tools.*(...)`。**循环、`.map(...)`、helper 复用会展开多次实际工具调用，静态计数会严重低估。** 例如曾有一条调用静态 `tools.*` 只有 6 个，但循环展开后实际执行约 29 次工具调用（如 `skills.map` 20 次 + 读取 5 次），风格模型会把这条高置信度误判为降智。
- 如果 DSH 事件中能拿到实际工具调用数 `n`（一次 `run_code` 产生的 tool dispatch / PTC 调用数），**精确判定必须优先使用实际 `n`**（例如参考满血分布、多工具占比、`n>=5` 合格率等），本模型仅在没有实际 `n` 时作为风格初筛。
- 风格概率不是身份证明；跨 segment ECE 约 0.05，任务复杂度、上下文、模型窗口和时段变化都会影响结果。

## 安装与使用

要求 Python >= 3.10。从仓库根目录：

```powershell
python -m pip install -e .
gpt-detecter detect --json examples/synthetic_full_power_like.json
gpt-detecter detect --json examples/synthetic_degraded_like.json
gpt-detecter detect --code-file path/to/run_code.txt --description "任务描述"
gpt-detecter info
```

`examples/` 中的两个 JSON 都是**合成演示样本**，用于说明输入格式和验证安装，不代表真实会话记录。

也支持 stdin JSON 批量：

```powershell
Get-Content examples/synthetic_degraded_like.json -Raw | gpt-detecter detect --stdin
```

Python API：

```python
from gpt_detecter import detect_record
r = detect_record({'code': code, 'description': desc})
print(r['is_degraded'], r['p_degraded'], r['confidence'], r['confidence_level'])
```

输出 JSON 包含：`model`、`is_degraded`、`prediction`（`degraded` / `full_power_like`）、`p_golden`、`p_degraded`、`confidence`、`confidence_level`、`simple_fingerprint_rule`、`key_features`。加 `--include-all-features` 输出完整特征；`--threshold` 可调判定阈值。

## 目录结构

```text
gpt-detecter/
  gpt_detecter/
    features.py       # 代码风格特征提取，与训练一致
    detector.py       # 模型加载、校准概率、置信度、判决
    cli.py / __main__.py
    artifacts/        # code_only/full_style 模型、特征库、聚合指标
  examples/           # 合成演示样本（无真实数据）
  reports/            # 聚合验证图（无逐条预测）
  training/           # 训练复现脚本与 schema 说明（不含训练数据）
  tests/              # 合成样例上的特征与 CLI 测试
  LICENSE
```

## 训练复现

训练数据因隐私原因不随仓库分发；`training/train_astra_detector.py` 可复现相同流程，但需要你自备符合 schema 的特征 JSON。完整说明见 [training/README.md](training/README.md)。

```powershell
python -m pip install -r requirements.txt
python training/train_astra_detector.py
python -m unittest discover -s tests -v
```

运行时依赖：`numpy`、`joblib`、`scikit-learn`；训练另需 `pandas`。

## 报告

![Astra 满血/降智特征指纹与检测器](reports/astra_degradation_detector_20261227.png)

图中只包含聚合特征与聚合验证指标，不包含任何真实任务文本、代码、调用 ID 或逐条预测。

## License

MIT © 2026 Cong0707