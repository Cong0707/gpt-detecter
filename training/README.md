# Training

## 训练数据不公开

原始训练特征数据（真实 DSH 会话的 `run_code` 特征与调用记录）**不在本仓库中，也不会随仓库分发**。

## 口径

- 输入特征：每条原始 `run_code` 的代码/描述特征；`full_style` 额外使用 assistant 文本/思考/输出 token 统计。
- 标签：来自原始 DSH 调用日志的实际工具调用数 `n`；`n >= 5` 标为 qualified（合格），`n < 5` 标为 degraded。
- **没有使用模型输出作为训练标签。**
- 预测器输出 `p_qualified`（模型合格率）；`p_degraded = 1 - p_qualified`（降智置信度）。

## 如何复现

`train_astra_detector.py` 需要你自备符合 schema 的特征 JSON，并用环境变量指定路径：

```powershell
$env:GPT_DETECTER_DATA = "path/to/astra_run_code_features.json"
python -m pip install -r requirements.txt
python training/train_astra_detector.py
```

JSON 格式：`{"rows": [...]}`。每行至少需要：

- `date`、`n`（原始工具调用数）
- `gpt_detecter.features.CODE_FEATURES` 和 `FULL_FEATURES` 中的全部字段

脚本默认对 2026-12-26/27 做时间留出，并计算按日滚动验证与随机 5 折参考；换数据集时调整脚本顶部的 `TARGET_N`、`TEST_START`、`TEST_END`、`ROLLING_START`。

脚本会写入 `gpt_detecter/artifacts/` 下的模型、特征库和聚合指标；不会写出逐调用预测文件。训练数据必须留在本地，不要提交。

## 发布模型与验证

- 仓库发布模型在 10,142 条原始调用上训练（3533 条 `n>=5` 合格，6609 条非合格）。
- 主要验证为时间留出：仅用 2026-12-25 及以前数据训练，预测 12-26/27（4,084 条；`code_only` AUC 0.8903，`full_style` AUC 0.8931）。
- 随机 5 折会混合日期，仅作为乐观参考，不作为主要验证。
- 12-26 小时级拟合偏弱（模型高估低合格时段），12-27 拟合较好；详见 README 与验证图。
