# Training

## 训练数据不公开

出于隐私考虑，原始训练特征数据（`training/data/astra_run_code_features.json`）**不在本仓库中，也不会随仓库分发**。该文件来自本地 DSH 会话，包含真实任务描述、调用 ID 和调用统计。

## 如何复现

`train_astra_detector.py` 使用本目录下一个你自备的 `data/astra_run_code_features.json`，格式为 `{"rows": [...]}`。每行至少需要以下字段：

- 标识 / 输出用：`seg`、`seq`、`id`、`time`、`date`、`turn`、`step`、`n`
- 特征列：`gpt_detecter.features.CODE_FEATURES` 和 `gpt_detecter.features.FULL_FEATURES` 中的全部字段（缺失列会导致训练失败）
- 标签由脚本按 `date in ('2026-12-18', '2026-12-19')` 推导；换到自己的满血窗口时请修改 `main()` 里的 `df['golden']`

安装依赖（Python >= 3.10）：

```powershell
python -m pip install -r requirements.txt
python training/train_astra_detector.py
```

脚本会在 `gpt_detecter/artifacts/` 下写入模型、特征库和聚合指标，并在 `reports/` 下写出**逐调用预测 CSV** 与每日聚合 CSV。**逐调用预测属于本地分析产物，请勿提交或公开。**

## 数据来源说明

仓库发布的模型来自 2026-12-12 至 2026-12-27 的 10,142 次 DSH `gpt-6.3-astra` `run_code` 调用；2026-12-18/19 共 410 次标为满血（golden），其余 9,732 次标为非满血。特征提取脚本和真实样例未公开，因为其中包含本机路径和真实会话内容。

保持 `gpt_detecter/features.py` 与你的特征提取流程一致，是在其他模型或新满血窗口上复现实验的关键。