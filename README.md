# Care-o Model

Care-o 的动作条件化双潜在状态世界模型内核。Qwen2.5 只作为可冻结的语义骨干；患者世界模型（P-WM）和临床过程世界模型（C-WM）用独立的高斯 RSSM 学习潜在状态。核心预测由神经网络前向完成。

第一阶段用已知隐藏因素的合成患者验收学习机制。V2.0 把华疗体检数值列做成患者档案，说明在 `docs/conversion/hualiao_v2.md`。V2.1 用这 43 个概念做同期遮盖预训练，配置在 `configs/training/real_masked_v1.yaml`，说明在 `docs/conversion/hualiao_v2_1.md`。V2.1.1 在同一权重上做了向量化采样、预测接口和全量评估，说明在 `docs/conversion/hualiao_v2_1_1.md`。V2.1.2 在 GPU 上把同期训练延长到 30 轮，并比较了后验均值和概念校准，说明在 `docs/conversion/hualiao_v2_1_2.md`。V2.2 用这些权重学习相邻体检之间的观察性状态演化，说明在 `docs/conversion/hualiao_v2_2.md`。这一轮不加载 Qwen，也不训练临床过程世界模型。

## 环境

```powershell
D:\Apps\Miniconda\envs\llm\python.exe -m pytest
D:\Apps\Miniconda\envs\llm\python.exe scripts\validate_stage1.py
```

代理规则见 `AGENTS.md`。

## 骨干

```powershell
D:\Apps\Miniconda\envs\llm\python.exe scripts\download_backbone.py
D:\Apps\Miniconda\envs\llm\python.exe scripts\smoke_test.py --backbone
```

权重下载到 `models/Qwen2.5-1.5B`（Qwen2.5-1.5B Base）。合成世界模型训练默认不加载骨干。

## 训练

```powershell
D:\Apps\Miniconda\envs\llm\python.exe scripts\train.py --config configs\training\synthetic_v1.yaml
D:\Apps\Miniconda\envs\llm\python.exe scripts\evaluate.py --checkpoint runs\synthetic_v1\checkpoint.pt
```

M1 与 M3 共用 trajectory schema、编码器和预测头。差别在 `dual_world.py` 与 `unified_world.py`。

真实华疗访视的同期预训练：

```powershell
D:\Apps\Miniconda\envs\llm\python.exe scripts\train_real.py --stage all
D:\Apps\Miniconda\envs\llm\python.exe scripts\evaluate_real.py
D:\Apps\Miniconda\envs\llm-cuda\python.exe scripts\train_longitudinal.py --config configs\training\real_forecast_v22.yaml --stage full
```
