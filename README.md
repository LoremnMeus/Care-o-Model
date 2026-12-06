# Care-o Model

Care-o 的动作条件化双潜在状态世界模型内核。Qwen2.5 只作为可冻结的语义骨干；患者世界模型（P-WM）和临床过程世界模型（C-WM）用独立的高斯 RSSM 学习潜在状态。核心预测由神经网络前向完成。

第一阶段用已知隐藏因素的合成患者验收学习机制。UKB 和真实医患对话不在这一阶段接入。V2.0 只把华疗体检的数值列做成患者档案，说明在 `docs/conversion/hualiao_v2.md`，尚未进入训练。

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
