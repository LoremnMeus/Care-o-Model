# Care-o Model 项目规则

本仓库只实现 Care-o 的双世界模型内核。手稿语义、Python 解释器和 Git 代理规则不在这里重写，按下面的路径回源。

## 环境回源

- Python 只用 `D:\Apps\Miniconda\envs\llm\python.exe`（`conda activate llm`）。不要用 base，也不要依赖裸命令 `python`。解释器约定写在 `D:\DeepDM\Care-o\AGENTS.md`。
- GitHub 连接与代理规则以 `D:\Apps\Steam\steamapps\common\The Binding of Isaac Rebirth\mods\Qing_remaster\AGENTS.md` 为准。参考目录名是 `Qing_remaster`。
- push 或访问 GitHub / Hugging Face 前，读取 `HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings` 的 `ProxyEnable`、`ProxyServer` 和 `AutoConfigURL`，并确认该端口正在监听。不得猜端口，也不得为一次命令永久修改全局或仓库 Git proxy。
- 对 HTTPS remote，在单次命令中同时传入 `http.proxy` 与 `https.proxy`。push 失败时区分代理未监听、鉴权错误和 non-fast-forward。

## 仓库边界

- 本仓库远程只用于 `https://github.com/LoremnMeus/Care-o-Model`。
- 不从 `D:\DeepDM\Care-o` 拷贝病例、音频、问诊原文或手稿里已经写上的性能数字。新模型必须重新训练。
- 模型权重位于 `models/`，默认骨干是 `models/Qwen2.5-1.5B`。权重不提交。
- 模拟更新不得写回持久状态。临床对错监督不属于 P-WM 或 C-WM 的损失。
- 真实病例写在 `F:\Care-o_Data\careo_processed\`。Git 只接收概念表、转换代码、聚合统计和合成样例，不接收原始标识、密钥或患者档案。
