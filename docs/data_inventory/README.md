# 本地训练数据盘点

这份目录给后续建模使用。它说明 `F:\Care-o_Data` 里四类来源各自是什么、样本单位是什么、字段里有什么，并给出去掉身份信息后的样例。原始表、压缩包和 CSV 留在本地，不进 Git。

盘点脚本是 `scripts/profile_local_sources.py`。计数以 2026-12-06 对本地文件的重新统计为准。

| 来源 | 本地位置 | 报告 |
| --- | --- | --- |
| 上海泥城社区队列 | `F:\Care-o_Data\training_data\nicheng_hualiao` 里基线、2016、2018 三份表 | [01_nicheng.md](01_nicheng.md) |
| 华疗体检库 | 同目录 `2015-202301理化数据终版黄珊整理.xlsx` | [02_hualiao.md](02_hualiao.md) |
| 线上医院问诊 | `F:\Care-o_Data\内科`、`眼科` 的 zip，以及已解析的 `training_ready` | [03_online_hospital.md](03_online_hospital.md) |
| UK Biobank 表格摘录 | `F:\Care-o_Data\UKB` | [04_ukb.md](04_ukb.md) |

`D:\DeepDM\Care-o\training_data` 已原样拷到 `F:\Care-o_Data\training_data`（589 个文件，约 234 MB）。线上医院大包和 UKB 本来就在 `F:\Care-o_Data`，不在这次拷贝里。

四类数据都没有 train / calibration / test 划分字段。划分要另做，不能从表现成读出来。

华疗数值列已经转成患者档案，规则和清洗后的计数见 [../conversion/hualiao_v2.md](../conversion/hualiao_v2.md)。档案本身在本地 `F:\Care-o_Data\careo_processed\v1`。

按关联键核查表整理后的病例、事件、决策和模型输出表见 [05_case_standardization.md](05_case_standardization.md)。行级表在本地 `F:\Care-o_Data\case_standard\v20261211`，不进 Git。

字段全集在 `catalogs/`。一条脱敏记录在 `samples/`。姓名、身份证、电话、详细地址已替换。样例里的检验值和问诊片段仍是真实字段内容，用来看类型，不是公开发布的病例。
