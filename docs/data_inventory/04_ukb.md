# UK Biobank 表格摘录

位置：`F:\Care-o_Data\UKB`，约 16.2 GB，20 个文件。这不是 UKB 评估中心的基线宽表。目录里是若干关联表，加上一份 Showcase 字段字典和一本本地手册 `UK Biobank 表格数据使用手册2.0.pdf`。

`field.csv` 有 9,561 行、29 列，描述的是 Showcase 里的字段定义（`field_id`、`title`、`value_type`、`units`、`main_category`、`num_participants`、`item_count` 等），不是这 9,561 个字段的测量值。字典里单个字段的 `num_participants` 大约 50 万，那是 UKB 队列规模，不是本目录 CSV 的行数。

参与者键是 `Participant ID`。样例里已换成 `[REDACTED_ID]`。表和表之间用它连接；住院子表再用 `dnx_hesin_id` 连回 `hesin.csv`。

没有 train / calibration / test 字段。

## 各表

| 文件 | 行数 | 列数 | 人数 | 内容 | 时间 |
| --- | --- | --- | --- | --- | --- |
| `covid19_result_england.csv` | 759,349 | 9 | 247,165 | 采样日期、标本类型、实验室、结果、是否医院获得 | 2020-03-16 ~ 2022-09-26 |
| `covid19_result_scotland.csv` | 44,710 | 6 | 13,593 | 采样日期、机构、结果 | 2020-02-11 ~ 2021-09-30 |
| `covid19_result_wales.csv` | 40,924 | 7 | 12,354 | 采样日期、标本、患者类型、结果 | 2020-01-13 ~ 2022-12-12 |
| `death.csv` | 44,559 | 6 | 44,499 | 死亡日期、来源地区、数据格式 | 2006-05-10 ~ 2022-12-19 |
| `death_cause.csv` | 112,914 | 7 | 44,197 | 死因 ICD-10，用 `dnx_death_id` 连死亡记录，一人可多行 | 无日期列 |
| `gp_clinical.csv` | 118,246,444 | 8 | 230,055 | 全科 Read v2 / CTV3 编码和最多 3 个记录值 | 见下方日期哨兵 |
| `gp_registrations.csv` | 361,468 | 4 | 228,908 | 全科注册日、退册日、数据提供方 | 见下方日期哨兵 |
| `gp_scripts.csv` | 56,216,350 | 8 | 222,073 | 处方日期、Read、BNF、dm+d、药名、数量 | 见下方日期哨兵 |
| `hesin.csv` | 4,175,963 | 43 | 447,954 | 住院 episode：起止、入院、出院、专科、来源 | episode 1991-04-18 ~ 2022-10-31 |
| `hesin_diag.csv` | 17,102,777 | 10 | 447,259 | 诊断 ICD-9 / ICD-10，挂在 `dnx_hesin_id` | 无自己的日期 |
| `hesin_oper.csv` | 8,640,751 | 13 | 446,140 | 手术 OPCS-3 / OPCS-4 和手术日期 | 1980-12-12 ~ 2022-10-31 |
| `hesin_critical.csv` | 37,346 | 31 | 26,008 | 重症时段 | 2008-05-01 ~ 2022-10-31 |
| `hesin_psych.csv` | 3,711,032 | 8 | 399,557 | 精神科拘留类别、日期、法律身份 | 拘留日期 2000-12-08 ~ 2017-03-20 |
| `hesin_maternity.csv` | 30,958 | 15 | 16,657 | 产前、分娩麻醉、产后住院、母亲年龄 | 首次产检 1990-08-01 ~ 2017-05-24 |
| `hesin_delivery.csv` | 33,234 | 14 | 16,656 | 孕周、分娩方式、婴儿性别和体重 | 无母亲事件日期 |
| `olink_instance_0.csv` | 52,704 | 1,464 | 52,704 | 一人一行的 Olink 蛋白，基线实例 | 无日期列 |
| `olink_instance_2.csv` | 1,173 | 1,464 | 1,173 | 同一蛋白面板的 instance 2 | 无日期列 |
| `olink_instance_3.csv` | 1,124 | 1,464 | 1,124 | 同一蛋白面板的 instance 3 | 无日期列 |

人数按 `Participant ID` 去重。Olink 三张表的行数等于人数，是宽表。其余是长表，一人多行。

## 字段里具体是什么

样例在 `samples/ukb_<表名>_rows.json`。Olink 只留了前几列蛋白和列名规则 `基因符号;蛋白名`，完整 1,463 个蛋白名在 `_ukb_tables.json` 的 `columns` 里，没有放整行蛋白值。

- **新冠。** 一行一次检测。英格兰列最多，有标本类型和是否医院获得。结果是文本，如 Negative。三国列名不完全一样，不能直接纵向拼接，要先对齐「日期、结果、地区」。
- **死亡。** `death.csv` 一行一次死亡来源记录，44,559 行对应 44,499 人，有少量重复。死因在 `death_cause.csv`，字段是死因分类和 ICD-10，用 `dnx_death_id` 连接。
- **全科。** `gp_clinical` 是 Read 码事件，不是实验室宽表。数值在 `Value recorded 1/2/3`，很多行只有编码没有数值。`gp_scripts` 是发药，药名是文本，另有 BNF 和 dm+d。`Data provider` 区分 England (TPP) 等来源。
- **住院。** `hesin.csv` 43 列是 episode 行政和临床过程：入院方式、来源、专科、出院去向、spell。诊断和手术拆在子表，一个 episode 多行。ICD-9 和 ICD-10 分列，旧记录可能只有 ICD-9。
- **Olink。** 除 `Participant ID` 外都是蛋白定量。instance 0 有 52,704 人，后两个实例各一千出头。没有在表内写抽血日期，实例号本身就是重复测量的时点。

## 日期里的哨兵

全科三张表的日期列，字符串最大值不是日期，而是说明文字：`Code has event date matching participant's date of birth`。最小值仍是真实日期，例如临床事件从 1938-01-01 起，其中包含早年的出生当天编码。使用前要把非 `YYYY-MM-DD` 的值改成缺失，再另行标记「日期等于出生日期」。

`hesin.csv` 里 `Waiting time for hospital admission` 的名字带 time，值是 `0` 到 `999` 的等待编码，不是时间戳。`Mother age on date of delivery` 是 27–54 的年龄，不是日期。

## 这个目录不能直接当成什么

- 没有评估中心问卷、体格、血液生化宽表。那些字段只在 `field.csv` 里有定义。
- 全科 23 万人、住院 44.8 万人、Olink 5.3 万人，是不同子集，不能假设每个参与者四类表都有。
- 一行不是一个人。预测下一步观察时，全科和住院要先变成按人、按时间排序的事件序列。
- 诊断码是记录里写下的 ICD/Read，不是事后裁定的金标准。
