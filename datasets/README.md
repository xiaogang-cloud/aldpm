# 数据集目录

仓库使用的本地数据统一放在本目录。数据本体不进入 Git；代码、当前配置和文档统一使用
`datasets/<数据集名>/...` 的仓库相对路径。

## 当前数据

| 目录 | 当前内容 | 本机大小 |
| --- | --- | ---: |
| `UA-DETRAC/` | 原始训练序列、原始 ZIP、固定 sequence split、YOLO labels 和 train/val manifests | 约 15 GB |
| `MIO-TCD/` | MIO-TCD Localization 下载归档；解压和派生目录由准备脚本在此目录内生成 | 约 3.5 GB |

UA-DETRAC 当前入口：

- 原始序列：`datasets/UA-DETRAC/train/`
- 固定训练 manifest：`datasets/UA-DETRAC/derived/manifests/train.jsonl`
- 固定验证 manifest：`datasets/UA-DETRAC/derived/manifests/val.jsonl`
- YOLO data YAML：`datasets/UA-DETRAC/derived/detrac.yaml`

MIO-TCD 当前入口：

- 下载包：`datasets/MIO-TCD/downloads/MIO-TCD-Localization.tar`
- 预期解压目录：`datasets/MIO-TCD/raw/MIO-TCD-Localization/`
- 预期二分类派生目录：`datasets/MIO-TCD/derived/car_vs_other_motor_vehicle/`

## 迁移说明

2026-09-01 将原根目录 `UA-DETRAC/` 和 `MIO-TCD/` 移入本目录。UA-DETRAC 已生成文件中的
本机绝对路径也已同步更新；内部 `derived/images/` 相对软链接随整个目录移动，目标仍然有效。
历史训练日志和历史服务器命令保留当时路径，不进行追溯性改写。
