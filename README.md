# 国产多模态大模型能否用于测量街道绿视率？——基于中国台北街景图像的检验

本仓库是课程论文的代码与数据，包含抽样、模型调用、人工标注、统计分析与制图代码，以及多模态大模型的原始输出和分析表格。

## 目录

| 路径 | 内容 |
|---|---|
| `code/` | 全部脚本 |
| `data/main_sample.csv` | 抽样清单，含图像编号、坐标、情境标签与分割参照值 |
| `data/downloaded_images.txt` | 成功下载的 2,881 张图像编号 |
| `results/vlm_*.jsonl` | 四个多模态大模型的逐次原始输出，含返回文本、token 用量与耗时 |
| `results/gt_annotations.jsonl` | 200 张人工参照标注（首次） |
| `results/gt_annotations_night_bright.jsonl` | 30 张夜间图像提亮后的重新标注，论文采用此结果 |
| `results/segformer_*.csv`、`gt_points.csv` | 第二个分割模型的结果、逐网格点对照 |
| `results/tables/` | 分析表格。文件编号 T1、T2 等是分析顺序，与论文中的表号不同 |
| `figures/` | 论文图 1～图 8 |

街景原图未收录，可用 `data/main_sample.csv` 中的编号通过 Mapillary API 重新下载。

## 环境与密钥

使用 Python 3.12，执行 `pip install -r requirements.txt` 安装依赖。`10`、`14`、`17`、`23` 号分析脚本可直接重跑，不需要密钥和原图；`21` 号需先下载图像，因为要计算画面亮度。下载图像或调用模型时，在根目录新建 `.env`：

```
MAPILLARY_TOKEN=
ARK_API_KEY=
ZHIPU_API_KEY=
```

## 脚本

均在根目录用 `python code/<脚本名>` 运行，文件开头有用法说明。

| 脚本 | 作用 |
|---|---|
| `01`～`03` | 读取城市元数据、比较候选研究区、预实验抽样 |
| `04` | 下载街景图像 |
| `05`、`06` | 调用多模态大模型、预实验评估 |
| `07`、`07b` | 正式分层抽样、人工样本空间去重 |
| `08`、`08b` | 人工网格计点标注工具、夜间图像提亮重标 |
| `09` | 统计调用费用 |
| `10`、`14`、`17` | 一致性、稳定性、情境、空间与成本分析，两个分割模型的比较，补充分析 |
| `13` | 运行 SegFormer-B5 |
| `21`～`23` | 准确性与校准、逐点对照、汇总表。`21` 需另加参数 `first` 再运行一次 |
| `11a`、`11`、`18`、`19` | 绘制论文各图 |

## 数据来源与许可

- Global Streetscapes（Hou 等，2024，https://doi.org/10.1016/j.isprsjprs.2024.06.023），CC BY-SA 4.0。`data/` 与 `results/` 中由其衍生的内容沿用 CC BY-SA 4.0。
- 街景图像 © Mapillary contributors，CC BY-SA 4.0。图 1 和图 8 含街景图像。
- 地图底图 © OpenStreetMap contributors。
