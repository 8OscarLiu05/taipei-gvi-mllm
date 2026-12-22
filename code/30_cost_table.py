"""三类方法处理千张图像的成本（论文表 5）。先运行 10、21、27、31 号脚本。不调用任何 API。
接口时间：并发耗时按 10 分钟分段统计有效返回数（豆包主要为 8 路并发，GLM 为 4 路），取中位数折算；逐张耗时按平均响应时间折算。
大模型的费用与 MAE 均为 1 次调用的口径（T33）。回本张数：部署分割模型每投入 100 元，需处理多少张才能由接口费与电费之差收回。
人工时间：标注工具记录的每张停留时间，剔除超过 10 分钟的图片后取均值。输出 results/tables/T32_cost_three_methods.csv。"""
import json, pandas as pd
from analysis_common import *
T = ROOT / "results/tables"; W, P = 65, 0.6                     # 整机功率（W）、电价（元/kWh）
A = pd.read_csv(T / "T18_gt_accuracy.csv"); A = A[(A.样本 == "全部") & (A.口径 == "乔灌木")].set_index("方法").MAE
A1 = pd.read_csv(T / "T33_single_call_accuracy.csv").set_index("方法").单次MAE
C0 = pd.read_csv(T / "T6_cost.csv").set_index("模型"); C = C0.每千张费用_元; S = pd.read_csv(T / "T28_seg_timing.csv").set_index("模型").每千张_小时
s = pd.Series({r["uuid"]: r["seconds"] for r in map(json.loads, open(ROOT / "results/gt_annotations.jsonl", encoding="utf-8"))})   # 首轮标注，重复保存取最后一次
k = s <= 600
rows = [dict(方法="人工网格计点", 每千张费用_元=None, 每千张_小时=s[k].mean() / 3.6, MAE=None, 备注=f"{len(s)} 张，剔除 {(~k).sum()} 张，中位 {s.median()} s")]
rows += [dict(方法=m, 每千张费用_元=S[m] * W / 1000 * P, 每千张_小时=S[m], MAE=A[m], 备注="电费估算") for m in S.index]
for f, m in MODELS.items():
    L = [json.loads(l) for l in open(ROOT / f"results/vlm_{f}.jsonl", encoding="utf-8")]
    t = pd.to_datetime(pd.Series([r["ts"] for r in L if not r.get("error")])); n = t.dt.floor("10min").value_counts()
    rows.append(dict(方法=m, 每千张费用_元=C[m], 每千张_小时=1000 / (n.median() * 6), 逐张调用_小时=C0.平均耗时_秒[m] / 3.6, MAE=A1[m],
                     每100元部署投入的回本张数=round(1e5 / (C[m] - S["Mask2Former"] * W / 1000 * P)), 备注=f"{len(n)} 个 10 分钟段"))
d = pd.DataFrame(rows).round(3); d.to_csv(T / "T32_cost_three_methods.csv", index=False, encoding="utf-8-sig"); print(d.to_string())
