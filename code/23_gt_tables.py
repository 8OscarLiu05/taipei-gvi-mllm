"""4.4 节的补充统计与论文表格（先运行 21_gt_analysis.py、21_gt_analysis.py first 与 22_gt_points.py）。
T24 缺绿图片筛选：各方法与人工参照在绿视率最低 25% 图片上的 Jaccard 系数。
T25 网格点层面：Mask2Former 判为植被的点中人工未标的比例，按所在网格单元的亮度分段，夜间与非夜间分开；夜间同时给出首次标注与提亮重标两种结果。
T26 夜间 30 张图片两次标注的逐图对照。
同时把表 11、表 12、附表 2 的 Markdown 写入 results/tables/gt_paper_tables.md，供论文直接使用。"""
import json, numpy as np, pandas as pd
from analysis_common import *

T = ROOT / "results/tables"
x = pd.read_csv(ROOT / "results/analysis_gt.csv"); x["night"] = x.stratum == "夜间"
M = {"Mask2Former": "seg_veg", "SegFormer-B5": "sf_veg", **{MODELS[k]: f"{k}_ts" for k in MODELS}}
rows = []
for sn, d in [("全部", x), ("非夜间", x[~x.night])]:
    base = set(d.index[d.gt_ts <= d.gt_ts.quantile(.25)])
    for m, c in M.items():
        s = set(d.index[d[c] <= d[c].quantile(.25)]); rows.append(dict(样本=sn, 方法=m, 人工最低25pct图片数=len(base), Jaccard=len(s & base) / len(s | base)))
t24 = pd.DataFrame(rows); t24.round(4).to_csv(T / "T24_gt_screening.csv", index=False, encoding="utf-8-sig"); print(t24.round(3).to_string())

# ---------- T25 ----------
p = pd.read_csv(ROOT / "results/gt_points.csv").rename(columns={"人工": "首次"}); p = p.merge(x[["uuid", "cell50"]], on="uuid"); p["夜间"] = p.情境 == "夜间"
B = {r["uuid"]: r["labels"] for r in map(json.loads, open(ROOT / "results/gt_annotations_night_bright.jsonl", encoding="utf-8"))}
p["最终"] = [B[u][j] if u in B else v for u, j, v in zip(p.uuid, p.点, p.首次)]
v = p[p.分割类别 == 30].copy(); rows = []
v["亮度段"] = pd.cut(v.单元亮度, [-1, 15, 30, 60, 256], labels=["<15", "15~30", "30~60", "≥60"], right=False)
for night, ver in [(False, "首次"), (True, "首次"), (True, "最终")]:
    d = v[v.夜间 == night].reset_index(drop=True); d["漏"] = (d[ver] == 0).astype(float)
    lo, hi = cluster_boot(d, lambda q: {"m": q.漏.mean()}, B=500)
    rows.append(dict(夜间=night, 标注={"首次": "首次", "最终": "提亮重标"}[ver], 亮度段="全部", 点数=len(d), 图片数=d.uuid.nunique(), 人工未标比例=d.漏.mean(), lo=lo.m, hi=hi.m))
    for k, q in d.groupby("亮度段", observed=True): rows.append(dict(夜间=night, 标注=rows[-1]["标注"], 亮度段=k, 点数=len(q), 图片数=q.uuid.nunique(), 人工未标比例=q.漏.mean()))
t25 = pd.DataFrame(rows); t25.round(4).to_csv(T / "T25_gt_points.csv", index=False, encoding="utf-8-sig"); print(t25.round(3).to_string())
for ver in ["首次", "最终"]:
    h = p[p[ver] == 1]; print(ver, "人工标为乔灌木而分割未判为 Vegetation 的比例", h.groupby("夜间").apply(lambda q: (q.分割类别 != 30).mean(), include_groups=False).round(3).to_dict())

# ---------- T26 两次夜间标注 ----------
f = pd.read_csv(ROOT / "results/analysis_gt_first.csv"); n = x[x.night][["uuid", "gt_ts", "gt_all", "seconds"]].merge(f[["uuid", "gt_ts", "gt_all", "seconds"]], on="uuid", suffixes=("_重标", "_首次"))
q = p[p.夜间]; add = q[(q.首次 == 0) & (q.最终 > 0)]; rem = q[(q.首次 > 0) & (q.最终 == 0)]
n["新增点"] = n.uuid.map(add.groupby("uuid").size()).fillna(0); n["取消点"] = n.uuid.map(rem.groupby("uuid").size()).fillna(0)
n.round(3).to_csv(T / "T26_gt_night_relabel.csv", index=False, encoding="utf-8-sig")
print("夜间乔灌木均值 首次/重标", n.gt_ts_首次.mean().round(2), n.gt_ts_重标.mean().round(2), "全部植被", n.gt_all_首次.mean().round(2), n.gt_all_重标.mean().round(2), "| 变化超过 5 个百分点的图片", (n.gt_ts_重标 - n.gt_ts_首次).abs().gt(5).sum(), "其中升高", (n.gt_ts_重标 - n.gt_ts_首次).gt(5).sum())
print("新增点", len(add), "取消点", len(rem), "新增点亮度中位数", add.单元亮度.median(), "两次都标的点", q[(q.首次 > 0) & (q.最终 > 0)].单元亮度.median(), "新增点中分割也判为植被(Veg/Terrain)", round(add.分割类别.isin([30, 29]).mean(), 3))

# ---------- 论文表格 ----------
a = pd.read_csv(T / "T18_gt_accuracy.csv"); a = a[a.口径 == "乔灌木"].set_index(["样本", "方法"]); cal = pd.read_csv(T / "T21_gt_calibration.csv")
f2 = lambda v: f"{v:.2f}".replace("-", "−"); s2 = lambda v: f"{v:+.2f}".replace("-", "−")
out = ["表 11", "", "| 样本 | 方法 | MAE/百分点 | 平均偏差/百分点 | CCC |", "|---|---|---|---|---|"]
NAME = {"全部": "全部（199）", "非夜间": "非夜间（169）", "夜间": "夜间（30）"}
for sn in NAME:
    for k, m in enumerate(M):
        z = a.loc[(sn, m)]
        out.append(f"| {NAME[sn] if k == 0 else ''} | {m} | {f2(z.MAE)} [{f2(z.MAE_lo)}, {f2(z.MAE_hi)}] | {s2(z.偏差)} [{f2(z.偏差_lo)}, {f2(z.偏差_hi)}] | {z.CCC:.3f} [{z.CCC_lo:.3f}, {z.CCC_hi:.3f}] |")
out += ["", "表 12", "", "| 方法 | 斜率 | 截距 | 校准前 MAE | 校准后 MAE | 校准前 CCC | 校准后 CCC |", "|---|---|---|---|---|---|---|"]
for r in cal[(cal.口径 == "乔灌木") & (cal.样本 == "全部")].itertuples():
    out.append(f"| {r.方法} | {r.斜率:.3f} | {f2(r.截距)} | {f2(r.校准前MAE)} | {f2(r.校准后MAE)} | {r.校准前CCC:.3f} | {r.校准后CCC:.3f} |")
a1 = pd.read_csv(T / "T18_gt_accuracy_first.csv"); a1 = a1[a1.口径 == "乔灌木"].set_index(["样本", "方法"])
S = ["白天常规", "雨天", "眩光", "黄昏黎明"]
out += ["", "附表 2", "", "| 方法 | " + " | ".join(f"{s}（{int(a.loc[(s, 'Mask2Former')].n)}）" for s in S) + " | 夜间重标（30） | 夜间首次（30） |", "|---|" + "---|" * 6]
for m in M: out.append(f"| {m} | " + " | ".join(f"{f2(a.loc[(s, m)].MAE)} / {s2(a.loc[(s, m)].偏差)}" for s in S) + " | " + " | ".join(f"{f2(z.MAE)} / {s2(z.偏差)}" for z in (a.loc[("夜间", m)], a1.loc[("夜间", m)])) + " |")
(T / "gt_paper_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
