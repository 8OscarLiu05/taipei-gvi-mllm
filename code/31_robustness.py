"""第 12 轮的补充核查（只用已有结果，不调用 API）。先运行 21、28 号脚本。
T33 单次调用（第 1 次）相对人工参照的 MAE 与置信区间，用于表 5 和图 5，使费用与误差同为 1 次调用的口径。
T34 排序能力：各方法与人工参照的 Spearman rho，及其与 Mask2Former 之差的置信区间；另按分割绿视率分档计算与分割参照的 rho。
T35 观测点误判中紧邻（周围 8 个网格点）人工植被点的比例，以及把这类误判视为正确后的查准率。
T36 网格计点的抽样误差：SegFormer-B5 掩膜在 384 个点上的占比与整图像素占比之差。
自助法：50 m 网格为单元，B=500，随机种子 0。用法: python code/31_robustness.py"""
import json, numpy as np, pandas as pd
from analysis_common import *
T = ROOT / "results/tables"
def out(d, name): d.to_csv(T / f"{name}.csv", index=False, encoding="utf-8-sig"); print(f"\n{name}\n{d.round(3).to_string()}")
x = pd.read_csv(ROOT / "results/analysis_gt.csv"); w = pd.read_csv(ROOT / "results/analysis_wide.csv")
sf = pd.read_csv(ROOT / "results/analysis_segformer.csv").set_index("uuid").sf_veg
x["sf"] = x.uuid.map(sf); w["sf"] = w.uuid.map(sf)
rho = lambda a, b: a.corr(b, method="spearman")

rows = []
for k, m in MODELS.items():
    f = lambda d: {"m": (d[f"{k}_ts_r0"] - d.gt_ts).abs().mean()}
    lo, hi = cluster_boot(x, f, B=500); rows.append(dict(方法=m, n=len(x), 单次MAE=f(x)["m"], MAE_lo=lo.m, MAE_hi=hi.m, 三次均值MAE=(x[f"{k}_ts"] - x.gt_ts).abs().mean()))
out(pd.DataFrame(rows), "T33_single_call_accuracy")

rows = []; bins = pd.cut(w.seg_veg, [-1, 5, 15, 30, 101], labels=GVI_BINS)
for m, c in {"Mask2Former": "seg_veg", "SegFormer-B5": "sf", **{MODELS[k]: f"{k}_ts" for k in MODELS}}.items():
    f = lambda d: {"m": rho(d[c], d.gt_ts) - rho(d.seg_veg, d.gt_ts)}
    lo, hi = cluster_boot(x, f, B=500)
    rows.append(dict(方法=m, 对人工rho=rho(x[c], x.gt_ts), 减Mask2Former_lo=lo.m, 减Mask2Former_hi=hi.m, **{f"对分割rho_{b}": rho(w[c][bins == b], w.seg_veg[bins == b]) for b in GVI_BINS}))
out(pd.DataFrame(rows), "T34_ranking")

g = pd.read_csv(ROOT / "results/gt_points.csv").rename(columns={"点": "i"}); q = pd.read_csv(ROOT / "results/points_merged.csv")
B = {r["uuid"]: r["labels"] for r in map(json.loads, open(ROOT / "results/gt_annotations_night_bright.jsonl", encoding="utf-8"))}
g["ref"] = [B[u][j] if u in B else v for u, j, v in zip(g.uuid, g.i, g.人工)]; near = {}
for u, d in g.groupby("uuid"):
    p = np.pad((d.sort_values("i").ref.values == 1).reshape(16, 24), 1)
    near[u] = np.any([p[1 + a:17 + a, 1 + b:25 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], axis=0).ravel()
q["near"] = [near[u][i] for u, i in zip(q.uuid, q.i)]; rows = []
for m in ["Mask2Former", "SegFormer-B5", *MODELS.values()]:
    p = q[m] == 1; fp = p & (q.ref != 1)
    rows.append(dict(方法=m, 查准率=(q.ref[p] == 1).mean(), 误判紧邻植被比例=q.near[fp].mean(), 放宽后查准率=q.near[p].mean(), 误判中边缘占比=q.edge[fp].mean(), 误判中人工标草地=(q.ref[fp] == 2).mean()))
out(pd.DataFrame(rows), "T35_points_tolerance")

s = pd.read_csv(ROOT / "results/gt_points_segformer.csv"); p = (s.cls == 8).groupby(s.uuid).mean() * 100; d = p - sf.loc[p.index]; mid = sf.loc[p.index].between(12, 30)
out(pd.DataFrame([dict(范围="全部", n=len(d), 平均绝对差=d.abs().mean(), 标准差=d.std()), dict(范围="占比 12%～30%", n=mid.sum(), 平均绝对差=d[mid].abs().mean(), 标准差=d[mid].std())]), "T36_grid_error")
