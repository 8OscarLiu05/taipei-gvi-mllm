"""观测点尺度的准确性（论文 4.3 节）。先运行 22_gt_points.py（Mask2Former 点级类别）与 26_vlm_points.py main mark96（四个大模型）。
参照为人工网格计点（夜间用提亮重标）；六种方法在同一批图片、同样的 96 个观测点上比较，乔灌木为正类。
T29 各方法的查准率、查全率、F1、Kappa（95% 置信区间为 50 m 网格聚类自助法，B=500）。
T30 点级错误的位置：内部点（周围 8 个人工标注点同类）与边缘点的错误率。
T31 同一模型两种问法：直接报比例（第 1 次调用）与逐点判断后汇总，分别相对人工 384 点占比的误差，以及二者之间的差异。
用法: python code/28_points_analysis.py"""
import json, numpy as np, pandas as pd
from importlib import import_module
from analysis_common import *
P96 = import_module("26_vlm_points").P96
T = ROOT / "results/tables"; NC, NR = 24, 16
g = pd.read_csv(ROOT / "results/gt_points.csv").rename(columns={"点": "i"})
B = {r["uuid"]: r["labels"] for r in map(json.loads, open(ROOT / "results/gt_annotations_night_bright.jsonl", encoding="utf-8"))}
g["ref"] = [B[u][j] if u in B else v for u, j, v in zip(g.uuid, g.i, g.人工)]
g["Mask2Former"] = (g.分割类别 == 30).astype(int)

# SegFormer-B5 的点级类别（Cityscapes 8 = vegetation），结果缓存
C = ROOT / "results/gt_points_segformer.csv"
if not C.exists():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    N = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
    pr = AutoImageProcessor.from_pretrained(N); m = SegformerForSemanticSegmentation.from_pretrained(N).eval(); R = []
    for u in g.uuid.unique():
        im = Image.open(ROOT / f"images/{u}.jpg").convert("RGB"); W, H = im.size
        with torch.no_grad(): l = m(**pr(images=im, return_tensors="pt", do_resize=False)).logits
        s = torch.nn.functional.interpolate(l, size=(H, W), mode="bilinear", align_corners=False).argmax(1)[0].numpy()
        R += [dict(uuid=u, i=j, cls=s[int((j // NC + .5) * H / NR), int((j % NC + .5) * W / NC)]) for j in range(NC * NR)]
    pd.DataFrame(R).to_csv(C, index=False)
g = g.merge(pd.read_csv(C), on=["uuid", "i"]); g["SegFormer-B5"] = (g.cls == 8).astype(int)

# 内部点与边缘点
edge = {}
for u, d in g.groupby("uuid"):
    a = (d.sort_values("i").ref.values == 1).reshape(NR, NC); p = np.pad(a, 1, mode="edge")
    n = sum(np.roll(np.roll(p, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))[1:-1, 1:-1]
    edge[u] = ((n > 0) & (n < 9)).ravel()
g["edge"] = [edge[u][i] for u, i in zip(g.uuid, g.i)]

keep = {r * NC + c for c, r in P96}; q = g[g.i.isin(keep)].copy()
cost = {}
for k, nm in MODELS.items():
    L = [json.loads(l) for l in open(ROOT / f"results/points_{k}.jsonl", encoding="utf-8")]
    ok = {d["uuid"]: d for d in L if d["points"]}
    cost[nm] = (len(L), len(ok), np.mean([d["prompt_tokens"] for d in ok.values()]), np.mean([d["completion_tokens"] for d in ok.values()]))
    q[nm] = [ok[u]["points"].get(str(i), np.nan) if u in ok else np.nan for u, i in zip(q.uuid, q.i)]
bad = q.groupby("uuid")[list(MODELS.values())].apply(lambda d: d.isna().any().any()); q = q[~q.uuid.map(bad)].reset_index(drop=True)
x = pd.read_csv(ROOT / "results/analysis_gt.csv"); q = q.merge(x[["uuid", "cell50"]], on="uuid")
print("图片", q.uuid.nunique(), "点", len(q), "人工乔灌木点占比", (q.ref == 1).mean().round(4), cost)
METH = ["Mask2Former", "SegFormer-B5", *MODELS.values()]

def met(c):   # c: tp, fp, fn, tn
    tp, fp, fn, tn = c; n = c.sum(); po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return dict(一致率=po, 查准率=tp / (tp + fp), 查全率=tp / (tp + fn), F1=2 * tp / (2 * tp + fp + fn), Kappa=(po - pe) / (1 - pe))
def table(sub, pos=(1,), seg_all=False):
    rows = []
    for m in METH:
        p = sub[m].isin(pos) if m in MODELS.values() else sub[m] == 1; t = sub.ref.isin(pos)
        f = pd.DataFrame(dict(c=sub.cell50, tp=p & t, fp=p & ~t, fn=~p & t, tn=~p & ~t)).groupby("c").sum().values.astype(float)
        rng = np.random.default_rng(0); bs = pd.DataFrame([met(f[rng.integers(0, len(f), len(f))].sum(0)) for _ in range(500)])
        r = dict(方法=m, **met(f.sum(0)))
        for k in ("F1", "Kappa"): r[k + "_CI"] = f"[{bs[k].quantile(.025):.3f}, {bs[k].quantile(.975):.3f}]"
        rows.append(r)
    return pd.DataFrame(rows).round(3)
t29 = pd.concat([table(q).assign(样本="全部"), table(q[q.情境 != "夜间"]).assign(样本="非夜间"), table(q[q.情境 == "夜间"]).assign(样本="夜间"),
                 table(q, (1, 2)).assign(样本="全部（植被含草地，分割只计乔灌木）")])
t29.to_csv(T / "T29_points_accuracy.csv", index=False, encoding="utf-8-sig"); print(t29.to_string())
rows = []
for m in METH:
    e = (q[m] == 1) != (q.ref == 1)
    rows.append(dict(方法=m, 边缘点错误率=e[q.edge].mean(), 内部点错误率=e[~q.edge].mean(), 内部非植被误判率=e[~q.edge & (q.ref != 1)].mean(), 内部植被漏判率=e[~q.edge & (q.ref == 1)].mean(), 错误中边缘点占比=q.edge[e].mean()))
t30 = pd.DataFrame(rows).round(4); t30.to_csv(T / "T30_points_edge.csv", index=False, encoding="utf-8-sig"); print("边缘点占比", q.edge.mean().round(3)); print(t30.to_string())
y = x.set_index("uuid").loc[sorted(q.uuid.unique())]; sh = q.assign(ref=(q.ref == 1)).groupby("uuid"); rows = [dict(方法="人工（96 点子集）", 汇总MAE=(sh.ref.mean() * 100 - y.gt_ts).abs().mean())]
for m, c in {"Mask2Former": "seg_veg", "SegFormer-B5": "sf_veg", **{MODELS[k]: f"{k}_ts_r0" for k in MODELS}}.items():
    p = q.assign(v=q[m] == 1).groupby("uuid").v.mean() * 100; d = y[c]
    rows.append(dict(方法=m, 直接MAE=(d - y.gt_ts).abs().mean(), 直接偏差=(d - y.gt_ts).mean(), 汇总MAE=(p - y.gt_ts).abs().mean(), 汇总偏差=(p - y.gt_ts).mean(),
                     两种问法平均绝对差=(p - d).abs().mean(), 两种问法相关=p.corr(d), 差超过10点比例=((p - d).abs() > 10).mean()))
t31 = pd.DataFrame(rows).round(3); t31.to_csv(T / "T31_points_vs_direct.csv", index=False, encoding="utf-8-sig"); print(t31.to_string())
q.drop(columns=["人工", "单元亮度"]).to_csv(ROOT / "results/points_merged.csv", index=False, encoding="utf-8")
