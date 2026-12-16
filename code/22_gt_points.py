"""网格点层面的人工标注与分割掩膜对照（论文 4.4 节，检验夜间漏标是否与局部过暗有关）。
对 199 张人工参照图片在本地运行 Mask2Former（与数据集相同的权重和后处理，图像为标注时所用的 1024 像素版本），
在 24×16 个网格点上读取是否为植被，并记录每个点所在网格单元的平均亮度（0—255）。
输出 results/gt_points.csv（每点一行，可断点续跑）。用法: python code/22_gt_points.py"""
import json, sys, time, numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
from common import ROOT

OUT = ROOT / "results/gt_points.csv"
ann = {}
for l in open(ROOT / "results/gt_annotations.jsonl", encoding="utf-8"):
    r = json.loads(l); ann[r["uuid"]] = r["labels"]
w = pd.read_csv(ROOT / "results/analysis_wide.csv").set_index("uuid")
ids = sorted([u for u in ann if u in w.index], key=lambda u: (w.stratum[u] != "夜间", u))     # 夜间图片先算
done = set(pd.read_csv(OUT).uuid) if OUT.exists() else set()
NAME = "facebook/mask2former-swin-large-mapillary-vistas-panoptic"
proc = AutoImageProcessor.from_pretrained(NAME); model = Mask2FormerForUniversalSegmentation.from_pretrained(NAME).eval()
t0 = time.time()
for n, u in enumerate([u for u in ids if u not in done], 1):
    img = Image.open(ROOT / f"images/{u}.jpg").convert("RGB"); W, H = img.size
    with torch.no_grad():
        inp = proc(images=img, return_tensors="pt"); out = model(pixel_values=inp["pixel_values"], pixel_mask=inp["pixel_mask"])
    res = proc.post_process_instance_segmentation(out, target_sizes=[(H, W)], threshold=0.25)[0]
    seg = res["segmentation"].int().numpy(); lab = np.full(seg.shape, -1)
    for i, s in enumerate(res["segments_info"]): lab[seg == i] = int(s["label_id"])
    gray = np.asarray(img.convert("L"), float); rows = []
    for j, v in enumerate(ann[u]):
        c, r = j % 24, j // 24
        x, y = int((c + .5) * W / 24), int((r + .5) * H / 16)
        cell = gray[int(r * H / 16):int((r + 1) * H / 16), int(c * W / 24):int((c + 1) * W / 24)]
        rows.append(dict(uuid=u, 情境=w.stratum[u], 点=j, 人工=v, 分割类别=lab[y, x], 单元亮度=round(cell.mean(), 2)))
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False, encoding="utf-8")
    print(f"{n} {u} {w.stratum[u]} 用时 {time.time() - t0:.0f}s", flush=True)
