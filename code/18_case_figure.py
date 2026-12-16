"""典型案例图（图 8）。
1. 选图：按事先固定的 6 条规则，在满足条件的图片中以固定随机种子各抽 1 张，不人工挑选。
2. 分割：在本地对选中的图片运行与 Global Streetscapes 数据集相同的权重
   facebook/mask2former-swin-large-mapillary-vistas-panoptic，后处理与数据集脚本一致
   （post_process_instance_segmentation，threshold=0.25），得到植被与地面掩膜，并与数据集记录的植被占比对照。
3. 作图：每行一张图片，依次为原图、植被掩膜叠加图、各方法估计值。
用法: python code/18_case_figure.py   输出 figures/fig8_cases.*、results/tables/T17_cases.csv"""
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
from fig_style import *

SEED = 20261209
w = pd.read_csv(ROOT / "results/analysis_wide.csv")
sf = pd.read_csv(ROOT / "results/analysis_segformer.csv")
w = w.merge(sf[["uuid", "sf_veg"]], on="uuid")
for k in MODEL_KEYS: w[f"e_{k}"] = w[f"{k}_ts"] - w.seg_veg
over3 = w[["e_doubao_pro", "e_glm_flash", "e_glm_54"]].mean(axis=1)
maxabs = w[[f"e_{k}" for k in MODEL_KEYS]].abs().max(axis=1)
rules = [
    ("豆包 2.1 Pro 高估最大", w.e_doubao_pro >= w.e_doubao_pro.quantile(0.9)),
    ("高档中豆包 2.1 Lite 低估最大", (w.gvi_bin == "高") & (w.e_doubao_lite <= w[w.gvi_bin == "高"].e_doubao_lite.quantile(0.1))),
    ("中档中三个模型高估最大", (w.gvi_bin == "中") & (over3 >= over3[w.gvi_bin == "中"].quantile(0.9))),
    ("夜间两分割模型差异最大", (w.stratum == "夜间") & ((w.sf_veg - w.seg_veg).abs() >= (w.sf_veg - w.seg_veg).abs()[w.stratum == "夜间"].quantile(0.9))),
    ("四个模型偏差均小（对照）", (w.seg_veg >= 5) & (maxabs <= maxabs[w.seg_veg >= 5].quantile(0.1))),
    ("全样本随机抽取", pd.Series(True, index=w.index)),
]
rng = np.random.default_rng(SEED); picked = []
for name, m in rules:
    pool = w[m & ~w.uuid.isin([p[1] for p in picked])]
    picked.append((name, pool.uuid.iloc[rng.integers(len(pool))], len(pool)))

# ---- 本地运行 Mask2Former（与数据集相同的权重与后处理）----
NAME = "facebook/mask2former-swin-large-mapillary-vistas-panoptic"
proc = AutoImageProcessor.from_pretrained(NAME); model = Mask2FormerForUniversalSegmentation.from_pretrained(NAME).eval()
VEG, TER = 30, 29
rows, masks = [], {}
for name, u, n_pool in picked:
    hi = ROOT / f"images_2048/{u}.jpg"   # 数据集在 2048 像素宽的缩略图上推理（见 19_case_hires.py），优先使用同分辨率图像
    img = Image.open(hi if hi.exists() else ROOT / f"images/{u}.jpg").convert("RGB")
    with torch.no_grad():
        inp = proc(images=img, return_tensors="pt")
        out = model(pixel_values=inp["pixel_values"], pixel_mask=inp["pixel_mask"])
    res = proc.post_process_instance_segmentation(out, target_sizes=[img.size[::-1]], threshold=0.25)[0]
    seg = res["segmentation"].int().numpy()
    lab = np.full(seg.shape, -1)
    for i, s_ in enumerate(res["segments_info"]): lab[seg == i] = int(s_["label_id"])
    valid = lab >= 0
    veg = (lab == VEG); ter = (lab == TER)
    masks[u] = (np.asarray(img), veg, ter)
    r = w[w.uuid == u].iloc[0]
    rows.append(dict(规则=name, 候选数=n_pool, uuid=u, 情境=r.stratum, 绿视率档=r.gvi_bin, 数据集分割参照=r.seg_veg,
                     本地分辨率=f"{img.size[0]}×{img.size[1]}", 本地Mask2Former=veg[valid].sum() / valid.sum() * 100, SegFormer=r.sf_veg,
                     **{MODEL_NAME[k]: r[f"{k}_ts"] for k in MODEL_KEYS}))
t = pd.DataFrame(rows); t.round(2).to_csv(ROOT / "results/tables/T17_cases.csv", index=False, encoding="utf-8-sig")
print(t.round(2).to_string())
print(t[["uuid"]].to_string())

# ---- 隐私处理 ----
# Mapillary 已自动模糊人脸与车牌。逐张人工检查后，3fc140df 中出租车车身喷涂的车牌号未被模糊，此处对该区域做高斯模糊。
from PIL import ImageFilter
REDACT = {"3fc140df-6905-46cd-a7f3-4ae2e0c9e48d": [(895, 512, 1024, 572), (685, 715, 750, 752)]}   # 以 1024 像素宽图像为基准的坐标
def redact(arr, u):
    im = Image.fromarray(arr); f = im.size[0] / 1024
    for box in REDACT.get(u, []):
        b = tuple(int(round(v * f)) for v in box)
        im.paste(im.crop(b).filter(ImageFilter.GaussianBlur(12 * f)), b[:2])
    return np.asarray(im)

def letterbox(arr, ratio=4 / 3, fill=1.0):
    """把图像上下补白到统一的 4:3，使各行图片尺寸一致；不裁剪、不拉伸。"""
    h, w_ = arr.shape[:2]; H = int(round(w_ / ratio))
    if H <= h: return arr
    top = (H - h) // 2; out = np.full((H, w_, 3), fill, dtype=float)
    out[top:top + h] = arr; return out

# ---- 作图：用固定的 cm 坐标放置各子图，保证每行的原图列、掩膜列和柱形列左边界与尺寸一致 ----
n = len(t_ := t_df) if False else len(t)
IW, IH = 3.6, 2.7                      # 图片子图宽、高（cm），统一为 4:3
X0, X1, XB, BW = 0.10, 3.95, 10.35, 5.05   # 原图列、掩膜列、柱形列的左边界与柱形宽（cm）
TOP, ROW, BOTTOM = 0.55, 3.45, 0.85    # 首行标题高度、行距、底部刻度区高度（cm）
FW, FH = 16.0, TOP + n * ROW + BOTTOM - (ROW - IH)
fig = plt.figure(figsize=(FW * CM, FH * CM))
def axcm(x, y, w_, h_): return fig.add_axes([x / FW, y / FH, w_ / FW, h_ / FH])
bars = [("分割参照", "数据集分割参照", SEG_COLOR, None), ("SegFormer-B5", "SegFormer", SEG2_COLOR, None)] +        [(MODEL_NAME[k], MODEL_NAME[k], MODEL_COLOR[k], MODEL_EDGE[k]) for k in MODEL_KEYS]
L = "abcdefghijklmnopqrstuvwxyz"
for i, r in t.iterrows():
    im, veg, ter = masks[r.uuid]
    im = redact(im, r.uuid).astype(float) / 255
    ov = im * 0.55 + 0.45
    ov[veg] = ov[veg] * 0.35 + np.array([0.0, 0.62, 0.45]) * 0.65
    ov[ter] = ov[ter] * 0.35 + np.array([0.90, 0.62, 0.0]) * 0.65
    yb = FH - TOP - IH - i * ROW
    a0, a1, a2 = axcm(X0, yb, IW, IH), axcm(X1, yb, IW, IH), axcm(XB, yb, BW, IH)
    a0.imshow(letterbox(im), aspect="auto"); a0.axis("off")
    a1.imshow(np.clip(letterbox(ov), 0, 1), aspect="auto"); a1.axis("off")
    a0.set_title(f"({L[3 * i]}) {r.规则}", loc="left", fontsize=FS_SMALL, pad=2)
    a1.set_title(f"({L[3 * i + 1]}) 掩膜，{r.情境}，本地 {r.本地Mask2Former:.1f}%", loc="left", fontsize=FS_SMALL, pad=2)
    vals = [r[c] for _, c, _, _ in bars]
    y = np.arange(len(bars))[::-1]
    a2.barh(y, vals, color=[c for _, _, c, _ in bars], edgecolor=[e or c for _, _, c, e in bars], lw=0.5, height=0.7)
    for yy, v in zip(y, vals): a2.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=FS_SMALL)
    a2.set_yticks(y); a2.set_yticklabels([b[0] for b in bars], fontsize=FS_SMALL); a2.set_xlim(0, 100); a2.set_ylim(-0.6, len(bars) - 0.4)
    a2.set_xticks([0, 50, 100]) if i == n - 1 else a2.set_xticks([])
    if i == n - 1: a2.set_xlabel("乔灌木占比/%")
    a2.grid(axis="y", visible=False); a2.tick_params(axis="y", length=0)
    a2.set_title(f"({L[3 * i + 2]}) 乔灌木占比/%", loc="left", fontsize=FS_SMALL, pad=2)
save(fig, "fig8_cases")
