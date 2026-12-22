"""在同一台普通笔记本电脑（无独立显卡，CPU 推理）上给两个分割模型计时，用于论文 4.4 节的三类方法成本比较。
从分析样本中随机抽 50 张（种子 0），逐张推理，前 3 张作预热不计入；输出 results/tables/T28_seg_timing.csv。
用法: python code/27_seg_timing.py（运行时不要同时跑其他任务）"""
import time, platform, pandas as pd, torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation, SegformerForSemanticSegmentation
from common import ROOT
ids = pd.read_csv(ROOT / "results/analysis_wide.csv").uuid.sample(53, random_state=0)
rows = []
def bench(name, load, infer):
    t = time.time(); proc, model = load(); t_load = time.time() - t; ts = []
    for u in ids:
        t = time.time(); img = Image.open(ROOT / f"images/{u}.jpg").convert("RGB")
        with torch.no_grad(): infer(proc, model, img)
        ts.append(time.time() - t)
    s = pd.Series(ts[3:]); n = sum(p.numel() for p in model.parameters()) / 1e6
    rows.append(dict(模型=name, 张数=len(s), 每张均值_s=s.mean(), 每张中位_s=s.median(), P90_s=s.quantile(.9), 每千张_小时=s.mean() / 3.6, 参数量_百万=n, 加载_s=t_load, 线程=torch.get_num_threads()))
def m2f(p, m, img):
    i = p(images=img, return_tensors="pt"); o = m(pixel_values=i["pixel_values"], pixel_mask=i["pixel_mask"])
    p.post_process_instance_segmentation(o, target_sizes=[img.size[::-1]], threshold=0.25)
def sf(p, m, img):
    i = p(images=img, return_tensors="pt", do_resize=False); l = m(**i).logits
    torch.nn.functional.interpolate(l, size=img.size[::-1], mode="bilinear", align_corners=False).argmax(1)
A = "facebook/mask2former-swin-large-mapillary-vistas-panoptic"; B = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
bench("Mask2Former", lambda: (AutoImageProcessor.from_pretrained(A), Mask2FormerForUniversalSegmentation.from_pretrained(A).eval()), m2f)
bench("SegFormer-B5", lambda: (AutoImageProcessor.from_pretrained(B), SegformerForSemanticSegmentation.from_pretrained(B).eval()), sf)
t = pd.DataFrame(rows).round(3); t.to_csv(ROOT / "results/tables/T28_seg_timing.csv", index=False, encoding="utf-8-sig"); print(platform.processor()); print(t.to_string())
