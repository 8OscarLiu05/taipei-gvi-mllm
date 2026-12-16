"""第二个语义分割基准：SegFormer（Cityscapes 微调权重），在本机 CPU 上运行。
用来衡量"两个分割模型之间本身差多少"，为大模型与 Mask2Former 的差异提供参照尺度。
Cityscapes 类别中 vegetation（id 8）对应乔灌木，terrain（id 9）对应草地与裸土，与 Mask2Former 的两种口径一一对应。
用法: python code/13_segformer.py <样本csv> [模型名]   结果追加写入 results/segformer_<模型>.csv，可断点续跑。"""
import sys, time, torch, numpy as np, pandas as pd
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
from common import ROOT

csv = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
tag = name.split("/")[-1].split("-finetuned")[0]
out = ROOT / f"results/segformer_{tag}.csv"
torch.set_num_threads(max(1, torch.get_num_threads()))
proc = SegformerImageProcessor.from_pretrained(name)
model = SegformerForSemanticSegmentation.from_pretrained(name).eval()
VEG, TER = model.config.label2id["vegetation"], model.config.label2id["terrain"]
done = set(pd.read_csv(out).uuid) if out.exists() else set()
todo = [u for u in pd.read_csv(ROOT / csv).uuid if u not in done and (ROOT / f"images/{u}.jpg").exists()]
print(f"{tag}: 待处理 {len(todo)} 张，已完成 {len(done)} 张；vegetation={VEG}, terrain={TER}", flush=True)
f = out.open("a", encoding="utf-8")
if not done: f.write("uuid,sf_veg,sf_terrain,seconds\n")
t_all = time.time()
for i, u in enumerate(todo, 1):
    t0 = time.time()
    img = Image.open(ROOT / f"images/{u}.jpg").convert("RGB")
    with torch.no_grad():
        # 保持原图分辨率推理（宽 1024），再把输出上采样回原图大小后逐像素取类别
        inputs = proc(images=img, return_tensors="pt", do_resize=False)
        logits = model(**inputs).logits
        logits = torch.nn.functional.interpolate(logits, size=img.size[::-1], mode="bilinear", align_corners=False)
        lab = logits.argmax(1)[0].numpy()
    f.write(f"{u},{(lab == VEG).mean() * 100:.4f},{(lab == TER).mean() * 100:.4f},{time.time() - t0:.2f}\n"); f.flush()
    if i % 50 == 0 or i == 1:
        print(f"{tag}: {i}/{len(todo)}，平均 {(time.time() - t_all) / i:.2f} 秒/张", flush=True)
f.close(); print("完成", flush=True)
