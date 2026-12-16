"""只为图 8 的 6 张案例图下载 2048 像素宽的 Mapillary 缩略图。
Global Streetscapes 的下载脚本（ualsg/global-streetscapes，code/download_imgs/download_jpegs_mapillary.py）
使用 image_thumbnail(image_id, 2048)，即数据集的分割结果在 2048 像素宽的图像上推理得到。
用法: python code/19_case_hires.py   输出 images_2048/<uuid>.jpg"""
import os, time, requests, pandas as pd
from common import ROOT
token = os.environ["MAPILLARY_TOKEN"]
out = ROOT / "images_2048"; out.mkdir(exist_ok=True)
cases = pd.read_csv(ROOT / "results/tables/T17_cases.csv").uuid
meta = pd.read_csv(ROOT / "data/main_sample.csv").set_index("uuid")
s = requests.Session()
for u in cases:
    f = out / f"{u}.jpg"
    if f.exists(): print("已存在", u); continue
    for i in range(3):
        try:
            r = s.get(f"https://graph.mapillary.com/{int(meta.loc[u, 'orig_id'])}", params={"fields": "thumb_2048_url", "access_token": token}, timeout=(10, 30))
            r.raise_for_status()
            img = s.get(r.json()["thumb_2048_url"], timeout=(10, 60)); img.raise_for_status()
            f.write_bytes(img.content); print("下载", u, len(img.content) // 1024, "KB"); break
        except Exception as e:
            print("重试", u, type(e).__name__, str(e)[:80].replace(token, "***")); time.sleep(3 * (i + 1))
