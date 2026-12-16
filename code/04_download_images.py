"""通过 Mapillary Graph API v4 下载街景图（1024 像素宽缩略图），带超时与重试。
用法: python code/04_download_images.py data/pilot_sample.csv
如本机需走代理，可在 .env 中设置 HTTPS_PROXY=http://127.0.0.1:端口"""
import sys, os, time, requests, pandas as pd
from common import ROOT
token = os.environ["MAPILLARY_TOKEN"]
out = ROOT / "images"; out.mkdir(exist_ok=True)
df = pd.read_csv(ROOT / sys.argv[1])
s = requests.Session()
def get(url, **kw):
    for i in range(3):
        try:
            r = s.get(url, timeout=(10, 30), **kw); r.raise_for_status(); return r
        except Exception as e:
            err = e; time.sleep(2 * (i + 1))
    raise err
from concurrent.futures import ThreadPoolExecutor
def one(r):
    f = out / f"{r.uuid}.jpg"
    if f.exists(): return True
    try:
        url = get(f"https://graph.mapillary.com/{int(r.orig_id)}", params={"fields": "thumb_1024_url", "access_token": token}).json()["thumb_1024_url"]
        f.write_bytes(get(url).content); return True
    except Exception as e:
        print("失败", r.uuid, type(e).__name__, str(e)[:100].replace(token, "***"), flush=True); return False
ok = fail = 0
with ThreadPoolExecutor(4) as ex:   # 4 线程并发，对 Mapillary 保持温和的请求频率
    for i, res in enumerate(ex.map(one, [r for _, r in df.iterrows()]), 1):
        ok += res; fail += (not res)
        if i % 100 == 0: print(f"进度 {i}/{len(df)}", flush=True)
print(f"成功 {ok}，失败 {fail}")
