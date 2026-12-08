"""
D-⑪：为「读字」任务生成高分辨率单字证据图（zoom3 / zoom4）

动机（实测）：
  · 现有 zoom 图宽仅 137~210 px、整栏高 586 px ⇒ 红框里的字只占很小一块
    ⇒ 多模态模型要先定位红框、再读字，两段任务叠加 ⇒ 读字准确率仅 14~26%
  · 单字独立裁切 + 放大，是字形识别模型最擅长的输入形态

做法：
  从 zoom_all 的红框坐标反推，切出红框内的字（或其上下各半格），
  去掉边框、白边，用 LANCZOS 放大到目标宽度。
"""
import os, sys, csv, json, collections
import numpy as np
from PIL import Image, ImageDraw

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
ZOOM = os.path.join(PACK, "zoom_all")
OUT = os.path.join(PACK, "zoom_hi")
os.makedirs(OUT, exist_ok=True)


def load_boxes():
    """zoom 图的红框是画上去的 ⇒ 用红色像素定位"""
    return None


def build():
    rows = list(csv.DictReader(open(os.path.join(PACK, "items_zoom.tsv"), encoding="utf-8"),
                                delimiter="\t"))
    ok = 0
    fail = 0
    meta = []
    for r in rows:
        iid = int(r["id"])
        zp = r["zoom"]
        if not zp:
            fail += 1
            continue
        src = os.path.join(BASE, zp.replace("/", os.sep))
        if not os.path.exists(src):
            fail += 1
            continue
        im = Image.open(src).convert("RGB")
        a = np.array(im)
        red = (a[:, :, 0] > 110) & (a[:, :, 1] < 90) & (a[:, :, 2] < 90)
        ys, xs = np.where(red)
        if len(ys) < 20:
            fail += 1
            continue
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        # 裁红框内的字（去掉红线本身：内缩 2px）
        pad = 3
        y0 = min(y0 + pad, im.height - 1)
        y1 = max(y1 - pad, 0)
        x0 = min(x0 + pad, im.width - 1)
        x1 = max(x1 - pad, 0)
        if y1 - y0 < 8 or x1 - x0 < 8:
            fail += 1
            continue
        crop = im.crop((x0, y0, x1 + 1, y1 + 1)).convert("L")
        # 去白边
        m = np.array(crop) < 200
        if m.sum() < 20:
            fail += 1
            continue
        yy, xx = np.where(m)
        crop = crop.crop((xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
        # 放大到宽 480（保持比例），白底
        W = 480
        h = max(1, int(crop.height * W / crop.width))
        big = crop.resize((W, h), Image.LANCZOS)
        canvas = Image.new("L", (W + 40, h + 40), 255)
        canvas.paste(big, (20, 20))
        op = os.path.join(OUT, "h_%05d.png" % iid)
        canvas.save(op)
        meta.append((iid, os.path.relpath(op, BASE).replace("\\", "/")))
        ok += 1
    print("成功 %d｜失败 %d" % (ok, fail))
    with open(os.path.join(PACK, "zoom_hi.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "img"])
        for iid, p in meta:
            w.writerow([iid, p])
    print("写出 zoom_hi.tsv")


if __name__ == "__main__":
    build()
