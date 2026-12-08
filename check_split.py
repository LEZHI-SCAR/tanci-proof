"""核验几何切分：把某栏的墨迹段与切分点可视化，标注每个单元文本。"""
import os, sys, json
import numpy as np
import cv2
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import make_final as M

OUT = r"D:\Program Files\WorkBuddy\bshtmp\layout"
os.makedirs(OUT, exist_ok=True)


def main():
    page_no = int(sys.argv[1])
    item_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    d = json.load(open(os.path.join(M.BASE, "ocr_cht", f"p{page_no:04d}.json"), encoding="utf-8"))
    it = d["items"][item_idx]
    rot = M.PageRenderer.get(page_no); H, W = rot.shape
    k = M.WORK_SCALE / M.CONF_SCALE
    x0 = int(it["rx0"] * k); x1 = int(it["rx1"] * k)
    y0 = int(it["ry0"] * k); y1 = int(it["ry1"] * k)
    strip = rot[y0:y1, x0:x1]
    prof = (strip < 150).sum(axis=0)
    runs = M.ink_runs(prof)
    gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
    thr = M.bimodal_threshold(gaps)
    units = M.split_units(strip, it["text"])
    print("OCR:", it["text"])
    print(f"runs={len(runs)} chars={len(it['text'])} thr={thr}")
    print("gaps desc:", sorted(gaps, reverse=True)[:12])
    # 可视化：在切分点画竖线
    vis = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
    for a, b in units:
        pass
    # 重新算切分点
    bounds = []
    st = 0
    for i, g in enumerate(gaps):
        if g >= thr:
            bounds.append(runs[i][1]); st = i + 1
    for x in bounds:
        cv2.line(vis, (x, 0), (x, vis.shape[0]), (0, 0, 255), 1)
    # 单元文本
    pos = 0
    for i, (t, n) in enumerate(units):
        if pos < len(it["text"]):
            xa = runs[pos][0] if pos < len(runs) else 0
            cv2.putText(vis, str(i), (min(xa, vis.shape[1] - 14), 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 160, 0), 1)
        pos += n
    cv2.imwrite(os.path.join(OUT, f"split_p{page_no:04d}_i{item_idx}.png"),
                cv2.resize(vis, None, fx=0.6, fy=0.6))
    print("单元:", [t for t, n in units])
    print("wrote", os.path.join(OUT, f"split_p{page_no:04d}_i{item_idx}.png"))


if __name__ == "__main__":
    main()
