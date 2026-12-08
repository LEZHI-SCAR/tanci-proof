"""字形特征自检：可视化 + 同页重复字聚类验证。"""
import sys, time, re
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from glyph_engine2 import GlyphEngineV2, norm_glyph
import cv2

HAN_RE = re.compile(r"[\u3400-\u9fff]")


def feat_to_ascii(feat, G=8):
    """把 68 维特征还原成 8x8 密度图打印。"""
    d = feat[:64].reshape(G, G)
    chars = " .:-=+*#%@"
    lines = []
    for row in d:
        lines.append("".join(chars[min(9, int(v * 14))] for v in row))
    return "\n".join(lines)


def main():
    eg = GlyphEngineV2()
    # 1) 可视化：找一页，取几个已知字
    print("=== 可视化检查 (p60) ===")
    gl = eg.page_glyphs(60)
    shown = 0
    for ch, g, sc in gl:
        if g is None or not HAN_RE.match(ch) or shown >= 3:
            continue
        print(f"--- 字: {ch} (score {sc:.2f}) ---")
        print(feat_to_ascii(g))
        shown += 1
        if shown >= 3:
            break

    # 2) 同页/跨页重复字聚类：用同一页里出现多次的字
    print("\n=== 重复字聚类（跨 8 页，每字取 <=8 样本） ===")
    samples = defaultdict(list)
    for p in range(60, 68):
        for ch, g, sc in eg.page_glyphs(p):
            if g is None or not HAN_RE.match(ch):
                continue
            if len(samples[ch]) < 8:
                samples[ch].append(g)
    multi = [(ch, v) for ch, v in samples.items() if len(v) >= 3]
    print("重复>=3次的字:", len(multi), [c for c, _ in multi[:20]])

    ds, dos = [], []
    for ch, v in multi:
        M = np.array(v, dtype=np.float32)
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        # d_self: 每个样本到其它同字样本的最小距离
        for i in range(len(M)):
            d = []
            for j in range(len(M)):
                if i != j:
                    d.append(1 - float(Mn[i] @ Mn[j]))
            ds.append(min(d))
        # d_other: 到不同字的最近距离
        others = [c for c, _ in multi if c != ch]
        if not others:
            continue
        for i in range(len(M)):
            best = 1.0
            for oc in others:
                O = np.array(samples[oc], dtype=np.float32)
                On = O / (np.linalg.norm(O, axis=1, keepdims=True) + 1e-9)
                sim = On @ Mn[i]
                best = min(best, 1 - float(sim.max()))
            dos.append(best)
    ds = np.array(ds); dos = np.array(dos)
    print(f"d_self  中位 {np.median(ds):.4f}  均值 {ds.mean():.4f}")
    print(f"d_other 中位 {np.median(dos):.4f}  均值 {dos.mean():.4f}")
    print(f"判别为误识的比例 (d_other < d_self): {(dos < ds).mean()*100:.1f}%")
    # 阈值分析
    for m in [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]:
        flag = (dos < ds - m)
        print(f"  margin={m:.2f} -> 标记 {flag.sum()}/{len(flag)} ({flag.mean()*100:.1f}%)")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\n耗时 {time.time()-t0:.1f}s")
