# -*- coding: utf-8 -*-
"""重渲染玉钏缘 MVP 页图（页图缓存被清理后重建）。

用法：主环境 python render_pages.py 1 24   （渲染全局页 1..24）
"""
import sys, os
BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)
import book_registry as REG
import ocr_tyh_jie_mp as M

a, b = int(sys.argv[1]), int(sys.argv[2])
OUT = os.path.join(BASE, "books", "yuchuanyuan_ft", "img", "s100")
os.makedirs(OUT, exist_ok=True)

spec = None
for sp, desc in REG.build_registry():
    if sp.name == "yuchuanyuan":
        spec = sp
        break
src = M.make_source(spec)          # 按注册表适配器打开 djvu 源
files = src.list_files()
print("源文件数:", len(files))
g = 0
done = 0
for fi, f in enumerate(files):
    n = src.count_pages(f)
    for pi in range(n):
        g += 1
        if g < a or g > b:
            continue
        png = os.path.join(OUT, "p%05d.png" % g)
        if os.path.exists(png):
            print("skip", g)
            continue
        src.render(f, pi, png, scale=1.0)
        done += 1
print("渲染完成 %d 页" % done)
