"""构建语料字频表。

用途：
  1. 作为「常用字池」—— 本项目最终输出的字应当出现在明清校对本语料里
  2. 作为异体字映射的护栏 —— 语料高频字不得被当作键被替换

输出：corpus_chars.json { "freq": {字: 次数}, "files": {路径: 字数} }
"""
import os, json, re, collections, sys

ROOT = r"D:\文稿夹\新书"
OUT = r"D:\Program Files\WorkBuddy\bshtmp\corpus_chars.json"
SKIP_NAMES = {"繡像筆生花-全文整理.txt", "繡像筆生花-校对参照版.txt"}

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
freq = collections.Counter()
files = {}
n = 0

for dp, dn, fn in os.walk(ROOT):
    for f in fn:
        if not f.lower().endswith(".txt"):
            continue
        if f in SKIP_NAMES or f.startswith("_test"):
            continue
        p = os.path.join(dp, f)
        try:
            t = open(p, encoding="utf-8", errors="ignore").read()
        except Exception as e:
            print("skip", p, e)
            continue
        c = CJK.findall(t)
        files[os.path.relpath(p, ROOT)] = len(c)
        freq.update(c)
        n += len(c)
        print("%-70s %8d" % (os.path.relpath(p, ROOT), len(c)))

print("\n总字数(不含笔生花): %d  字种: %d  文件: %d" % (n, len(freq), len(files)))
json.dump({"freq": dict(freq), "files": files}, open(OUT, "w", encoding="utf-8"),
          ensure_ascii=False)
print("已写出", OUT)
