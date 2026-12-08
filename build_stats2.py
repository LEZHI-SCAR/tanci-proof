"""生成 punct_stats2.json：标点模型所需的统计量（末字->句末/句中频次、字频、句首字集）。"""
import os, re, json
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
SRC_DIR = r"D:\文稿夹\新书"

CORPUS = [
    ("再生缘-陈端生.txt", 3.0),
    ("荣耀笔记-20261002-230532-txt-多文件/0198、再生缘.txt", 1.0),
    ("金瓶梅-兰陵笑笑生 崇祯本.txt", 1.0),
    ("红楼梦-曹雪芹-前八十回庚辰本-後四十回程甲本.txt", 1.0),
    ("女仙外史.txt", 1.0),
    ("镜花缘.txt", 1.0),
    ("续金瓶梅-丁耀亢.txt", 1.0),
]


def main():
    end_c, mid_c, freq_c, nostart = Counter(), Counter(), Counter(), set()
    for rel, w in CORPUS:
        p = os.path.join(SRC_DIR, rel)
        if not os.path.exists(p):
            print("  缺", rel); continue
        t = open(p, encoding="utf-8", errors="ignore").read()
        units = []
        for m in re.finditer(r"([^。！？，、；：\n]{1,60})([。！？，、；：])", t):
            s = re.sub(r"[^一-鿿]", "", m.group(1))
            if s:
                units.append((s, m.group(2)))
        print(f"  {rel[:46]:48s} {len(units):7d} 句")
        for s, p_ in units:
            freq_c[s[-1]] += 1
            if p_ in "。！？":
                end_c[s[-1]] += 1
            else:
                mid_c[s[-1]] += 1
            nostart.add(s[0])
    stats = {
        "end": dict(end_c), "end_tot": sum(end_c.values()) or 1,
        "mid": dict(mid_c), "mid_tot": sum(mid_c.values()) or 1,
        "freq": dict(freq_c), "nostart": sorted(nostart),
        "moods": list("了呀啊呢吧麼之乎者也矣耳耶嘛啦哉兮着嗎哪哦哎唉"),
        "qtrig": list("麼吗么否何豈"),
        "extrig": list("呀啊哉哎唉哼咳哦唷吓唄"),
        "colon": list("道曰說云謂"),
    }
    json.dump(stats, open(os.path.join(BASE, "punct_stats2.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("saved punct_stats2.json  句末字种类", len(end_c), " 句中字种类", len(mid_c))


if __name__ == "__main__":
    main()
