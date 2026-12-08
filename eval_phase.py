"""验证：弹词韵文标点的「，。」交替是否以【段落】为相位单位。

假设：每一段（\\n 分隔）内，韵文句末标点从「，」开始交替。
检验方法：在《再生缘》上，按段落分组统计相邻七字句标点对，看「，。」「。，」占比，
以及若假设「每段首句用『，』」，与真实标点的吻合率。
"""
import re
from collections import Counter

SRC = r"D:\文稿夹\新书\再生缘-陈端生.txt"


def main():
    t = open(SRC, encoding="utf-8").read()
    i = t.find("第一回"); i = t.find("第一回", i + 10)
    body = t[i:]
    lines = [l.strip() for l in body.split("\n") if l.strip()]

    tot_pairs = Counter()
    tot_all = 0
    phase_hit = 0
    phase_n = 0
    for ln in lines:
        sents = re.findall(r"([^。！？，、；：]{1,30})([。！？，、；：])", ln)
        seq = []
        for s, p in sents:
            c = re.sub(r"[^一-鿿]", "", s)
            if len(c) == 7:
                seq.append(p)
        for a, b in zip(seq, seq[1:]):
            tot_pairs[a + b] += 1
            tot_all += 1
        # 相位假设：段内首个七字句应为「，」
        if seq:
            phase_n += 1
            if seq[0] == "，":
                phase_hit += 1
    print("段内相邻七字句标点对:", tot_pairs.most_common(8))
    print(f"「，。」「。，」合计 {tot_pairs['，。']+tot_pairs['。，']} / {tot_all} = "
          f"{(tot_pairs['，。']+tot_pairs['。，'])/tot_all*100:.1f}%")
    print(f"\n段内首个七字句为「，」的比例: {phase_hit}/{phase_n} = {phase_hit/phase_n*100:.1f}%")

    # 看不符合的段落长什么样
    print("\n首句不是「，」的段（韵文起句）:")
    k = 0
    for ln in lines:
        sents = re.findall(r"([^。！？，、；：]{1,30})([。！？，、；：])", ln)
        seq = [(re.sub(r"[^一-鿿]", "", s), p) for s, p in sents]
        seq7 = [(c, p) for c, p in seq if len(c) == 7]
        if seq7 and seq7[0][1] != "，":
            print("   ", "".join(c + p for c, p in seq)[:78])
            k += 1
            if k >= 8:
                break


if __name__ == "__main__":
    main()
