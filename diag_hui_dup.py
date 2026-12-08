# -*- coding: utf-8 -*-
"""诊断：回目恢复后，每个回号分别出现在哪些页/行。区分同页双写与跨页双写。"""
import os, sys, json, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hui_authority as HA

RE_HUI = HA.RE_HUI


def collect(pages):
    """扫描每页，找所有「第X回」纯行/行首回号，记录 (页号, 下标, 原文, 解析值)。"""
    recs = collections.defaultdict(list)
    for pno, units in pages:
        n = len(units)
        drop = HA._banxin_tail_decide(units, n)
        for ui, it in enumerate(units):
            t = str(it[0] if isinstance(it, (list, tuple)) else it).strip()
            if not t:
                continue
            m = RE_HUI.match(t)
            if not m:
                continue
            val = HA.cn_to_int(m.group(1))
            recs[val].append((int(pno), ui, t, ui in drop))
    return recs


def main():
    # 复刻 build_book4.stage_punct 的前处理链：底稿 -> hui_patch_apply -> huifix
    import hui_patch_apply
    import huifix
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "work", "book_base.json")
    d = json.load(open(p, encoding="utf-8"))
    raw_pages = d["pages"]
    pages = []
    for pg in raw_pages:
        units = hui_patch_apply.apply_patch(pg["u"], pg["p"])
        units = [huifix.fix_hui_numbers(t) for t in units]
        pages.append((pg["p"], [(t, "") for t in units]))
    print("底稿页数:", len(pages))

    plan = HA._load_restore_plan()
    print("恢复计划: %d 回, 层级分布 %s" % (
        len(plan), dict(collections.Counter(v[0] for v in plan.values()))))

    out = HA.process(pages, drop_shumei=True)

    recs = collect(out)
    allh = sorted(recs.keys())
    print("\n=== 成品回目统计 ===")
    print("出现过的回号:", allh)
    print("回号个数:", len(allh))

    dup = [h for h in allh if len(recs[h]) > 1]
    gaps = [h for h in range(1, 33) if h not in recs]
    print("重复:", dup)
    print("缺号:", gaps)

    print("\n=== 重复详情 ===")
    for h in dup:
        print("  回%d:" % h)
        for r in recs[h]:
            print("     页%d 下标%d %r 版心=%s" % r)
        print("     计划层=%s" % (plan.get(h),))

    print("\n=== 缺失详情 ===")
    for h in gaps:
        sp = HA.starts_of(h)
        print("  回%d 起始页=%s 计划=%s" % (h, sp, plan.get(h)))
        # 扫描起始页所有单元文本
        for pno, units in pages:
            if int(pno) == sp:
                for ui, it in enumerate(units):
                    t = str(it[0] if isinstance(it, (list, tuple)) else it)
                    print("     p%d u%d %r" % (pno, ui, t[:40]))
                break

    print("\n=== 全量出现位置（1..32）===")
    for h in range(1, 33):
        rs = recs.get(h, [])
        tag = "计划%s" % (plan.get(h)[0] if h in plan else "-")
        print("  回%-3d %s -> %s" % (h, tag,
              [(r[0], r[1], r[2][:10]) for r in rs]))


if __name__ == "__main__":
    main()
