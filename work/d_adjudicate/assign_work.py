# -*- coding: utf-8 -*-
"""D-⑨：人机分工分配器 + 机器初判打包。

★ 目标（用户要求）：**手动校对和 LLM 校对分开、互不重叠、各自断点、自动衔接**。

分配规则（简单可解释）：
  ① 人工已判（judgment_*.tsv 里的 id）      → lane=human, status=human_done
  ② LLM 已判成功（FULL_*.tsv 里的 id）      → lane=machine, status=machine_done
  ③ 其余未判条目，按 id **奇偶交错**分给人和机器
     （交错而非对半切：两队列在全书均匀分布，人不会卡在一长段枯燥内容上；
       积分不足时，人可「一键接管机池」，不浪费任何一条）
  ④ LLM 答 U 的条目（模型自己说看不清）      → **强制归人工**（机器帮不上）

产出：
  work/d_adjudicate/assignment.tsv   id / lane / status / priority
  work/d_adjudicate/llm_full.js      机器初判（供工作台显示与「采纳」）
"""
import os, csv, glob, json, argparse, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
ITEMS = os.path.join(PACK, "items.tsv")
LLM_FULL = os.path.join(PACK, "llm_runs", "FULL_glm-5.3-flash_zoom_v3.tsv")
OUT_TSV = os.path.join(PACK, "assignment.tsv")
OUT_JS = os.path.join(PACK, "llm_full.js")
OUT_JS_ASSIGN = os.path.join(PACK, "assignment.js")
JUD = os.path.join(PACK, "judgment")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=JUD)
    a = ap.parse_args()

    items = list(csv.DictReader(open(ITEMS, encoding="utf-8"), delimiter="\t"))
    print("裁决包 %d 条" % len(items))

    # 人工已判
    human = set()
    for fp in sorted(glob.glob(os.path.join(a.dir, "*.tsv"))):
        for r in csv.DictReader(open(fp, encoding="utf-8-sig"), delimiter="\t"):
            if r.get("choice") in ("A", "B", "U"):
                try:
                    human.add(int(r["item_id"]))
                except (ValueError, TypeError):
                    pass
    print("人工已判 %d 条" % len(human))

    # LLM 已判
    llm = {}
    if os.path.exists(LLM_FULL):
        for r in csv.DictReader(open(LLM_FULL, encoding="utf-8"), delimiter="\t"):
            if r.get("answer") in ("A", "B", "U"):
                try:
                    llm[int(r["id"])] = r
                except (ValueError, TypeError):
                    pass
    print("LLM 已判 %d 条" % len(llm))

    rows = []
    n_h = n_m = 0
    for it in items:
        iid = int(it["id"])
        if iid in human:
            lane, status, pri = "human", "human_done", 0
            n_h += 1
        elif iid in llm:
            lane, status, pri = "machine", "machine_done", 0
            n_m += 1
        elif llm.get(iid, {}).get("answer") == "U":
            lane, status, pri = "human", "todo_human", 1   # 模型说看不清 ⇒ 只能人做
            n_h += 1
        else:
            if iid % 2 == 0:
                lane, status, pri = "human", "todo_human", 2
                n_h += 1
            else:
                lane, status, pri = "machine", "todo_machine", 3
                n_m += 1
        rows.append({"id": iid, "tier": it["tier"], "juan": it["juan"],
                     "dc": it["dc"], "nc": it["nc"], "lane": lane,
                     "status": status, "priority": pri,
                     "llm_answer": llm.get(iid, {}).get("answer", ""),
                     "llm_read": llm.get(iid, {}).get("read", "")})

    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    c = collections.Counter((r["lane"], r["status"]) for r in rows)
    print("\n── 分配结果 ──")
    for k, v in sorted(c.items()):
        print("   %-8s %-14s %6d" % (k[0], k[1], v))
    print("   人工侧合计 %d 条｜机器侧合计 %d 条" % (n_h, n_m))

    # 机器初判打包（工作台用）
    payload = [{"id": i, "a": llm[i].get("answer", ""), "r": llm[i].get("read", "")}
               for i in sorted(llm)]
    with open(OUT_JS, "w", encoding="utf-8") as f:
        f.write("window.LLM = " + json.dumps(payload, ensure_ascii=False) + ";\n")
    # 分配表也打成 JS（工作台用）
    with open(OUT_JS_ASSIGN, "w", encoding="utf-8") as f:
        f.write("window.ASSIGN = " +
                json.dumps([{"id": r["id"], "l": r["lane"], "s": r["status"]}
                            for r in rows], ensure_ascii=False) + ";\n")
    print("\n写出", OUT_TSV, "（%d 行）" % len(rows))
    print("写出", OUT_JS, "（%d 条机器初判）" % len(payload))
    print("写出", OUT_JS_ASSIGN, "（分配表 JS）")


if __name__ == "__main__":
    main()
