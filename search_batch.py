# -*- coding: utf-8 -*-
"""用列索引缓存批量检索联句（秒级）。"""
import sys, json, difflib, os

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import search, index

TARGETS = {
    23: ["參里母重邀雨澤佳人共返墨", "参里母重邀雨泽佳人共返墨",
         "乞恩封薄兒愛婢"],
    28: ["乞恩封薄兒愛婢", "乞恩街薄兒愛蛭行毒計害主裁",
         "乞恩街薄儿爱蛭行毒计害主裁"],
    30: ["亡獅吼消夙孽荷恩職主材", "亡狮吼消夙孽荷恩职主材",
         "金榜題名望不難菴今歲春關逢大比",
         "金榜题名望不难庵今岁春关逢大比"],
    31: ["善周旋權充愛友奇作合暗易鳳一呀花飛六出",
         "善周旋权充爱友奇作合暗易凤一呀花飞出"],
    32: ["靜逸壓國恩隆重得晚嗣家延", "静逸压国恩隆重得晚嗣家延",
         "靜遼塵國恩隆重"],
    12: ["夙失仙悟玄機試挑女", "夙失仙悟玄机试挑女"],
    21: ["吐幽情雙雙途成美術雨麗和", "吐幽情双双途成美术雨丽和"],
    24: ["弱質代呈黃賢妻因言", "弱质代呈黄贤妻因言"],
    26: ["語譜情爭夫婦言委婉善睦君", "语谱情争夫妇言委婉善睦君"],
    15: ["訴私胎防傷女操捐老命端兒曹", "诉私胎防伤女操捐老命端儿曹"],
}

if __name__ == "__main__":
    for v, tgts in TARGETS.items():
        print("=" * 100)
        print("=== 回%d" % v)
        seen = set()
        for t in tgts:
            for s, p, txt, x0 in search(t, topn=4, minsim=0.45):
                key = (p, txt[:24])
                if key in seen:
                    continue
                seen.add(key)
                print("   sim=%.3f p%-5d x0=%-6.0f %r" % (s, p, x0, txt[:48]))
