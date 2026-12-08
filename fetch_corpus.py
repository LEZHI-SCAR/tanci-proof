import os, time, re, json, urllib.request, urllib.parse

OUT = r"D:\Program Files\WorkBuddy\bshtmp\corpus\hlm2"
os.makedirs(OUT, exist_ok=True)

UA = {"User-Agent": "WorkBuddy-OCR-Corrector/1.0 (research; contact local)"}

def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            wait = 3 * (i + 1)
            time.sleep(wait)
    return None

ok = 0
for n in range(1, 121):
    title = f"紅樓夢/第{n:03d}回"
    fn = os.path.join(OUT, f"hlm_{n:03d}.txt")
    if os.path.exists(fn) and os.path.getsize(fn) > 8000:
        ok += 1
        continue
    url = ("https://zh.wikisource.org/w/api.php?action=query&prop=revisions"
           "&rvprop=content&rvslots=main&format=json&formatversion=2&titles=" + urllib.parse.quote(title))
    raw = get(url)
    if not raw:
        print("FAIL", title); continue
    try:
        d = json.loads(raw)
        pg = d["query"]["pages"][0]
        txt = pg.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("content", "")
    except Exception as e:
        print("PARSE", title, e); continue
    if not txt or len(txt) < 5000:
        # fallback: raw action
        raw = get("https://zh.wikisource.org/w/index.php?title=" + urllib.parse.quote(title) + "&action=raw")
        txt = raw or ""
    txt = re.sub(r"<[^>]+>", "", txt)
    if len(txt) < 3000:
        print("SHORT", title, len(txt)); continue
    open(fn, "w", encoding="utf-8").write(txt)
    ok += 1
    time.sleep(0.6)

print("done, ok =", ok)
