"""두 정답을 합쳐 data/evalset.csv를 만든다. 갈린 말은 '애매함'으로 두고 되묻는 것을 정답으로 한다. 문장은 출력하지 않는다."""
import csv, json, re
from collections import Counter
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"; R = D / "raw"
rd = lambda n: {x["id"]: x for x in map(json.loads, open(R / n, encoding="utf-8"))}
tg, hg, hc = rd("tune_gpt.jsonl"), rd("hold_gpt.jsonl"), rd("hold_claude.jsonl")
tc = {k: dict(category=v[0], handoff=v[1]) for k, v in json.load(open(R / "tune_claude.json", encoding="utf-8")).items()}
must = json.loads((R / "tune_must.json").read_text(encoding="utf-8"))
out = []
for split, g, c in (("tune", tg, tc), ("holdout", hg, hc), ("final", rd("new_gpt.jsonl"), rd("new_claude.jsonl"))):
    for i in c:
        if i in ("H078", "H012", "N009"): continue            # 가려도 남의 사정이나 회사가 드러남
        a, b = c[i], g[i]; same = a["category"] == b["category"]; asks = [x["handoff"] != "없음" for x in (a, b)]
        cat = a["category"] if same else "애매함"
        h = "애매함" if not same or asks[0] != asks[1] else b["handoff"]
        m = must.get(i, {}) if split == "tune" else a
        ok = h == "없음"
        out.append(dict(id=i, split=split, text=re.sub(r"(?<=잔여 api )\d+", "[번호]", b["clean_text"]), category=cat, handoff=h, must=" / ".join(m.get("must", [])) if ok else "", must_not=" / ".join(m.get("must_not", [])) if ok else "", claude=f"{a['category']}/{a['handoff']}", gpt=f"{b['category']}/{b['handoff']}"))
with open(D / "evalset.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, out[0]); w.writeheader(); w.writerows(out)
for s in ("tune", "holdout", "final"):
    k = [x for x in out if x["split"] == s]; print(s, len(k), dict(Counter(x["category"] for x in k)), "| 처리", sum(x["handoff"] == "없음" for x in k), "되묻기", sum(x["handoff"] != "없음" for x in k), "| 조건 있음", sum(bool(x["must"]) for x in k))
