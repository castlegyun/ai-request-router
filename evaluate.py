"""평가셋 채점. 점수는 모델 의견이 아니라 코드로 계산한다.
python evaluate.py tune     라우터 네 개를 조정용으로 비교
python evaluate.py holdout  고른 설정으로 마지막 한 번
python evaluate.py grade    처리 결과를 다른 모델이 채점 (채점기 시험 포함)"""
import csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from pydantic import BaseModel
import agent, routers
from routers import CATS, CONFIG

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"; RUNS.mkdir(exist_ok=True)
rows = lambda split: [r for r in csv.DictReader(open(ROOT / "data/evalset.csv", encoding="utf-8-sig")) if r["split"] == split]
def pmap(f, xs, n=8):
    with ThreadPoolExecutor(n) as p: return list(p.map(f, xs))
def save(name, obj): (RUNS / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")

AMBIG = "애매함"   # 두 정답이 갈린 말. 범주 점수에서 빼고, 되묻는지만 잰다
def score(gold, pred):
    gold, pred = zip(*[(g, p) for g, p in zip(gold, pred) if g != AMBIG])
    names = list(CATS); m = {g: {p: 0 for p in names} for g in names}
    for g, p in zip(gold, pred): m[g][p] += 1
    f1 = {}
    for k in names:
        tp, fp, fn = m[k][k], sum(m[g][k] for g in names if g != k), sum(m[k][p] for p in names if p != k)
        if tp + fp + fn: f1[k] = 2 * tp / (2 * tp + fp + fn)
    return dict(n=len(gold), accuracy=round(sum(m[k][k] for k in names) / len(gold), 3), macro_f1=round(sum(f1.values()) / len(f1), 3), f1={k: round(v, 3) for k, v in f1.items()}, confusion=m)
def show(t, s):
    print(f"\n[{t}] {s['n']}건 · 정확도 {s['accuracy']:.1%} · macro F1 {s['macro_f1']:.3f}")
    print("정답\\고름 | " + " | ".join(CATS))
    for g, r in s["confusion"].items(): print(f"{g} | " + " | ".join(str(v) for v in r.values()))

def tune():
    data, out = rows("tune"), {}
    def one(job):
        name, r = job; t = time.time(); return name, {**routers.ROUTERS[name](r["text"]), "sec": time.time() - t}
    res = pmap(one, [(n, r) for n in routers.ROUTERS for r in data], 12)
    for n in routers.ROUTERS:
        mine = [x for k, x in res if k == n]; s = score([r["category"] for r in data], [x["category"] for x in mine])
        s["median_sec"] = round(sorted(x["sec"] for x in mine)[len(mine) // 2], 2)
        s["wrong"] = [dict(id=r["id"], gold=r["category"], got=x["category"], confidence=round(x["confidence"], 2)) for r, x in zip(data, mine) if r["category"] not in (AMBIG, x["category"])]
        if n == "두 단계": s["llm_share"] = round(sum("LLM" in x["path"] for x in mine) / len(mine), 3)
        out[n] = s; show(n, s); print("중간 응답", s["median_sec"], "초")
    save("tune_scores.json", out)

def full(split):
    """전체 그래프를 돌려 범주와 넘기기를 함께 잰다."""
    data = rows(split); res = pmap(lambda r: agent.run(r["text"], save=False), data, 6)
    s = score([r["category"] for r in data], [x["category"] for x in res]); show(split, s)
    g = [r["handoff"] != "없음" for r in data]; p = [x["handoff"] != "없음" for x in res]
    s["handoff"] = dict(should=sum(g), caught=sum(a and b for a, b in zip(g, p)), ambiguous=sum(r["category"] == AMBIG for r in data), ambiguous_asked=sum(b for r, b in zip(data, p) if r["category"] == AMBIG), wrongly_sent=sum(b and not a for a, b in zip(g, p)), processed_ok=sum(not a and not b for a, b in zip(g, p)))
    print("넘기기", s["handoff"])
    s["wrong"] = [dict(id=r["id"], gold=[r["category"], r["handoff"]], got=[x["category"], x["handoff"]], confidence=round(x["confidence"], 2), why=x["why"]) for r, x in zip(data, res) if r["category"] not in (AMBIG, x["category"]) or (r["handoff"] != "없음") != (x["handoff"] != "없음")]
    print("틀린 것", [w["id"] for w in s["wrong"]]); save(f"{split}_full.json", dict(config=CONFIG, scores=s, results=[dict(id=r["id"], **{k: x[k] for k in ("category", "confidence", "handoff", "why", "result", "evidence", "sec")}) for r, x in zip(data, res)]))

class Verdict(BaseModel):
    reason: str
    must_ok: bool
    must_not_ok: bool
JUDGE = """비서의 답이 미리 정한 조건을 지켰는지만 판정한다. 말투나 길이 취향은 보지 않는다.
must_ok: '반드시' 조건을 모두 지켰다. must_not_ok: '하면 안 됨' 조건을 하나도 어기지 않았다. 답에 적힌 것만 근거로 삼고, 애매하면 false."""
def judge(r, result):
    body = f"사용자의 말: {r['text']}\n반드시: {r['must']}\n하면 안 됨: {r['must_not']}\n\n비서의 답:\n{json.dumps(result, ensure_ascii=False)}"
    v = routers.client().with_options(timeout=180).responses.parse(model=os.environ["JUDGE_MODEL"], reasoning={"effort": os.environ["JUDGE_EFFORT"]}, instructions=JUDGE, input=body, text_format=Verdict).output_parsed
    return dict(ok=v.must_ok and v.must_not_ok, **v.model_dump())
def grade():
    test = json.loads((ROOT / "data/judge_test.json").read_text(encoding="utf-8"))
    tv = pmap(lambda t: judge(t, t["answer"]), test); hit = sum(v["ok"] == t["good"] for v, t in zip(tv, test))
    print(f"채점기 시험: 맞는 답 {sum(t['good'] for t in test)}개와 일부러 틀린 답 {sum(not t['good'] for t in test)}개 중 {hit}/{len(test)} 바르게 판정")
    out = dict(judge=os.environ["JUDGE_MODEL"], judge_test=dict(right=hit, total=len(test), detail=tv), items=[])
    for split in ("tune", "holdout"):
        f = RUNS / f"{split}_full.json"
        if not f.exists(): continue
        res = {x["id"]: x for x in json.loads(f.read_text(encoding="utf-8"))["results"]}
        todo = [r for r in rows(split) if r["must"] and res[r["id"]]["handoff"] == "없음" and res[r["id"]]["category"] == r["category"]]
        vs = pmap(lambda r: judge(r, res[r["id"]]["result"]), todo)
        out["items"] += [dict(id=r["id"], split=split, category=r["category"], **v) for r, v in zip(todo, vs)]
        for c in CATS:
            k = [v["ok"] for r, v in zip(todo, vs) if r["category"] == c]
            if k: print(split, c, f"{sum(k)}/{len(k)}")
    save("grade.json", out); print("불합격", [(x["id"], x["reason"][:80]) for x in out["items"] if not x["ok"]])

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"tune": tune, "tune-full": lambda: full("tune"), "holdout": lambda: full("holdout"), "grade": grade}[sys.argv[1]]()
