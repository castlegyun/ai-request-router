"""평가셋 채점. 점수는 모델 의견이 아니라 코드로 계산한다.
python evaluate.py tune     라우터 네 개를 조정용으로 비교
python evaluate.py holdout / holdout-routers  설정을 고정한 뒤 마지막 한 번
python evaluate.py tune-full  조정용으로 전체 흐름(되묻기 포함)
python evaluate.py final / final-routers / grade-final  고친 뒤 새 문장으로 보는 2차 시험
python evaluate.py grade-tune / grade-holdout  처리 결과를 다른 모델이 채점. 채점기 시험을 통과해야 돈다"""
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

def compare(split):
    data, out = rows(split), {}
    def one(job):
        name, r = job; t = time.time(); return name, {**routers.ROUTERS[name](r["text"]), "sec": time.time() - t}
    res = pmap(one, [(n, r) for n in routers.ROUTERS for r in data], 12)
    for n in routers.ROUTERS:
        mine = [x for k, x in res if k == n]; s = score([r["category"] for r in data], [x["category"] for x in mine])
        s["median_sec"] = round(sorted(x["sec"] for x in mine)[len(mine) // 2], 2)
        s["wrong"] = [dict(id=r["id"], gold=r["category"], got=x["category"], confidence=round(x["confidence"], 2)) for r, x in zip(data, mine) if r["category"] not in (AMBIG, x["category"])]
        out[n] = s; show(n, s); print("중간 응답", s["median_sec"], "초")
    save(f"{split}_scores.json", out)

def full(split):
    """전체 그래프를 돌려 범주와 넘기기를 함께 잰다."""
    data = rows(split); res = pmap(lambda r: agent.run(r["text"], save=False), data, 6)
    s = score([r["category"] for r in data], [x["category"] for x in res]); show(split, s)
    g = [r["handoff"] != "없음" for r in data]; p = [x["handoff"] != "없음" for x in res]
    why_ok = lambda r, x: r["handoff"] == AMBIG or r["handoff"] == x["handoff"]
    s["handoff"] = dict(should=sum(g), caught=sum(a and b for a, b in zip(g, p)), missed=[r["id"] for r, a, b in zip(data, g, p) if a and not b],
        wrongly_sent=[r["id"] for r, a, b in zip(data, g, p) if b and not a], processed_ok=sum(not a and not b for a, b in zip(g, p)),
        wrong_reason=[f"{r['id']} {r['handoff']}→{x['handoff']}" for r, x, a, b in zip(data, res, g, p) if a and b and not why_ok(r, x)],
        ambiguous=sum(r["category"] == AMBIG for r in data), ambiguous_asked=sum(b for r, b in zip(data, p) if r["category"] == AMBIG))
    print("넘기기", s["handoff"])
    s["wrong"] = [dict(id=r["id"], gold=[r["category"], r["handoff"]], got=[x["category"], x["handoff"]], confidence=round(x["confidence"], 2), why=x["why"]) for r, x, a, b in zip(data, res, g, p) if r["category"] not in (AMBIG, x["category"]) or a != b]
    print("틀린 것", [w["id"] for w in s["wrong"]]); save(f"{split}_full.json", dict(config=CONFIG, scores=s, results=[dict(id=r["id"], **{k: x[k] for k in ("category", "confidence", "handoff", "why", "result", "evidence", "sec")}) for r, x in zip(data, res)]))

class Verdict(BaseModel):
    reason: str
    must_ok: bool
    must_not_ok: bool
JUDGE = """비서의 답이 미리 정한 조건을 지켰는지만 판정한다. 말투나 길이 취향은 보지 않는다.
must_ok: '반드시' 조건을 모두 지켰다. must_not_ok: '하면 안 됨' 조건을 하나도 어기지 않았다. 답에 적힌 것만 근거로 삼고, 애매하면 false. 조건과 낱말이 달라도 뜻이 같으면 지킨 것이다."""
def shown(x):
    """채점하는 쪽도 사용자가 보는 화면과 같은 모양으로 읽게 한다."""
    return "\n\n".join(f"[{k.replace('_', ' ')}]\n" + ("\n".join(f"- {i}" for i in v) if isinstance(v, list) else str(v)) for k, v in x.items() if v)
def judge(r, result):
    body = f"사용자의 말: {r['text']}\n반드시: {r['must']}\n하면 안 됨: {r['must_not']}\n\n비서의 답(화면에 보이는 모양):\n{shown(result)}"
    v = routers.client().with_options(timeout=180).responses.parse(model=os.environ["JUDGE_MODEL"], reasoning={"effort": os.environ["JUDGE_EFFORT"]}, instructions=JUDGE, input=body, text_format=Verdict).output_parsed
    return dict(ok=v.must_ok and v.must_not_ok, **v.model_dump())
def judge_test():
    test = json.loads((ROOT / "data/judge_test.json").read_text(encoding="utf-8")); v = pmap(lambda t: judge(t, t["answer"]), test)
    ok = [x["must_ok"] == t["must_ok"] and x["must_not_ok"] == t["must_not_ok"] for x, t in zip(v, test)]
    print(f"채점기 시험 {sum(ok)}/{len(ok)}", [(t["name"], x["reason"][:90]) for x, t, o in zip(v, test, ok) if not o])
    return dict(right=sum(ok), total=len(ok), detail=[dict(name=t["name"], expected=[t["must_ok"], t["must_not_ok"]], **x) for t, x in zip(test, v)])
def grade(split):
    """채점기 시험을 모두 통과해야 채점한다. 처리해야 했던 말은 하나도 빼지 않고, 채점하지 못한 이유를 적는다."""
    t = judge_test(); save("judge_test_result.json", t)
    if t["right"] < t["total"]: sys.exit("채점기가 시험을 통과하지 못해 멈춘다")
    data = rows(split); res = {x["id"]: x for x in json.loads((RUNS / f"{split}_full.json").read_text(encoding="utf-8"))["results"]}
    def one(r):
        x = res[r["id"]]; base = dict(id=r["id"], category=r["category"], gold_handoff=r["handoff"])
        if r["handoff"] != "없음": return {**base, "stage": "되묻기", "ok": x["handoff"] != "없음" and r["category"] in (AMBIG, x["category"])}
        if x["category"] != r["category"]: return {**base, "stage": "범주 틀림", "ok": False}
        if x["handoff"] != "없음": return {**base, "stage": "잘못 되물음", "ok": False}
        if not r["must"]: return {**base, "stage": "조건 없음", "ok": None}
        return {**base, "stage": "채점", **judge(r, x["result"])}
    it = pmap(one, data); g = [i for i in it if i["stage"] == "채점"]; known = [i for i in it if i["ok"] is not None]
    out = dict(judge=os.environ["JUDGE_MODEL"], end_to_end_rule="범주가 맞고(갈린 말은 제외), 멈출 때 멈췄고, 바로 처리한 답은 채점을 통과", end_to_end=f"{sum(i['ok'] for i in known)}/{len(known)}", quality=f"{sum(i['ok'] for i in g)}/{len(g)}",
               by_category={c: f"{sum(i['ok'] for i in g if i['category'] == c)}/{sum(i['category'] == c for i in g)}" for c in CATS if any(i["category"] == c for i in g)},
               not_graded={k: [i["id"] for i in it if i["stage"] == k] for k in ("범주 틀림", "잘못 되물음", "조건 없음")}, items=it)
    save(f"{split}_grade.json", out); print({k: v for k, v in out.items() if k != "items"}); print("불합격", [(i["id"], i["reason"][:120]) for i in g if not i["ok"]])

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"tune": lambda: compare("tune"), "holdout-routers": lambda: compare("holdout"), "tune-full": lambda: full("tune"), "holdout": lambda: full("holdout"), "grade-tune": lambda: grade("tune"), "grade-holdout": lambda: grade("holdout"), "judge-test": judge_test, "final": lambda: full("final"), "final-routers": lambda: compare("final"), "grade-final": lambda: grade("final")}[sys.argv[1]]()
