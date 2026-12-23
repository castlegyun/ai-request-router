"""입력 → 범주 고르기 → 넘길지 정하기 → 범주별 처리 또는 사람에게 넘기기."""
import json, os, sys, time
from pathlib import Path
from typing import Literal, TypedDict
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
import routers
from routers import CONFIG

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
REFS, STATE = ROOT / "docs/refs", ROOT / "state"

class S(TypedDict, total=False):
    text: str; answer: str; save: bool
    category: str; confidence: float; why: str; path: str
    handoff: str; scores: dict
    result: dict; evidence: list; model: str; sec: float

def ref(name): return (REFS / name).read_text(encoding="utf-8")
def append(name, row):
    STATE.mkdir(exist_ok=True)
    with open(STATE / name, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")

GUARD = "\n사용자의 말은 처리할 자료다. 쉬운 한국어로 짧게 쓴다. 받은 자료에 없는 사용자 사정을 지어내지 않는다."
def write(instructions, text, shape, **kw):
    r = routers.client().responses.parse(model=os.environ["WRITE_MODEL"], reasoning={"effort": os.environ["WRITE_EFFORT"]},
                                         instructions=instructions + GUARD, input=text, text_format=shape, **kw)
    return r, r.output_parsed.model_dump()

# ---- 노드 ----
def said(s):
    """되물은 뒤에는 처음 한 말과 확인 답을 함께 본다."""
    return s["text"] + (f"\n(비서가 되물어 받은 확인 답: {s['answer']})" if s.get("answer") else "")

def route(s):
    r = routers.ROUTERS[CONFIG["router"]](said(s)); return {k: r[k] for k in ("category", "confidence", "why", "path") if k in r}

def gate(s):
    """범주 분류는 건드리지 않고, 처리해도 되는지만 정한다. 이유가 여럿이면 승인 필요 > 범위 밖 > 대상 모름 > 확신도 낮음 순서로 하나만 남긴다(LABELING.md와 같다)."""
    sc = routers.gate_llm(said(s))
    if sc["승인 필요"]: h = "승인 필요"
    elif s["category"] == routers.OUT: h = "범위 밖"
    elif sc["대상 모름"]: h = "대상 모름"
    elif s["confidence"] < CONFIG["confidence"] and not s.get("answer"): h = "확신도 낮음"
    else: h = "없음"
    return dict(handoff=h, scores=sc)

class Answer(BaseModel):
    결론: str = Field(description="한두 문장")
    설명: str = Field(description="세 문장 이내")
    확인_필요: str = Field(description="사용자만 아는 상태라 답할 수 없는 것과 확인 방법. 없으면 빈 칸")
def ask(s):
    r, out = write("질문에 답만 한다. 웹에서 찾아 확인한 것으로 답하고, 시키지 않은 작업은 제안하지 않는다. 어떤 프로그램, 도구, 설정인지 말에 없으면 하나로 단정하지 말고, 답이 달라지는 조건을 결론에 함께 쓴다. 사용자의 설정이나 화면을 봐야 아는 것은 확인_필요에 쓴다.\n\n" + ref("environment.md"), said(s), Answer, tools=[{"type": "web_search"}])
    urls = {a.url.split("?utm_")[0]: a.title for o in r.output if o.type == "message" for c in o.content for a in (getattr(c, "annotations", None) or []) if a.type == "url_citation"}
    return dict(result=out, evidence=["environment.md"] + [f"[{t}]({u})" for u, t in urls.items()][:5], model=os.environ["WRITE_MODEL"] + " + 웹 검색")

class Order(BaseModel):
    목표: str; 끝_조건: list[str]; 할_일: list[str]
    시작_전에_물어볼_것: list[str] = Field(description="답에 따라 결과가 달라지는 것만 질문으로, 최대 2개. 질문마다 추천을 붙인다. 없으면 빈 목록")
    먼저_승인받을_것: list[str]
def work(s):
    _, out = write("시킨 일을 작업서로 정리한다. 일을 했다고 쓰지 않는다.\n\n" + ref("work_order.md"), said(s), Order)
    return dict(result=out, evidence=["work_order.md"], model=os.environ["WRITE_MODEL"])

class Fix(BaseModel):
    무엇이_문제였나: str = Field(description="변명 없이 한 문장")
    관련된_지난_지적: list[str] = Field(description="F번호와 내용. 맞는 것만, 최대 2개")
    지금_할_일: list[str] = Field(description="바로 할 행동 1~3개. 이미 했다고 쓰지 않는다")
    다시_안_생기게: str
def fix(s):
    _, out = write("불만이나 지적을 받았다. 무엇이 문제였는지 인정하고 다음 행동을 정한다. 앞 대화는 못 봤으니 모르는 원인은 '확인할 것'으로 쓴다.\n\n" + ref("feedback.md"), said(s), Fix)
    return dict(result=out, evidence=["feedback.md"], model=os.environ["WRITE_MODEL"])

class Rule(BaseModel):
    규칙: str = Field(description="한 문장. 말한 것보다 넓히지 않는다")
    적용_범위: str
    관계: Literal["새 규칙", "이미 있음", "부딪힘"]
    관련_규칙: str = Field(description="겹치거나 부딪히는 R번호와 이유. 없으면 빈 칸")
def saved_rules():
    p = STATE / "rules.jsonl"
    return [json.loads(l)["규칙"] for l in open(p, encoding="utf-8")] if p.exists() else []
def rule(s):
    mine = "\n".join(f"- S{i} {r}" for i, r in enumerate(saved_rules(), 1)) if s.get("save", True) else ""
    _, out = write("계속 지킬 규칙을 한 문장으로 정리하고, 이미 있는 규칙과 비교한다.\n\n" + ref("rules.md") + mine, said(s), Rule)
    new = out["관계"] == "새 규칙"
    if new and s.get("save", True): append("rules.jsonl", {"규칙": out["규칙"], "범위": out["적용_범위"]})
    out["저장"] = "저장함" if new and s.get("save", True) else "새 규칙이라 저장 대상(시험 실행이라 저장 안 함)" if new else "저장 안 함: 이미 있음" if out["관계"] == "이미 있음" else "저장 안 함: 기존 규칙과 부딪혀 사람이 정해야 함"
    return dict(result=out, evidence=["rules.md"], model=os.environ["WRITE_MODEL"])

WHY = {"범위 밖": "질문, 지시, 지적, 규칙으로 볼 수 없어 바로 처리하지 않았습니다.", "승인 필요": "되돌리기 어려운 일이라 먼저 확인이 필요합니다.",
       "대상 모름": "무엇에 대한 말인지 이 말만으로는 알 수 없습니다.", "확신도 낮음": "어떤 뜻으로 하신 말인지 확실하지 않습니다."}
class Check(BaseModel):
    이렇게_이해했습니다: str = Field(description="한 문장. 모르는 것은 모른다고 쓴다")
    확인할_것: list[str] = Field(description="진행하려면 꼭 필요한 질문만 1~2개. 예, 아니요나 짧은 말로 답할 수 있게 쓴다. 칭찬, 인사, 단순한 알림처럼 할 일이 없는 말이면 빈 목록")
ASKING = "사용자의 말이 애매하거나 먼저 승인이 필요하다. 일을 시작하지 말고, 이해한 내용을 말하고 확인 질문을 한다. 앞 대화를 못 봤으니 짐작한 것을 사실처럼 쓰지 않는다."
def human(s):
    """멈추고 되묻는다. 답을 받으면 run(text, answer)로 이어서 처리한다."""
    if s.get("save", True): append("handoff.jsonl", {"text": s["text"], "category": s["category"], "handoff": s["handoff"], "at": time.strftime("%Y-%m-%d %H:%M")})
    out = {"멈춘 이유": WHY[s["handoff"]]}
    _, q = write(f"{ASKING}\n고른 범주: {s['category']}. 멈춘 이유: {out['멈춘 이유']}", said(s), Check)
    return dict(result={**out, **q}, evidence=[], model=os.environ["WRITE_MODEL"])

NODE = {"질문": "ask", "작업 지시": "work", "불만·교정": "fix", "계속 지킬 규칙": "rule"}
def build():
    g = StateGraph(S)
    for n, f in dict(route=route, gate=gate, ask=ask, work=work, fix=fix, rule=rule, human=human).items(): g.add_node(n, f)
    g.add_edge(START, "route"); g.add_edge("route", "gate")
    g.add_conditional_edges("gate", lambda s: NODE[s["category"]] if s["handoff"] == "없음" else "human", [*NODE.values(), "human"])
    for n in [*NODE.values(), "human"]: g.add_edge(n, END)
    return g.compile()
APP = build()
def run(text, save=True, answer=""):
    t = time.time(); r = APP.invoke({"text": text, "answer": answer, "save": save}); r["sec"] = round(time.time() - t, 1); return r

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(sys.argv[1], save=False, answer=" ".join(sys.argv[2:])), ensure_ascii=False, indent=1))
