"""키 없이 가짜 모델로 흐름을 시험한다. 실행: python tests/test_flow.py"""
import os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("WRITE_MODEL", "fake"); os.environ.setdefault("WRITE_EFFORT", "medium")
import agent, routers

agent.STATE = Path(tempfile.mkdtemp())
pick, gate, reply, seen = {}, {}, {}, []
routers.ROUTERS[agent.CONFIG["router"]] = lambda t: dict(category="질문", confidence=0.9, why="가짜", path="가짜") | pick
routers.gate_llm = lambda t: {"승인 필요": 0.0, "대상 모름": 0.0} | gate
class Empty: output = []
def fake(instructions, text, shape, **kw): seen.append((instructions, text, kw)); return Empty, dict(reply)
agent.write = fake
def go(p, g={}, r={}, **kw):
    for d, v in ((pick, p), (gate, g), (reply, r)): d.clear(); d.update(v)
    seen.clear(); return agent.run("시험 문장", **kw)
n = 0
def ok(name, cond):
    global n; n += 1; print("통과" if cond else "실패", name); assert cond, name

DOC = {"질문": "environment.md", "작업 지시": "work_order.md", "불만·교정": "feedback.md", "계속 지킬 규칙": "rules.md"}
head = {k: agent.ref(v).splitlines()[0] for k, v in DOC.items()}
for c in DOC:
    r = go({"category": c}, r={"관계": "이미 있음"}, save=False); ins = seen[0][0]
    ok(f"{c}: 자기 문서만 프롬프트에 들어감", head[c] in ins and not any(h in ins for k, h in head.items() if k != c) and r["evidence"][0] == DOC[c])
    ok(f"{c}: 웹 검색은 질문만", bool(seen[0][2].get("tools")) == (c == "질문"))
ok("승인 필요가 범위 밖보다 먼저", go({"category": "범위 밖"}, {"승인 필요": 1.0}, save=False)["handoff"] == "승인 필요")
ok("범위 밖이 대상 모름보다 먼저", go({"category": "범위 밖"}, {"대상 모름": 1.0}, save=False)["handoff"] == "범위 밖")
ok("확신도 낮으면 묻기", go({"confidence": 0.05}, save=False)["handoff"] == "확신도 낮음")
r = go({"confidence": 0.05}, save=False, answer="응 맞아"); ok("답을 받으면 이어서 처리하고 답도 함께 읽음", r["handoff"] == "없음" and "응 맞아" in seen[0][1])
ok("답을 받아도 승인이 안 됐으면 다시 멈춤", go({"category": "작업 지시"}, {"승인 필요": 1.0}, save=False, answer="글쎄")["handoff"] == "승인 필요")
R = {"규칙": "표는 세 칸까지만 쓴다", "적용_범위": "모든 표", "관련_규칙": ""}; f = agent.STATE / "rules.jsonl"
go({"category": "계속 지킬 규칙"}, r=R | {"관계": "새 규칙"}, save=False); ok("저장을 끄면 파일이 안 생김", not f.exists())
go({"category": "계속 지킬 규칙"}, r=R | {"관계": "새 규칙"}); ok("새 규칙은 저장", len(f.read_text(encoding="utf-8").splitlines()) == 1)
go({"category": "계속 지킬 규칙"}, r=R | {"관계": "이미 있음"}); ok("저장된 규칙을 다음에 읽고, 겹치면 저장 안 함", "세 칸까지만" in seen[0][0] and len(f.read_text(encoding="utf-8").splitlines()) == 1)
r = go({"category": "계속 지킬 규칙"}, r=R | {"관계": "부딪힘"}); ok("부딪히면 저장하지 않고 사람이 정함", "사람이 정해야" in r["result"]["저장"] and len(f.read_text(encoding="utf-8").splitlines()) == 1)
print(f"{n}개 모두 통과")
