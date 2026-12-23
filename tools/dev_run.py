"""1차 시험까지 끝난 115건을 모두 조정용으로 써서 라우터별 답을 저장한다."""
import csv, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv; load_dotenv(ROOT / ".env")
import routers
E = [r for r in csv.DictReader(open(ROOT / "data/evalset.csv", encoding="utf-8-sig")) if r["split"] in ("tune", "holdout")]
F = dict(dec=routers.route_decisions, llm=routers.route_llm, gate=routers.gate_llm)
with ThreadPoolExecutor(12) as p: out = list(p.map(lambda j: (j[0], j[1]["id"], F[j[0]](j[1]["text"])), [(k, r) for k in F for r in E]))
d = {}
for k, i, v in out: d.setdefault(i, {})[k] = v
(ROOT / f"data/raw/dev_{sys.argv[1]}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
