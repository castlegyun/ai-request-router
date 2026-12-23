"""조정용으로 라우터를 돌려 결과를 저장한다. 채점은 evaluate.py가 한다. 사용: python tools/tune_run.py <이름> <라우터> [base]"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv; load_dotenv(ROOT / ".env")
import routers, time
name, router = sys.argv[1:3]; prompt = "" if "base" in sys.argv else routers.PRIORITY
rows = [json.loads(l) for l in open(ROOT / "data/raw/tune_gpt.jsonl", encoding="utf-8")]
def f(x):
    t = time.time(); r = getattr(routers, router)(x["clean_text"]) if router.startswith("gate") else routers.ROUTERS[router](x["clean_text"], prompt)
    return dict(id=x["id"], sec=round(time.time() - t, 2), **r)
with ThreadPoolExecutor(8) as p: out = list(p.map(f, rows))
(ROOT / "runs").mkdir(exist_ok=True)
(ROOT / f"runs/tune_{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
