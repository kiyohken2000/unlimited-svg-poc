"""Can the zero-shot NLI classifier (bge-m3-zeroshot-v2.0 GGUF) route an edit instruction to the
right kind of operation? It cannot produce ids or colours itself, so this only measures routing.

Each instruction of eval/edit/cases.json is paired with one Japanese hypothesis per route; the
route with the highest entailment logit wins (llama-server /rerank returns that logit).
  text      : set_text (incl. translation)
  color     : set_fill / recolor
  delete    : delete
  transform : set_attr transform
  unsupported
A case with several kinds (cat "multi") counts as correct when the top route is any of them.

Usage:
    uv run python scripts/eval_router.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_edit import PORT, SERVER, stop_server  # noqa: E402

MODEL = ROOT / "models/editllm/bge-m3-zeroshot-v2.0-f16.gguf"
HYP = {
    "text": "この指示は文字の内容を書き換えることを求めている。",
    "color": "この指示は色を変えることを求めている。",
    "delete": "この指示は何かを消すことを求めている。",
    "transform": "この指示は位置や大きさを変えることを求めている。",
    "unsupported": "この指示は新しい絵を描き足すか、形そのものを作り変えることを求めている。",
}
CAT2ROUTE = {"text": {"text"}, "translate": {"text"}, "color": {"color"}, "recolor": {"color"}, "delete": {"delete"},
             "transform": {"transform"}, "unsupported": {"unsupported"}, "multi": {"text", "color"}}


def main() -> None:
    cases = json.loads((ROOT / "eval/edit/cases.json").read_text())
    log = ROOT / "results/edit_eval/router.server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["/usr/bin/time", "-l", str(SERVER), "-m", str(MODEL), "--port", str(PORT), "-ngl", "99",
                             "--embedding", "--pooling", "rank", "-c", "2048", "-ub", "2048", "--no-webui"],
                            stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    routes = list(HYP)
    rows = []
    try:
        for c in cases:
            t0 = time.perf_counter()
            r = httpx.post(f"http://127.0.0.1:{PORT}/rerank", timeout=60,
                           json={"query": c["instruction"], "documents": [HYP[k] for k in routes]}).json()
            ms = (time.perf_counter() - t0) * 1000
            scores = {routes[x["index"]]: round(x["relevance_score"], 3) for x in r["results"]}
            top = max(scores, key=scores.get)
            ok = top in CAT2ROUTE[c["cat"]]
            rows.append({"case": c["id"], "cat": c["cat"], "top": top, "pass": ok, "ms": round(ms, 1), "scores": scores})
            print(f"{c['id']:3} {c['cat']:11} -> {top:11} {'ok ' if ok else 'NG '} {ms:6.1f} ms  {scores}", flush=True)
    finally:
        peak = stop_server(proc, log)
    n = len(rows)
    print(f"== router: {sum(r['pass'] for r in rows)}/{n} correct, mean {sum(r['ms'] for r in rows) / n:.1f} ms "
          f"(5 pairs per instruction), peak {peak} GB")
    with (ROOT / "results/edit_eval/router.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({**r, "server_peak_gb": peak}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
