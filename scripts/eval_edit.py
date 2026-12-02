"""Can a local LLM turn a Japanese edit instruction into svg_ops operations? (REPORT §7 item 2)

For each model (GGUF, served by llama-server, Metal) and each case in eval/edit/cases.json:
  * the prompt = op reference + a compact summary of the SVG (scripts/svg_ops.py summary) + instruction
  * output is constrained to {"ops": [...]} with a JSON schema (llama-server response_format), greedy
  * the ops are applied with svg_ops.apply; the result is scored against the gold ops' result

Scoring compares the final document state, not the op list, so different but equivalent edits pass
(fill on a group vs on its child, any shade of "green" when the instruction says green):
  leaves  = drawable non-group elements outside <defs>, plus gradient <stop>s
  per leaf: present?, effective fill/stroke (inherited), text, bbox (svgelements, non-text)
  text    : equal to gold, or matching the case's regex (text_re) when wording is free
  colour  : within RGB distance 40 of gold, or inside the case's colour family (family / family_all)
  bbox    : within 3 units of gold (moves / scaling)
A case passes only if every leaf matches. An op that cannot be applied (unknown id ...) fails the case.

Usage:
    uv run python scripts/eval_edit.py --models Qwen3.5-4B-Q4_K_M [--think] [--cases F1 S2]
Writes results/edit_eval/<model>[+think].jsonl and prints a summary.
"""

from __future__ import annotations

import argparse
import colorsys
import copy
import io
import json
import math
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx
from PIL import ImageColor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import svg_ops  # noqa: E402

SERVER = ROOT / "llama.cpp/build/bin/llama-server"
MODELS = ROOT / "models/editllm"
DOCS = ROOT / "eval/edit/docs"
PORT = 8099
JP = re.compile(r"[぀-ヿ㐀-鿿ｦ-ﾟ]")

SYSTEM = """You edit SVG documents by emitting operations. You never write SVG yourself.
You get a summary of the document: one line per element
  id | tag | parent id | fill | stroke | "text" | bbox [x0 y0 x1 y1] (viewBox units)
Groups (tag g) contain the elements below them; a fill set on a group is inherited by children without their own fill.

Operations (answer with JSON {"ops": [...]}):
  {"op":"set_text","id":ID,"text":STR}                 replace the text of a <text> element
  {"op":"set_fill","id":ID,"value":"#rrggbb"}          fill colour of an element (and its filled descendants)
  {"op":"set_attr","id":ID,"name":NAME,"value":STR}    any attribute, e.g. transform="translate(dx dy)"
  {"op":"recolor","from":"#rrggbb","to":"#rrggbb","tolerance":N,"keep_shading":true}
                                                       every colour within RGB distance N of `from`
                                                       is shifted to `to`; keeps gradients/shading
  {"op":"delete","id":ID}                              remove an element (a group removes its children)
Rules:
- Use only ids that appear in the summary. Use hex colours.
- Change only what the instruction asks for.
- When the request cannot be done with these operations (drawing new shapes, editing path geometry,
  restyling lines ...), answer {"ops": []}."""

OP_SCHEMA = {
    "type": "object",
    "properties": {"ops": {"type": "array", "items": {"anyOf": [
        {"type": "object", "properties": {"op": {"const": "set_text"}, "id": {"type": "string"}, "text": {"type": "string"}},
         "required": ["op", "id", "text"], "additionalProperties": False},
        {"type": "object", "properties": {"op": {"const": "set_fill"}, "id": {"type": "string"}, "value": {"type": "string"}},
         "required": ["op", "id", "value"], "additionalProperties": False},
        {"type": "object", "properties": {"op": {"const": "set_attr"}, "id": {"type": "string"}, "name": {"type": "string"},
                                          "value": {"type": "string"}},
         "required": ["op", "id", "name", "value"], "additionalProperties": False},
        {"type": "object", "properties": {"op": {"const": "recolor"}, "from": {"type": "string"}, "to": {"type": "string"},
                                          "tolerance": {"type": "integer"}, "keep_shading": {"type": "boolean"}},
         "required": ["op", "from", "to", "tolerance", "keep_shading"], "additionalProperties": False},
        {"type": "object", "properties": {"op": {"const": "delete"}, "id": {"type": "string"}},
         "required": ["op", "id"], "additionalProperties": False},
    ]}}},
    "required": ["ops"], "additionalProperties": False,
}


# ------------------------------------------------------------------ prompt
def summary_text(doc: str) -> str:
    s = svg_ops.summary(svg_ops.load(str(DOCS / f"{doc}.svg")))
    colours = sorted(set(re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", (DOCS / f"{doc}.svg").read_text())))
    lines = [f"viewBox {s['viewBox']}", f"all colours used (incl. gradients): {' '.join(colours)}"]
    for e in s["elements"]:
        bb = " ".join(str(round(v)) for v in e["bbox"]) if "bbox" in e else ""
        if e["tag"] == "text" and bb:
            bb = " ".join(bb.split()[:2])  # text bbox is only the anchor point
        txt = json.dumps(e["text"], ensure_ascii=False) if "text" in e else ""
        lines.append(" | ".join([e["id"], e["tag"], e.get("parent") or "-", e.get("fill", ""), e.get("stroke", ""), txt, f"[{bb}]"]))
    return "\n".join(lines)


# ------------------------------------------------------------------ state + scoring
def _rgb(v: str | None):
    if not v or v in ("none", "transparent") or v.startswith("url("):
        return None
    try:
        return ImageColor.getrgb(v.strip())[:3]
    except ValueError:
        return None


def _family(rgb) -> set[str]:
    r, g, b = (x / 255 for x in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360
    f = set()
    if v <= 0.25:
        f.add("black")
    if s <= 0.12 and v >= 0.93:
        f.add("white")
    if s <= 0.15 and v >= 0.75:
        f.add("lightgray")
    if s >= 0.3 and v >= 0.25:
        if h < 15 or h >= 345:
            f.add("red")
            if s >= 0.5 and v <= 0.9:
                f.add("deepred")
        if 15 <= h < 45 and v >= 0.6:
            f.add("orange")
        if 10 <= h < 50 and v < 0.75:
            f.add("brown")
        if 45 <= h < 70:
            f.add("yellow")
        if 300 <= h < 345:
            f.add("pink")
    if s >= 0.08 and 75 <= h < 170 and v >= 0.2:  # 0.08: pale greens such as #dbfbdf still read as green
        f.add("green")
    if s >= 0.25 and 190 <= h < 255:
        f.add("blue")
    if s >= 0.25 and 255 <= h < 300:
        f.add("purple")
    return f


def state(tree: ET.ElementTree) -> dict:
    root = tree.getroot()
    par = svg_ops.parents(root)

    def inherited(e, attr, default):
        x = e
        while x is not None:
            v = x.get(attr)
            st = x.get("style")
            if st:
                m = re.search(rf"(?:^|;)\s*{attr}\s*:\s*([^;]+)", st)
                if m:
                    v = m.group(1).strip()
            if v is not None:
                return v
            x = par.get(x)
        return default

    buf = io.BytesIO()
    tree.write(buf, encoding="utf-8")
    boxes = svg_ops._bboxes(buf.getvalue())
    out = {}
    for e in root.iter():
        t = svg_ops.local(e.tag)
        anc, x = [], par.get(e)
        while x is not None:
            anc.append(svg_ops.local(x.tag))
            x = par.get(x)
        if t == "stop":
            grad = par[e]
            k = f"stop:{grad.get('id')}:{list(grad).index(e)}"
            out[k] = {"stop": inherited(e, "stop-color", "#000000")}
            continue
        if t not in svg_ops.DRAWABLE or t == "g" or "defs" in anc or any(a in svg_ops.DEF_TAGS for a in anc):
            continue
        item = {"fill": inherited(e, "fill", "#000000"), "stroke": inherited(e, "stroke", "none")}
        if t == "text":
            item["text"] = "".join(e.itertext())
        elif e.get("id") in boxes:
            item["bbox"] = boxes[e.get("id")]
        out[e.get("id")] = item
    return out


def compare(case: dict, orig: dict, gold: dict, pred: dict) -> list[str]:
    errs = []
    if set(gold) != set(pred):
        miss, extra = set(gold) - set(pred), set(pred) - set(gold)
        if miss:
            errs.append(f"deleted wrongly: {sorted(miss)[:4]}")
        if extra:
            errs.append(f"not deleted: {sorted(extra)[:4]}")
    fam = case.get("family", {})
    fam_all = case.get("family_all", {})
    text_re = case.get("text_re", {})
    for k in set(gold) & set(pred):
        g, p, o = gold[k], pred[k], orig.get(k, {})
        if "text" in g:
            if k in text_re:
                ok = re.search(text_re[k], p["text"]) is not None
                if case.get("need_jp") and not JP.search(p["text"]):
                    ok = False
                if case.get("need_no_jp") and JP.search(p["text"]):
                    ok = False
            else:
                ok = p["text"] == g["text"]
            if not ok:
                errs.append(f"text {k}: {p['text']!r} (want {g['text']!r})")
        for a in ("fill", "stroke", "stop"):
            if a not in g:
                continue
            key = f"{k}:{a}"
            gv, pv, ov = g[a], p[a], o.get(a)
            prgb, grgb, orgb = _rgb(pv), _rgb(gv), _rgb(ov)
            if key in fam:
                ok = prgb is not None and fam[key] in _family(prgb)
            elif fam_all and orgb is not None and (set(fam_all) & _family(orgb)):
                want = fam_all[next(iter(set(fam_all) & _family(orgb)))]
                ok = prgb is not None and want in _family(prgb)
                # borderline shades the gold leaves alone (e.g. a tan) may also stay as they are
                if not ok and grgb and prgb and math.dist(grgb, orgb) <= 40:
                    ok = math.dist(prgb, orgb) <= 40
            elif grgb is not None and prgb is not None:
                ok = math.dist(grgb, prgb) <= 40
            else:
                ok = str(gv).strip().lower() == str(pv).strip().lower()
            if not ok:
                errs.append(f"{a} {k}: {pv} (want {gv}{' ~' + fam.get(key, '') if key in fam else ''})")
        if "bbox" in g and "bbox" in p and max(abs(x - y) for x, y in zip(g["bbox"], p["bbox"])) > 3:
            errs.append(f"bbox {k}: {p['bbox']} (want {g['bbox']})")
    return errs


def run_ops(doc: str, ops: list, lenient: bool = False) -> tuple[dict | None, str | None]:
    """lenient: skip a delete whose id is already gone (e.g. a child deleted after its group)."""
    tree = svg_ops.load(str(DOCS / f"{doc}.svg"))
    if lenient:
        ids = {e.get("id") for e in tree.getroot().iter()}
        kept, gone = [], set()
        for op in ops:
            if op.get("op") == "delete":
                if op.get("id") in gone:
                    continue
                el = next((e for e in tree.getroot().iter() if e.get("id") == op.get("id")), None)
                if el is not None:
                    gone |= {x.get("id") for x in el.iter()}
            kept.append(op)
        ops = kept
        del ids
    try:
        svg_ops.apply(tree, ops)
    except Exception as e:  # noqa: BLE001 - any failure to apply counts against the model
        return None, f"apply: {type(e).__name__}: {e}"
    return state(tree), None


# ------------------------------------------------------------------ server
def start_server(model: Path, log: Path) -> subprocess.Popen:
    cmd = ["/usr/bin/time", "-l", str(SERVER), "-m", str(model), "--port", str(PORT), "-ngl", "99",
           "-c", "16384", "--jinja", "--no-webui", "-np", "1"]
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    for _ in range(240):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not start")


def stop_server(proc: subprocess.Popen, log: Path) -> float | None:
    kids = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
    for k in kids:
        subprocess.run(["kill", "-INT", k])
    proc.wait(timeout=60)
    m = re.search(r"(\d+)\s+peak memory footprint", log.read_text(errors="ignore"))
    return round(int(m.group(1)) / 1e9, 2) if m else None


def ask(case: dict, think: bool) -> dict:
    user = f"Document summary:\n{summary_text(case['doc'])}\n\nInstruction: {case['instruction']}"
    body = {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "temperature": 0, "max_tokens": 6000 if think else 1500,
        "response_format": {"type": "json_schema", "json_schema": {"name": "ops", "schema": OP_SCHEMA}},
        "chat_template_kwargs": {"enable_thinking": think},
    }
    t0 = time.perf_counter()
    r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, timeout=900)
    wall = time.perf_counter() - t0
    r.raise_for_status()
    d = r.json()
    msg = d["choices"][0]["message"]
    tm = d.get("timings", {})
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "", "wall_s": round(wall, 2),
            "prompt_tokens": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
            "gen_tokens": tm.get("predicted_n"), "gen_ms": tm.get("predicted_ms")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="GGUF stems in models/editllm")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    ap.add_argument("--gold-only", action="store_true", help="only check that every gold answer scores as a pass")
    ap.add_argument("--rescore", action="store_true", help="score the saved ops again (strict and lenient) without running models")
    args = ap.parse_args()
    cases = json.loads((ROOT / "eval/edit/cases.json").read_text())
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases]
    origs = {c["doc"]: state(svg_ops.load(str(DOCS / f"{c['doc']}.svg"))) for c in cases}
    golds = {c["id"]: run_ops(c["doc"], c["gold"])[0] for c in cases}
    for c in cases:  # the gold must differ from the original, unless nothing should change
        if (golds[c["id"]] == origs[c["doc"]]) != (not c["gold"]):
            sys.exit(f"gold of {c['id']} does not change the document")
    if args.gold_only:
        for c in cases:
            print(c["id"], compare(c, origs[c["doc"]], golds[c["id"]], golds[c["id"]]) or "ok")
        return

    out_dir = ROOT / "results/edit_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        byid = {c["id"]: c for c in cases}
        for name in args.models:
            path = out_dir / f"{name}.jsonl"
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            for r in rows:
                c = byid[r["case"]]
                for mode, lenient in (("", False), ("_lenient", True)):
                    if r["ops"] is None:
                        continue
                    st, err = run_ops(c["doc"], r["ops"], lenient)
                    errs = [err] if err else compare(c, origs[c["doc"]], golds[c["id"]], st)
                    r["pass" + mode], r["errors" + mode] = not errs, errs
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            print(f"{name}: strict {sum(r['pass'] for r in rows)}/{len(rows)}, "
                  f"lenient {sum(r.get('pass_lenient', False) for r in rows)}/{len(rows)}")
        return
    for name in args.models:
        tag = name + ("+think" if args.think else "")
        log = out_dir / f"{tag}.server.log"
        proc = start_server(MODELS / f"{name}.gguf", log)
        rows = []
        try:
            ask(cases[0], args.think)  # warm-up (Metal kernels, first prompt)
            for c in cases:
                res = ask(c, args.think)
                try:
                    ops = json.loads(res["content"])["ops"]
                    st, err = run_ops(c["doc"], ops)
                except (json.JSONDecodeError, KeyError, TypeError) as e:
                    ops, st, err = None, None, f"json: {e}"
                errs = [err] if err else compare(c, origs[c["doc"]], golds[c["id"]], st)
                row = {"model": tag, "case": c["id"], "cat": c["cat"], "pass": not errs, "errors": errs, "ops": ops, **res}
                rows.append(row)
                print(f"{tag} {c['id']:3} {'PASS' if not errs else 'fail'} {res['wall_s']:6.2f}s  {'; '.join(errs)[:150]}", flush=True)
        finally:
            peak = stop_server(proc, log)
        for r in rows:
            r["server_peak_gb"] = peak
        with (out_dir / f"{tag}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = len(rows)
        print(f"== {tag}: {sum(r['pass'] for r in rows)}/{n} pass, mean {sum(r['wall_s'] for r in rows) / n:.2f}s, peak {peak} GB", flush=True)


if __name__ == "__main__":
    main()
