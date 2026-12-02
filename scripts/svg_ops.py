"""Minimal SVG tooling for the editing use cases (prototype of `usvg summary/apply`).

  normalize IN OUT     give every element a unique id (keeps existing unique ids;
                       on a clash, the paint-server/def element keeps the id and the
                       other element is renamed, so url(#id) references keep working)
  summary IN           JSON summary for an LLM: id, tag, parent, fill, text, bbox
  apply IN OPS OUT     apply a JSON list of operations deterministically

Operations (JSON list of objects):
  {"op": "set_text",  "id": ID, "text": STR}          also drops textLength/lengthAdjust
                                                      (they would squeeze/stretch the new text)
  {"op": "set_attr",  "id": ID, "name": N, "value": V}
  {"op": "set_fill",  "id": ID, "value": COLOR}       on the element and its descendants
  {"op": "recolor",   "from": COLOR, "to": COLOR, "tolerance": 40, "keep_shading": true}
                                                      every fill/stroke/stop-color within
                                                      RGB distance <= tolerance; with
                                                      keep_shading each colour is moved by
                                                      the same offset (to - from), so
                                                      gradients/shades survive
  {"op": "delete",    "id": ID}

Usage:
    uv run python scripts/svg_ops.py normalize out.svg out.norm.svg
    uv run python scripts/svg_ops.py summary out.norm.svg
    uv run python scripts/svg_ops.py apply out.norm.svg ops.json edited.svg
"""

from __future__ import annotations

import io
import json
import math
import re
import sys
from xml.etree import ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
DEF_TAGS = {"linearGradient", "radialGradient", "pattern", "clipPath", "mask", "marker", "symbol", "filter"}
DRAWABLE = {"g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "use", "image"}


def local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def load(path: str) -> ET.ElementTree:
    return ET.parse(path)


def parents(root: ET.Element) -> dict:
    return {c: p for p in root.iter() for c in p}


# ---------------------------------------------------------------- normalize
def normalize(tree: ET.ElementTree) -> dict:
    root = tree.getroot()
    par = parents(root)
    seen: dict[str, ET.Element] = {}
    renamed, added = [], []
    # pass 1: resolve clashes, def elements win
    elems = list(root.iter())
    owners: dict[str, list[ET.Element]] = {}
    for e in elems:
        if "id" in e.attrib:
            owners.setdefault(e.get("id"), []).append(e)
    for i, es in owners.items():
        if len(es) == 1:
            seen[i] = es[0]
            continue
        keeper = next((e for e in es if local(e.tag) in DEF_TAGS), es[0])
        seen[i] = keeper
        n = 2
        for e in es:
            if e is keeper:
                continue
            while f"{i}-{n}" in owners or f"{i}-{n}" in seen:
                n += 1
            e.set("id", f"{i}-{n}")
            seen[f"{i}-{n}"] = e
            renamed.append((i, f"{i}-{n}"))
            n += 1
    # pass 2: ids for drawable elements without one: <parent-id>-<tag>-<k>
    counters: dict[str, int] = {}
    for e in root.iter():
        t = local(e.tag)
        if t not in DRAWABLE or "id" in e.attrib:
            continue
        p = par.get(e)
        base = (p.get("id") if p is not None and p.get("id") else "svg") + f"-{t}"
        k = counters.get(base, 0) + 1
        while f"{base}-{k}" in seen:
            k += 1
        counters[base] = k
        e.set("id", f"{base}-{k}")
        seen[f"{base}-{k}"] = e
        added.append(f"{base}-{k}")
    return {"renamed": renamed, "added": len(added)}


# ---------------------------------------------------------------- summary
def _bboxes(svg_bytes: bytes) -> dict[str, list[float]]:
    try:
        import svgelements as se
    except ImportError:
        return {}
    out = {}
    try:
        doc = se.SVG.parse(io.BytesIO(svg_bytes))
    except Exception:
        return {}
    for el in doc.elements():
        i = getattr(el, "id", None)
        if not i:
            continue
        try:
            bb = el.bbox()
        except Exception:
            bb = None
        if bb and all(math.isfinite(v) for v in bb):
            out[i] = [round(v, 1) for v in bb]
    return out


def summary(tree: ET.ElementTree) -> dict:
    root = tree.getroot()
    par = parents(root)
    buf = io.BytesIO()
    tree.write(buf, encoding="utf-8")
    boxes = _bboxes(buf.getvalue())
    items = []
    for e in root.iter():
        t = local(e.tag)
        if t not in DRAWABLE:
            continue
        p = par.get(e)
        if p is not None and local(p.tag) == "defs":
            continue
        item = {"id": e.get("id"), "tag": t, "parent": p.get("id") if p is not None else None}
        if e.get("fill"):
            item["fill"] = e.get("fill")
        if e.get("stroke"):
            item["stroke"] = e.get("stroke")
        if t == "text":
            item["text"] = "".join(e.itertext())
        if e.get("id") in boxes:
            item["bbox"] = boxes[e.get("id")]
        items.append(item)
    return {"viewBox": root.get("viewBox"), "elements": items}


# ---------------------------------------------------------------- apply
def _rgb(c: str) -> tuple[int, int, int] | None:
    c = c.strip().lower()
    m = re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{6})", c)
    if not m:
        return None
    h = m.group(1)
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _find(root: ET.Element, i: str) -> ET.Element:
    for e in root.iter():
        if e.get("id") == i:
            return e
    raise KeyError(f"no element with id {i!r}")


def apply(tree: ET.ElementTree, ops: list[dict]) -> list[str]:
    root = tree.getroot()
    log = []
    for op in ops:
        kind = op["op"]
        if kind == "set_text":
            e = _find(root, op["id"])
            for c in list(e):
                e.remove(c)
            e.text = op["text"]
            for a in ("textLength", "lengthAdjust"):
                e.attrib.pop(a, None)
            if "data-ocr" in e.attrib:
                e.set("data-ocr", op["text"])
            log.append(f"set_text {op['id']}")
        elif kind == "set_attr":
            _find(root, op["id"]).set(op["name"], str(op["value"]))
            log.append(f"set_attr {op['id']} {op['name']}")
        elif kind == "set_fill":
            e = _find(root, op["id"])
            n = 0
            for x in e.iter():
                if x.get("fill") not in (None, "none") or x is e:
                    x.set("fill", op["value"])
                    n += 1
            log.append(f"set_fill {op['id']} ({n} elements)")
        elif kind == "recolor":
            src, dst, tol = _rgb(op["from"]), op["to"], op.get("tolerance", 40)
            shade = op.get("keep_shading", True)
            dst_rgb = _rgb(dst)

            def new_color(rgb):
                if not shade:
                    return dst
                c = [max(0, min(255, dst_rgb[k] + rgb[k] - src[k])) for k in range(3)]
                return "#%02x%02x%02x" % tuple(c)
            n = 0
            for x in root.iter():
                for a in ("fill", "stroke", "stop-color"):
                    v = x.get(a)
                    rgb = _rgb(v) if v else None
                    if rgb and math.dist(rgb, src) <= tol:
                        x.set(a, new_color(rgb))
                        n += 1
                st = x.get("style")
                if st:
                    def sub(m):
                        nonlocal n
                        rgb = _rgb(m.group(2))
                        if rgb and math.dist(rgb, src) <= tol:
                            n += 1
                            return f"{m.group(1)}{new_color(rgb)}"
                        return m.group(0)
                    x.set("style", re.sub(r"((?:fill|stroke|stop-color)\s*:\s*)(#[0-9a-fA-F]{3,6})", sub, st))
            log.append(f"recolor {op['from']}->{dst} ({n} attributes)")
        elif kind == "delete":
            e = _find(root, op["id"])
            par = parents(root)
            par[e].remove(e)
            log.append(f"delete {op['id']}")
        else:
            raise ValueError(f"unknown op {kind!r}")
    return log


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "normalize" and len(sys.argv) == 4:
        t = load(sys.argv[2])
        print(json.dumps(normalize(t), ensure_ascii=False))
        t.write(sys.argv[3], encoding="utf-8")
    elif cmd == "summary" and len(sys.argv) == 3:
        print(json.dumps(summary(load(sys.argv[2])), ensure_ascii=False, indent=1))
    elif cmd == "apply" and len(sys.argv) == 5:
        t = load(sys.argv[2])
        ops = json.loads(open(sys.argv[3], encoding="utf-8").read())
        print("\n".join(apply(t, ops)))
        t.write(sys.argv[4], encoding="utf-8")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
