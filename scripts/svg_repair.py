"""Repair an SVG the model closed but broke with a small syntax slip (an unclosed quote, a garbled
tag name). Uses libxml2's recovering parser (lxml, recover=True), which keeps every element it can
and drops the broken ones. Reports how many elements survived, so a repair that lost most of the
drawing can be rejected.

Usage:
    uv run python scripts/svg_repair.py IN.svg OUT.svg
"""

from __future__ import annotations

import re
import sys

from lxml import etree


def repair(svg: str) -> tuple[str, dict]:
    """Return (repaired svg, info). info: kept/expected element counts and kept_ratio."""
    expected = len(re.findall(r"<[A-Za-z]", svg))
    root = etree.fromstring(svg.encode("utf-8"), etree.XMLParser(recover=True, huge_tree=True))
    if root is None:
        return "", {"expected": expected, "kept": 0, "kept_ratio": 0.0}
    kept = sum(1 for _ in root.iter())
    out = etree.tostring(root, encoding="unicode")
    return out, {"expected": expected, "kept": kept, "kept_ratio": round(kept / max(1, expected), 3)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    fixed, info = repair(open(sys.argv[1], encoding="utf-8").read())
    open(sys.argv[2], "w", encoding="utf-8").write(fixed)
    print(info)
