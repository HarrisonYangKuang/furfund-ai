#!/usr/bin/env python3
"""Convert # %% / # %% [markdown] annotated Python script to a valid Jupyter .ipynb notebook."""
import json, pathlib, sys

src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
dst = pathlib.Path(sys.argv[2])

cells = []
lines = src.splitlines(keepends=True)
cur_type = None
cur_lines = []

def flush():
    if cur_type is None:
        return
    # Trim leading/trailing blank lines inside cell
    while cur_lines and cur_lines[0].strip() == "":
        cur_lines.pop(0)
    while cur_lines and cur_lines[-1].strip() == "":
        cur_lines.pop()
    if not cur_lines:
        return
    if cur_type == "markdown":
        md = [l[2:] if l.startswith("# ") else (l[1:] if l.startswith("#") else l) for l in cur_lines]
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": md,
        })
    else:
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": cur_lines,
        })

for line in lines:
    stripped = line.strip()
    if stripped.startswith("# %% [markdown]"):
        flush()
        cur_type = "markdown"
        cur_lines = []
    elif stripped.startswith("# %%"):
        flush()
        cur_type = "code"
        cur_lines = []
    else:
        if cur_type is None:
            cur_type = "code"
        cur_lines.append(line)
flush()

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {len(cells)} cells to {dst}")
