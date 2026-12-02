#!/usr/bin/env python
"""Per-image pixel diff of two screens.py output dirs.

usage: screendiff.py DIR_A DIR_B [--diffdir DIR] [--out FILE]
For each PNG present in either dir: differing pixel count, max channel delta, and a diff
PNG (differing pixels red, scaled by delta, over a dimmed copy of A).  Exit 1 if any differ.
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H
import numpy as np


def load(path):
    import pygame
    s = pygame.image.load(path)
    return pygame.surfarray.array3d(s).astype(np.int16)   # (w, h, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--diffdir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import pygame
    names = sorted({os.path.basename(p) for d in (a.a, a.b) for p in glob.glob(os.path.join(d, "*.png"))})
    diffdir = a.diffdir or os.path.join(a.b, "diff")
    rows, bad = [], 0
    for name in names:
        pa, pb = os.path.join(a.a, name), os.path.join(a.b, name)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            rows.append({"image": name, "status": "missing in " + ("A" if not os.path.exists(pa) else "B")})
            bad += 1
            continue
        A, B = load(pa), load(pb)
        if A.shape != B.shape:
            rows.append({"image": name, "status": "size mismatch", "a": list(A.shape), "b": list(B.shape)})
            bad += 1
            continue
        d = np.abs(A - B)
        per_px = d.max(axis=2)
        n_diff = int(np.count_nonzero(per_px))
        row = {"image": name, "status": "same" if n_diff == 0 else "diff",
               "diff_pixels": n_diff, "total_pixels": int(per_px.size),
               "diff_frac": n_diff / per_px.size, "max_delta": int(d.max())}
        if n_diff:
            bad += 1
            os.makedirs(diffdir, exist_ok=True)
            img = (A // 3).astype(np.uint8)
            mask = per_px > 0
            img[mask] = 0
            img[mask, 0] = np.clip(80 + per_px[mask] * 2, 0, 255).astype(np.uint8)
            dp = os.path.join(diffdir, name.replace(".png", "_diff.png"))
            pygame.image.save(pygame.surfarray.make_surface(img), dp)
            row["diff_png"] = dp
        rows.append(row)
    summary = {"a": a.a, "b": a.b, "images": len(names), "differing": bad, "rows": rows}
    H.write_json(a.out or os.path.join(a.b, "screendiff.json"), summary)
    for r in rows:
        if r["status"] != "same":
            print("DIFF %-28s %s" % (r["image"], {k: r[k] for k in r if k in ("status", "diff_pixels", "max_delta")}))
    print("screendiff: %d images, %d differing" % (len(names), bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
