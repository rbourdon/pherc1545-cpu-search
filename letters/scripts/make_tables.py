"""Make the tables of this folder from the raw log of the blind readers. No picture and no scan is needed.

  python make_tables.py            reads readings/readings.csv, marks.json, measured.json, meshes/page_z13600
                                   writes the big table of README.md, tables/page_z13600.md, tables/lower_sheet.md, tables/controls.md, tables/numbers.json

For every mark and each scan (rebuilt layers, published scan) it counts
  ink     every score 0 to 3 a fresh reader gave the single picture of the whole mark, in the order of the sets
  names   the letter names most readers had in their list, "k of n" (a reader may name up to three)
  (answers for a part of a mark, void answers and two sets with a further trained ink reader are left out)
  raw     cracks/damage 0 to 3 from readers who saw only raw grey layers
and says whether the mark stands clear of the false shapes (one ink 3, or one raw cracks 3 with damage 1 or less)."""
import collections, csv, json, os, sys
import numpy as np
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(here, "scripts"))
R = list(csv.DictReader(open(os.path.join(here, "readings", "readings.csv"), encoding="utf-8")))
MK = json.load(open(os.path.join(here, "marks.json"))); MS = json.load(open(os.path.join(here, "measured.json")))["marks"]
UM = MK["voxel_um"]


def size_mm(place, surface="page_z13600"):
    """width and height in mm along the flattened sheet"""
    import tifffile
    f = os.path.join(here, "meshes", surface); x, y, z = (tifffile.imread(os.path.join(f, k + ".tif")).astype("f4") for k in "xyz")
    x0, x1, z0, z1 = place; m = (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1) & (y > 0)
    if m.sum() < 50: return None
    p = np.stack([x, y, z], -1); r, c = np.nonzero(m); dc = np.linalg.norm(np.diff(p, axis=1), axis=-1); dr = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    ok = (x > 0); dc[~(ok[:, 1:] & ok[:, :-1])] = np.nan; dr[~(ok[1:] & ok[:-1])] = np.nan
    w = np.nanmedian(dc[r.min():r.max(), c.min():c.max()]) * (c.max() - c.min() + 1); h = np.nanmedian(dr[r.min():r.max(), c.min():c.max()]) * (r.max() - r.min() + 1); return w * UM / 1000, h * UM / 1000


def readings(mark, scan, question): return [r for r in R if r["target"] == mark and r["scan"] == scan and r["question"] == question and not r["part"] and not r["void"] and "trained" not in r["maps"]]


def names(rs):
    c = collections.Counter(k for r in rs for k in set(r["names"]) if k.strip() and k != "."); n = len(rs)
    if not c: return "", 0, n
    top = max(c.values()); return "".join(sorted(k for k in c if c[k] == top)), top, n


def summary(mark, scan):
    a, b = readings(mark, scan, "single picture"), readings(mark, scan, "raw layers"); s = [int(r["score"]) for r in a]; raw = [(int(r["cracks"]), int(r["damage"])) for r in b]; nm, k, n = names(a)
    return dict(ink=s, two_or_more=sum(x >= 2 for x in s), n=len(s), names=nm, names_k=k, raw=raw, clear=any(x == 3 for x in s) or any(c == 3 and d <= 1 for c, d in raw), surfaces=sorted({r["surface"] for r in a}))


def cell(d):
    if not d["n"] and not d["raw"]: return "not read | | "
    t = " ".join(map(str, d["ink"])) or "not read"; nm = f"{', '.join(d['names'])}: {d['names_k']} of {d['n']}" if d["names"] and d["names_k"] > 1 else (("no name twice" if d["n"] > 1 else (", ".join(d["names"]) + ": 1 reader")) if d["names"] else "")
    return f"{t} | {nm} | " + " ".join(f"{c}/{k}" for c, k in d["raw"])


def back(m, scan):
    q = MS.get(m, {}).get(scan, {}).get("back"); return ", ".join(f"{a}" + (f" ({w})" if w is not None and w > 25 else "") for a, w in q) if q else ""


if __name__ == "__main__":
    out, N = [], {}
    word = {"counted": "**counted**", "out": "out", "passes, not counted": "passes, not counted"}
    H = "| mark | x, z in voxels | size, mm | verdict | ink scores | letter named | raw layers | back, % | clear of the false shapes |\n|---|---|---|---|---|---|---|---|---|"
    for scan, title in (("rebuilt", "Rebuilt layers (our own reconstruction from the public X-ray frames)"), ("published", "Published scan 20250821151648")):
        out += [f"## {title}", "", H]
        for m in MK["marks"] + [dict(f, rebuilt="false shape", published="false shape", id="false " + f["id"]) for f in MK["false_shapes"]]:
            i = m["id"].replace("false 6", "6"); d = summary(i, scan); N.setdefault(i, {})[scan] = d; q = size_mm(m["place"], m.get("surface", "page_z13600"))
            x0, x1, z0, z1 = m["place"]; sz = f"{q[0]:.1f} x {q[1]:.1f}" if q else f"{(z1 - z0) * UM / 1000:.1f} high"; v = word.get(m[scan], m[scan])
            if not d["n"] and not d["raw"]: continue
            out.append(f"| {m['id']} | {x0} to {x1}, {z0} to {z1} | {sz} | {v} | {cell(d)} | {back(i, scan)} | {'yes' if d['clear'] else 'no'} |")
        c = [m["id"] for m in MK["marks"] if m[scan] == "counted"]; s = [i for i in c if N[i][scan]["clear"]]
        out += ["", f"Counted: {len(c)} ({', '.join(c)}). Of these, clear of the false shapes: {len(s)} ({', '.join(s)}).", ""]; N[f"count_{scan}"] = dict(counted=c, clear=s)
    low = ["| mark | x in voxels | verdict on rebuilt layers | ink scores | letter named | raw layers | clear | verdict on the published scan | ink scores | letter named | raw layers | clear | remark |", "|" + "---|" * 13]; LW = MK["lower_sheet"]["marks"]
    for m in LW:
        d = {s: summary(m["id"], s) for s in ("rebuilt", "published")}; N[m["id"]] = d; x0, x1 = m["place"][:2]; f = lambda s: f"{word.get(m[s], m[s])} | " + (cell(d[s]) if m[s] != "void" else "void | | ") + (" | yes" if d[s]["clear"] else " | no" if d[s]["n"] else " | ")
        low.append(f"| {m['id']} | {x0 or 'left'} to {x1} | {f('rebuilt')} | {f('published')} | {m['why']} |" if x1 else f"| {m['id']} | | {f('rebuilt')} | {f('published')} | {m['why']} |")
    for s in ("rebuilt", "published"):
        c = [m["id"] for m in LW if m[s] == "counted"]; q = [i for i in c if N[i][s]["clear"]]; N[f"count_lower_{s}"] = dict(counted=c, clear=q); low += ["", f"{'Rebuilt layers' if s == 'rebuilt' else 'Published scan'}: counted {len(c)}, of these clear of the false shapes {len(q)}."]
    page = lambda t: t[:2] in ("1.", "2.", "3.", "4.", "5.") or t.startswith("row ") and t[4] in "12345"; kind = lambda s: {r["question"] for r in R if int(r["set"]) == s}
    sets = sorted({int(r["set"]) for r in R if page(r["target"])}); one = [r for r in R if page(r["target"])]; N["sets_page"] = sets; raw = sum("raw layers" in kind(s) for s in sets)
    ctl = [f"Page at z 13600, rows 1 to 5: {len(sets)} sets, {len(sets) - raw} with ink pictures and {raw} with raw layers, {len(one)} answers about its marks and rows. The controls below were hidden in the same sets.", "", "| control | question | answers | scores (raw layers: cracks/damage) |", "|---|---|---|---|"]; g = collections.defaultdict(collections.Counter)
    for r in R:
        if int(r["set"]) in sets and r["target"].startswith("control"): g[r["target"][9:], r["question"]][r["score"] if r["question"] != "raw layers" else f"{r['cracks']}/{r['damage']}"] += 1
    ctl += [f"| {t} | {q} | {sum(v.values())} | " + ", ".join(f"{k}: {n} times" for k, n in sorted(v.items())) + " |" for (t, q), v in sorted(g.items())]; print("\n".join(ctl[:1]))
    # one table for the README: both scans side by side
    def surf(i, s):
        g = collections.defaultdict(list)
        for r in readings(i, s, "single picture"): g[r["surface"]].append(int(r["score"]))
        return f"{sum(max(v) >= 2 for v in g.values())} of {len(g)}" if g else ""
    def nm(d): return (" " + "/".join(d["names"][:3]) + f" {d['names_k']} of {d['n']}") if d["names_k"] > 1 else ""
    def col(m, i, s):
        d = N[i][s]; v = {"counted": "**counted**", "passes, not counted": "passes"}.get(m[s], "out" if m[s] == "out" else "")
        return f"{v} | {' '.join(map(str, d['ink'])) or 'not read'}{nm(d)} | {surf(i, s)} | {' '.join(f'{c}/{k}' for c, k in d['raw'])} | {back(i, s)}"
    big = ["| mark | x; z in voxels | mm | rebuilt | ink scores, name | surfaces | raw | back % | published | ink scores, name | surfaces | raw | back % | check it failed, or weak point |", "|" + "---|" * 14]
    def row(m, i):
        q = size_mm(m["place"], m.get("surface", "page_z13600")); x0, x1, z0, z1 = m["place"]; big.append(f"| {m['id']} | {x0} to {x1}; {z0} to {z1} | {q[0]:.1f} x {q[1]:.1f} | {col(m, i, 'rebuilt')} | {col(m, i, 'published')} | {m['why']} |")
    order = lambda m: (0 if m["rebuilt"] == "counted" else 1 if m["rebuilt"].startswith("passes") else 2)
    for g, h in ((0, "COUNTED on rebuilt layers"), (1, "PASSES, a lone upright, not counted"), (2, "FALLEN")):
        big.append(f"| **{h}** |" + " |" * 13)
        for m in MK["marks"]:
            if order(m) == g: row(m, m["id"])
    big.append("| **FALSE SHAPES** |" + " |" * 13)
    for f in MK["false_shapes"]: row(dict(f, rebuilt="false", published="false"), f["id"] if f["id"][0] == "6" else "false " + f["id"])
    rd = os.path.join(here, "README.md")
    if os.path.exists(rd):
        x = open(rd, encoding="utf-8").read(); a, b = "<!-- table by scripts/make_tables.py -->", "<!-- end of table -->"
        if a in x: open(rd, "w", encoding="utf-8").write(x[:x.index(a) + len(a)] + "\n" + "\n".join(big) + "\n" + x[x.index(b):])
    os.makedirs(os.path.join(here, "tables"), exist_ok=True); [open(os.path.join(here, "tables", n + ".md"), "w", encoding="utf-8").write(f"# {h}\n\n" + "\n".join(o) + "\n") for n, h, o in (("page_z13600", "Page at z 13600: every mark shown to blind readers", out), ("lower_sheet", "Lower sheet of the four-line page", low), ("controls", "Controls", ctl))]; json.dump(N, open(os.path.join(here, "tables", "numbers.json"), "w"), indent=1, ensure_ascii=False)
    print("\n".join(low)); print({k: (len(v["counted"]), len(v["clear"])) for k, v in N.items() if k.startswith("count")})
