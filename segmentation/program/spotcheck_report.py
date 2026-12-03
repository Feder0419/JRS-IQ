"""Turn the spot-check answers into accuracy figures for the report.

Reads the CSV exported from the spot-check page and the sample.json written
by make_spotcheck.py. Each stratum's accuracy is reported with a Wilson 95%
interval; the overall figures reweight strata by their real size (stratified
estimate with finite-population correction), so the deliberate oversampling
of rare forms does not skew them.

Metrics:
  boundaries   record starts and ends on the right pages
  form type    filed form code is right ("can't tell" answers excluded)
  orientation  every page of the record is upright
  all correct  all three at once, per record
  exclusion    pages left in _unclassified really belong to no form

Writes <spotcheck dir>/spotcheck_report.md and .json, and lists every
record marked wrong.

Usage:
    python spotcheck_report.py path/to/spotcheck_results.csv [--dir ../../segmented_form/spotcheck]
"""
import argparse
import json
import math
from pathlib import Path

import store

Z = 1.96


def wilson(k, n):
    if n == 0:
        return None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def stratified(cells):
    """cells: [(population N_h, successes k_h, answered n_h)] -> (estimate, low, high)"""
    cells = [c for c in cells if c[2] > 0]
    total = sum(c[0] for c in cells)
    if not total:
        return None
    est = sum(N / total * k / n for N, k, n in cells)
    var = 0.0
    for N, k, n in cells:
        p, w = k / n, N / total
        fpc = (N - n) / (N - 1) if N > 1 else 0.0
        var += w * w * p * (1 - p) / max(n - 1, 1) * fpc
    h = Z * math.sqrt(var)
    return est, max(0.0, est - h), min(1.0, est + h)


def fmt(r):
    return "n/a" if r is None else f"{r[0]:.1%} ({r[1]:.1%}-{r[2]:.1%})"


METRICS = {
    "boundaries": (lambda a: a["boundary"] == "correct", lambda a: bool(a["boundary"])),
    "form type": (lambda a: a["form"] == "correct", lambda a: a["form"] in ("correct", "wrong")),
    "orientation": (lambda a: a["orientation"] == "ok", lambda a: bool(a["orientation"])),
    "all correct": (lambda a: a["boundary"] == "correct" and a["form"] == "correct" and a["orientation"] == "ok",
                    lambda a: bool(a["boundary"] and a["form"] in ("correct", "wrong") and a["orientation"])),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results")
    ap.add_argument("--dir", default=str(store.HERE.parents[1] / "segmented_form" / "spotcheck"))
    args = ap.parse_args()

    meta = json.loads((Path(args.dir) / "sample.json").read_text(encoding="utf-8"))
    answers = {r["key"]: r for r in store.read_csv(args.results)}
    strata = meta["strata"]
    by_stratum = {}
    for it in meta["items"]:
        a = answers.get(it["key"])
        if a:
            by_stratum.setdefault(it["stratum"], []).append(a)

    lines = ["# Spot-check results", "",
             f"{len(answers)} of {meta['n']} sampled records answered (random seed {meta['seed']}). "
             "Figures are accuracy with a 95% confidence interval.", ""]
    out = dict(strata={}, overall={})

    form_strata = sorted(s for s in strata if not s.startswith("_"))
    lines += ["## Per stratum", "",
              "| stratum | records | sampled | " + " | ".join(METRICS) + " |",
              "|---|---|---|" + "---|" * len(METRICS)]
    for s in form_strata + ["_needs_review"]:
        if s not in strata:
            continue
        rows = by_stratum.get(s, [])
        res = {}
        for name, (ok, counted) in METRICS.items():
            if s == "_needs_review" and name in ("form type", "all correct"):
                res[name] = None  # not filed under a form - judged separately below
                continue
            c = [a for a in rows if counted(a)]
            res[name] = wilson(sum(ok(a) for a in c), len(c))
        out["strata"][s] = {k: v for k, v in res.items()}
        lines.append(f"| {s} | {strata[s]['population']} | {len(rows)} | " +
                     " | ".join(fmt(res[m]) for m in METRICS) + " |")

    lines += ["", "## Overall (weighted by stratum size)", ""]
    for name, (ok, counted) in METRICS.items():
        use = form_strata if name in ("form type", "all correct") else form_strata + ["_needs_review"]
        cells = []
        for s in use:
            if s in strata:
                c = [a for a in by_stratum.get(s, []) if counted(a)]
                cells.append((strata[s]["population"], sum(ok(a) for a in c), len(c)))
        r = stratified(cells)
        out["overall"][name] = r
        scope = "records filed under a form" if name in ("form type", "all correct") else "all records"
        lines.append(f"- **{name}** ({scope}): {fmt(r)}")

    nr = [a for a in by_stratum.get("_needs_review", []) if a["form"] in ("correct", "wrong")]
    if nr:
        r = wilson(sum(a["form"] == "correct" for a in nr), len(nr))
        out["overall"]["needs_review guess"] = r
        lines.append(f"- **system guess for _needs_review records** (not filed): {fmt(r)}")
    ex = [a for a in by_stratum.get("_unclassified", []) if a["excluded_ok"]]
    if ex:
        r = wilson(sum(a["excluded_ok"] == "yes" for a in ex), len(ex))
        out["overall"]["exclusion"] = r
        lines.append(f"- **pages correctly left out** (_unclassified): {fmt(r)}")

    wrong = [a for a in answers.values()
             if a.get("boundary") in ("missing", "extra", "both") or a.get("form") == "wrong"
             or a.get("orientation") == "bad" or a.get("excluded_ok") == "no"]
    lines += ["", f"## Records marked wrong ({len(wrong)})", ""]
    for a in wrong:
        what = [x for x, bad in (("boundary: " + a["boundary"], a["boundary"] not in ("", "correct")),
                                 (f"form: {a['form_type']} -> {a['actual_form'] or '?'}", a["form"] == "wrong"),
                                 ("orientation", a["orientation"] == "bad"),
                                 ("should be in a form", a["excluded_ok"] == "no")) if bad]
        lines.append(f"- #{a['n']} {a['file']} p{a['first_page']}-{a['last_page']}: {'; '.join(what)}"
                     + (f" - {a['notes']}" if a["notes"] else ""))

    md = "\n".join(lines) + "\n"
    (Path(args.dir) / "spotcheck_report.md").write_text(md, encoding="utf-8")
    (Path(args.dir) / "spotcheck_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
