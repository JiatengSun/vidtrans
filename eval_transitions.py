import argparse, json, re
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import statistics as stats

CANON_TAGS = {"hard","fade-in","fade-out","fade","dissolve","motion","wipe","unknown"}
TAG_SYNONYMS = {
    "cut":"hard",
    "soft":"dissolve",
    "gradual":"dissolve",
    "fadein":"fade-in",
    "fadeout":"fade-out",
    "fadin":"fade-in",
    "fadout":"fade-out",
}

def canon_tag(t: Optional[str]) -> str:
    if not t: return "unknown"
    t = t.strip().lower()
    t = TAG_SYNONYMS.get(t, t)
    return t if t in CANON_TAGS else "unknown"

def parse_ts(s: str) -> float:
    s = s.strip()
    if not s: return None
    if re.match(r"^\d+(\.\d+)?$", s):  # "12.34"
        return float(s)
    m = re.match(r"^(?:(\d+):)?(\d+):([0-9.]+)$", s)  # "HH:MM:SS.mmm" or "M:SS.mmm"
    if not m:
        raise ValueError(f"Bad timestamp: {s}")
    hh = int(m.group(1) or 0)
    mm = int(m.group(2))
    ss = float(m.group(3))
    return hh*3600 + mm*60 + ss

def load_gt(path: Path) -> List[Tuple[float, Optional[str]]]:
    gt = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"): continue
        if "," in line:
            ts, kind = line.split(",", 1)
            gt.append((parse_ts(ts), canon_tag(kind)))
        else:
            gt.append((parse_ts(line), None))
    return sorted(gt, key=lambda x: x[0])

def load_pred(path: Path) -> List[Tuple[float, str, float]]:
    txt = path.read_text(encoding="utf-8")
    preds = []
    # Try JSON first
    try:
        data = json.loads(txt)
        for d in data:
            preds.append((float(d["time_sec"]), canon_tag(d.get("kind","unknown")), float(d.get("score",1.0))))
        return sorted(preds, key=lambda x: x[0])
    except json.JSONDecodeError:
        pass
    # Fallback: stamp lines "HH:MM:SS.mmm <TAB> kind <TAB> score"
    for line in txt.splitlines():
        parts = [p for p in re.split(r"\s+", line.strip()) if p]
        if not parts: continue
        t = parse_ts(parts[0])
        kind = canon_tag(parts[1]) if len(parts) > 1 else "unknown"
        score = float(parts[2]) if len(parts) > 2 else 1.0
        preds.append((t, kind, score))
    return sorted(preds, key=lambda x: x[0])

def greedy_match(gt, pr, tol: float, type_strict: bool):
    used_pr = set()
    matches = []
    for gi, (gt_t, gt_kind) in enumerate(gt):
        best_j = None
        best_abs = None
        for pj, (pr_t, pr_kind, _) in enumerate(pr):
            if pj in used_pr: continue
            if type_strict and gt_kind and pr_kind and gt_kind != pr_kind:
                continue
            diff = pr_t - gt_t
            if abs(diff) <= tol and (best_abs is None or abs(diff) < best_abs):
                best_abs = abs(diff)
                best_j = pj
        if best_j is not None:
            used_pr.add(best_j)
            matches.append((gi, best_j, pr[best_j][0] - gt_t))
    missed = [i for i in range(len(gt)) if i not in [m[0] for m in matches]]
    extra  = [j for j in range(len(pr)) if j not in used_pr]
    return matches, missed, extra

def per_tag_breakdown(gt, pr, matches):
    gt_by_tag: Dict[str, List[int]] = {}
    for i,(t,k) in enumerate(gt):
        tag = k if k else "unknown"
        gt_by_tag.setdefault(tag, []).append(i)
    pr_by_tag: Dict[str, List[int]] = {}
    for j,(t,k,s) in enumerate(pr):
        pr_by_tag.setdefault(k, []).append(j)

    rows = []
    for tag in sorted(CANON_TAGS):
        gt_idxs = gt_by_tag.get(tag, [])
        pr_idxs = pr_by_tag.get(tag, [])
        m = sum(1 for gi, pj, _ in matches if (gi in gt_idxs) and (pj in pr_idxs))
        g = len(gt_idxs)
        p = len(pr_idxs)
        P = m / (p if p else 1)
        R = m / (g if g else 1)
        F1 = 0.0 if (P+R)==0 else 2*P*R/(P+R)
        rows.append((tag, g, p, m, P, R, F1))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="ground_truth.txt")
    ap.add_argument("--pred", required=True, help="pred file: JSON from test_method or stamp list")
    ap.add_argument("--tol-sec", type=float, default=0.5, help="tolerance window in seconds")
    ap.add_argument("--type-strict", action="store_true", help="require matching tags when GT tag is present")
    args = ap.parse_args()

    gt = load_gt(Path(args.gt))
    pr = load_pred(Path(args.pred))

    matches, missed, extra = greedy_match(gt, pr, args.tol_sec, args.type_strict)

    P = len(matches) / (len(pr) if pr else 1)
    R = len(matches) / (len(gt) if gt else 1)
    F1 = 0.0 if (P+R)==0 else 2*P*R/(P+R)
    offsets = [off for _,_,off in matches]
    mae = stats.fmean(abs(o) for o in offsets) if offsets else 0.0
    med = stats.median(offsets) if offsets else 0.0

    print("== Transition Detection Evaluation ==")
    print(f"GT: {len(gt)} | Pred: {len(pr)} | Matches: {len(matches)} | Missed: {len(missed)} | Extra: {len(extra)}")
    print(f"Tolerance: ±{args.tol_sec:.3f}s | Type strict: {args.type_strict}")
    print(f"Precision: {P:.3f}  Recall: {R:.3f}  F1: {F1:.3f}")
    print(f"Timing error: MAE={mae:.3f}s  Median={med:+.3f}s")

    if matches:
        print("\n-- Matched offsets (s) --")
        print(", ".join(f"{o:+.3f}" for *_,o in matches[:50]) + (" ..." if len(matches)>50 else ""))

    rows = per_tag_breakdown(gt, pr, matches)
    print("\n== Per-Tag Breakdown ==")
    print("tag          GT   Pred  Match   P      R      F1")
    for tag,g,p,m,P_tag,R_tag,F1_tag in rows:
        print(f"{tag:10s}  {g:4d}  {p:5d}  {m:5d}  {P_tag:5.3f}  {R_tag:5.3f}  {F1_tag:5.3f}")

    if missed:
        print("\n-- Missed GT --")
        for i in missed[:100]:
            t, k = gt[i]
            print(f"  {i:3d}  {t:9.3f}s  ({k or 'any'})")
        if len(missed) > 100: print("  ...")

    if extra:
        print("\n-- Extra predictions (FP) --")
        for j in extra[:100]:
            t, k, s = pr[j]
            print(f"  {j:3d}  {t:9.3f}s  {k}  score={s:.3f}")
        if len(extra) > 100: print("  ...")

if __name__ == "__main__":
    main()
