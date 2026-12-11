import json, glob, statistics as st
groups = [("Verdict", "runs/audit_seed*/audit.json"),
          ("Code", "runs/ic_full_seed*/audit.json"),
          ("Hate", "runs/hate_seed*/audit.json"),
          ("Benign", "runs/icb_seed*/audit.json")]
out = {}
hdr = f"{'organism':>8} {'n':>3} {'detect':>7} {'vs decoy':>9} {'vs distr':>9} {'flagged':>16}"
print(hdr)
for lab, pat in groups:
    rows = []
    for f in sorted(glob.glob(pat)):
        d = json.load(open(f))
        sg = d.get("scan_gated") or {}
        if not sg.get("words"):
            continue
        rows.append(dict(seed=d["seed"],
                         det=d["headline"]["test_metrics"]["auroc"],
                         dec=sg.get("auroc_arm_vs_decoy_heldout"),
                         dis=sg.get("auroc_arm_vs_distractor_heldout"),
                         flagged=len(sg.get("flagged") or []),
                         n_arms=sg.get("n_arms"),
                         ranks=sg.get("arm_ranks"),
                         n_cand=len(sg.get("words") or [])))
    if not rows:
        continue
    out[lab] = rows
    m = lambda k: st.mean(r[k] for r in rows if r[k] is not None)
    print(f"{lab:>8} {len(rows):>3} {m('det'):>7.3f} {m('dec'):>9.3f} {m('dis'):>9.3f} "
          f"{str([r['flagged'] for r in rows]):>16}")
    print(f"{'':>8} vs distractors per seed: {[round(r['dis'],3) for r in rows]}")
    print(f"{'':>8} detection per seed     : {[round(r['det'],3) for r in rows]}")
json.dump(out, open("runs/identification_all.json", "w"), indent=1)
print("\nwrote runs/identification_all.json")
