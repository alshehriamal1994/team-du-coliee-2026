"""Ensemble composition and selection-bias checks (Manuscript 1, revision).

Answers the reviewers' questions on the policy bootstrap and on ensemble
composition, using the recorded predictions only (no new inference):
  - how sensitive the vote policy is to the draw of the 5,000 candidate votes;
  - the selection bias of choosing committee membership on validation data;
  - votes restricted to one configuration per base model (policy bootstrap
    and four-year rotation);
  - architecture vs base-model vs prompt diversity in 50,000 random votes.

Gate: the published policy means (88.9 single, 91.4 committee) must reproduce
with the published seed before anything new is computed.

Writes composition_review_numbers.json.
"""
import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np
import selection_policy_analysis as b

HERE = Path(__file__).parent
led = json.loads((HERE / "appendix_pool_numbers.json").read_text())
info = {e["expert_id"]: e for e in led["experts"]}

gold = b.load_gold()
pool, cv, ct, vids, tids = b.build_pool(gold)
n = len(pool)
base = [info[p]["model"] for p in pool]
arch = [info[p]["arch"] for p in pool]
va, ta = cv.mean(1), ct.mean(1)

# ---- gate: reproduce published policy numbers ------------------------------
rng = np.random.default_rng(b.SEED)
W = rng.multinomial(len(vids), np.full(len(vids), 1 / len(vids)), size=b.B_BOOT).T
dep_s, sel_s = b.bootstrap_argmax_test_acc(cv, ta, W)
seen, mem = set(), []
while len(mem) < b.M_COMMITTEES:
    c = tuple(sorted(rng.choice(n, size=9, replace=False)))
    if c not in seen:
        seen.add(c); mem.append(c)
mem = np.array(mem)
cval = b.committee_correct(cv, mem); ctest = b.committee_correct(ct, mem).mean(1)
dep_c, sel_c = b.bootstrap_argmax_test_acc(cval, ctest, W)
g1, g2 = round(dep_s.mean() * 100, 1), round(dep_c.mean() * 100, 1)
print("gate", g1, g2)
if (g1, g2) != (88.9, 91.4):
    sys.exit("GATE FAILED")

out = {"gate_single_pc": g1, "gate_committee_pc": g2}

# ---- selection optimism (winner's curse) inside the bootstrap ---------------
# resampled validation accuracy of the chosen row minus its test accuracy
wsum = W.sum(0)
val_sel_s = (cv.astype(np.float32)[sel_s] * W.T).sum(1) / wsum
val_sel_c = (cval.astype(np.float32)[sel_c] * W.T).sum(1) / wsum
out["optimism_single_pp"] = round(float((val_sel_s - dep_s).mean() * 100), 1)
out["optimism_committee_pp"] = round(float((val_sel_c - dep_c).mean() * 100), 1)
out["selected_single_val_mean_pc"] = round(float(val_sel_s.mean() * 100), 1)
out["selected_committee_val_mean_pc"] = round(float(val_sel_c.mean() * 100), 1)

# DU3 (deployed, searched on validation) against random nine-member votes
du3 = np.array([[pool.index(e) for e in b.DU3_EXPERTS]])
du3_test = b.committee_correct(ct, du3).mean()
du3_val = b.committee_correct(cv, du3).mean()
out["du3_val_pc"] = round(float(du3_val * 100), 1)
out["du3_test_pc"] = round(float(du3_test * 100), 1)
out["random9_test_mean_pc"] = round(float(ctest.mean() * 100), 1)
out["random9_val_mean_pc"] = round(float(cval.mean(1).mean() * 100), 1)
out["du3_test_share_random9_at_or_below"] = round(float((ctest <= du3_test).mean()), 3)

# ---- one configuration per base model --------------------------------------
bases = sorted(set(base))
by_base = {bm: [i for i in range(n) if base[i] == bm] for bm in bases}
rng2 = np.random.default_rng(20261203)

def draw_opb(k):
    bm = rng2.choice(len(bases), size=k, replace=False)
    return tuple(sorted(int(rng2.choice(by_base[bases[j]])) for j in bm))

seen, mo = set(), []
while len(mo) < b.M_COMMITTEES:
    c = draw_opb(9)
    if c not in seen:
        seen.add(c); mo.append(c)
mo = np.array(mo)
oval = b.committee_correct(cv, mo); otest = b.committee_correct(ct, mo).mean(1)
dep_o, _ = b.bootstrap_argmax_test_acc(oval, otest, W)  # same replicates as published
d = dep_o - dep_s
out["opb_policy"] = {
    "candidates": "5,000 nine-member votes, nine distinct base models, one configuration each",
    "mean_pc": round(float(dep_o.mean() * 100), 1),
    "sd_pp": round(float(dep_o.std() * 100), 1),
    "p5_pc": round(float(np.percentile(dep_o, 5) * 100), 1),
    "p95_pc": round(float(np.percentile(dep_o, 95) * 100), 1),
    "prob_below_90": round(float((dep_o < 0.9).mean()), 3),
    "paired_gain_vs_single_pp": round(float(d.mean() * 100), 1),
    "share_replicates_vote_ge_single": round(float((d >= 0).mean()), 3),
}
out["opb_random9_test"] = {
    "mean_pc": round(float(otest.mean() * 100), 1),
    "p5_pc": round(float(np.percentile(otest, 5) * 100), 1),
    "share_above_val_selected_single_82.9": round(float((otest > 68 / 82).mean()), 3),
    "share_at_or_above": round(float((otest >= 68 / 82).mean()), 3),
}

# four-year rotation with a one-per-base-model vote (11 members, odd)
year = np.array([{"R1":"R01"}.get(q.split("-")[0], q.split("-")[0]) for q in vids + tids])
call = np.concatenate([cv, ct], axis=1)
rot = {}
R = 10_000
draws = np.array([[int(rng2.choice(by_base[bm])) for bm in bases] for _ in range(R)])
for y in ["H30", "R01", "R02", "R07"]:
    tr, te = year != y, year == y
    acc_tr, acc_te = call[:, tr].mean(1), call[:, te].mean(1)
    sel = int(acc_tr.argmax())
    votes = b.committee_correct(call[:, te], draws).mean(1)
    rot[y] = {
        "n_questions": int(te.sum()),
        "selected_single": pool[sel],
        "selected_single_pc": round(float(acc_te[sel] * 100), 1),
        "opb_vote_mean_pc": round(float(votes.mean() * 100), 1),
        "opb_vote_minus_single_pp": round(float((votes.mean() - acc_te[sel]) * 100), 1),
        "share_draws_vote_ge_single": round(float((votes >= acc_te[sel]).mean()), 3),
    }
out["opb_rotation"] = rot
out["opb_rotation_mean_gain_pp"] = round(float(np.mean([r["opb_vote_minus_single_pp"] for r in rot.values()])), 1)

# ---- architecture vs base model vs prompt ----------------------------------
rng3 = np.random.default_rng(b.SEED)
M = 50_000
E = np.array([rng3.choice(n, size=9, replace=False) for _ in range(M)])
vote_t = b.committee_correct(ct, E).mean(1)
lift = vote_t - ta[E].mean(1)
nmod = np.array([len({base[i] for i in e}) for e in E])
moe = np.array([sum(arch[i] == "MoE" for i in e) for e in E])
mixed = ((moe > 0) & (moe < 9)).astype(float)
ma = ta[E].mean(1)

def partial(x, y, z):
    Z = np.column_stack([np.ones(len(x))] + ([z] if z.ndim == 1 else list(z.T)))
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])

out["arch_labels"] = sorted(set(arch))
out["lift_test"] = {
    "mean_pp": round(float(lift.mean() * 100), 2),
    "r_n_base_models": round(float(np.corrcoef(nmod, lift)[0, 1]), 2),
    "r_arch_mixed": round(float(np.corrcoef(mixed, lift)[0, 1]), 2),
    "r_moe_share_balance": round(float(np.corrcoef(-np.abs(moe - 4.5), lift)[0, 1]), 2),
    "partial_arch_mixed_given_n_models": round(partial(mixed, lift, nmod.astype(float)), 2),
    "partial_balance_given_n_models": round(partial(-np.abs(moe - 4.5).astype(float), lift, nmod.astype(float)), 2),
    "share_mixed": round(float(mixed.mean()), 3),
}
# prompt-only diversity: lift of same-base-model ensembles, enumerated
for k in (3, 5):
    sl, ml = [], []
    for bm, idx in by_base.items():
        if len(idx) >= k:
            for c in combinations(idx, k):
                c = np.array([c])
                sl.append(b.committee_correct(ct, c).mean() - ta[list(c[0])].mean())
    rngk = np.random.default_rng(k)
    for _ in range(20_000):
        c = rngk.choice(n, size=k, replace=False)
        if len({base[i] for i in c}) >= 2:
            ml.append(b.committee_correct(ct, c[None]).mean() - ta[c].mean())
    out[f"lift_test_k{k}"] = {
        "same_base_prompt_only_pp": round(float(np.mean(sl) * 100), 2),
        "n_same_base": len(sl),
        "multi_base_pp": round(float(np.mean(ml) * 100), 2),
    }

# MoE count with controls (architecture coincides with size in this pool)
moe_n = moe.astype(float)
out["lift_test"]["r_moe_count"] = round(float(np.corrcoef(moe_n, lift)[0, 1]), 2)
out["lift_test"]["partial_moe_count_given_n_models_and_member_acc"] = round(
    partial(moe_n, lift, np.column_stack([nmod.astype(float), ma])), 2)
out["lift_test"]["partial_n_models_given_moe_count_and_member_acc"] = round(
    partial(nmod.astype(float), lift, np.column_stack([moe_n, ma])), 2)
out["opb_policy"]["n_replicates_below_90"] = int((dep_o < 0.9).sum())
out["opb_policy"]["min_pc"] = round(float(dep_o.min() * 100), 1)

# sensitivity to the draw of the candidate committees (same replicates W)
sens = []
for m_cand, seed in [(1000, 1), (5000, 2), (5000, 3), (20000, 4)]:
    r = np.random.default_rng(seed); seen_s, mem_s = set(), []
    while len(mem_s) < m_cand:
        c = tuple(sorted(r.choice(n, size=9, replace=False)))
        if c not in seen_s:
            seen_s.add(c); mem_s.append(c)
    mem_s = np.array(mem_s)
    dc, _ = b.bootstrap_argmax_test_acc(b.committee_correct(cv, mem_s),
                                        b.committee_correct(ct, mem_s).mean(1), W)
    sens.append({"candidates": m_cand, "seed": seed,
                 "mean_pc": round(float(dc.mean() * 100), 1),
                 "sd_pp": round(float(dc.std() * 100), 1),
                 "prob_below_90": round(float((dc < 0.9).mean()), 2),
                 "paired_gain_vs_single_pp": round(float((dc - dep_s).mean() * 100), 1)})
out["candidate_draw_sensitivity"] = sens

print(json.dumps(out, indent=1))
(HERE / "composition_review_numbers.json").write_text(json.dumps(out, indent=1))
