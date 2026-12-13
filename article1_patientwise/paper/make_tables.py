#!/usr/bin/env python3
"""Generate every LaTeX results table of the article directly from the JSON result files.

Never type a number by hand into the paper: re-run this script and \\input the tables.
Usage (from article1_patientwise/):  py -3.13 paper/make_tables.py
Writes paper/tables/*.tex. Read-only on all result folders.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)
GNNS = ["GCN", "GIN", "GAT"]
SEEDS = [42, 1, 2, 3, 4]
RATIO = 1 / 5  # n_test / n_train for 6 folds


# ---------------------------------------------------------------- statistics
def ttest(d):
    """Corrected (repeated) resampled t-test, Nadeau & Bengio; df = n - 1."""
    d = np.asarray(d, float); n = len(d)
    t = d.mean() / np.sqrt((1 / n + RATIO) * d.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj


def fp(p):
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


# ---------------------------------------------------------------- loaders
def gnn_json(path):
    d = json.load(open(path)); g = list(d["folds"])[0]; f = d["folds"][g]
    auc = np.array([x["auc"] for x in f]); acc = np.array([x["accuracy"] for x in f])
    return auc, (acc * 100 if acc.mean() <= 1 else acc)


def lr_json(path):
    f = json.load(open(path))["folds"]
    acc = np.array([x["accuracy"] for x in f])
    return np.array([x["auc"] for x in f]), (acc * 100 if acc.mean() <= 1 else acc)


def baseline(protocol, graph, key):
    f = json.load(open(ROOT / "results_baselines" / f"{protocol}_{graph}.json"))[key]["folds"]
    acc = np.array([x["accuracy"] for x in f])
    return np.array([x["auc"] for x in f]), (acc * 100 if acc.mean() <= 1 else acc)


def protocol_file(protocol, g, graph, mode):
    sub = {"A": "results_protocol_A", "B": "results_protocol_B", "C": "results"}[protocol]
    return ROOT / sub / f"{g}_{graph}_{mode}.json"


def confirm(seed, g, graph, mode):
    return ROOT / "results_confirm_B" / f"seed{seed}_{g}_{graph}_{mode}.json"


def stack(paths, loader=gnn_json):
    parts = [loader(p) for p in paths]
    return np.concatenate([a for a, _ in parts]), np.concatenate([c for _, c in parts])


def write(name, body):
    (OUT / name).write_text(body, encoding="utf-8")
    print("wrote", OUT / name)


# ---------------------------------------------------------------- T1: A/B/C gradient
def table_gradient(graph="PCC"):
    rows = []
    for P, lab in [("A", "A (random windows)"), ("B", "B (seizure-grouped)"),
                   ("C", "C (patient-grouped)")]:
        lr_auc, lr_acc = baseline(P, graph, "LogReg")
        try:
            _, nn_acc = baseline(P, graph, "1NN"); nn = f"{nn_acc.mean():.1f}"
        except KeyError:
            nn = "--"
        cells = [lab, f"{lr_auc.mean():.3f} ({lr_acc.mean():.1f})", nn]
        for g in GNNS:
            ra, rc = gnn_json(protocol_file(P, g, graph, "raw"))
            sa, sc = gnn_json(protocol_file(P, g, graph, "scgr"))
            cells.append(f"{ra.mean():.3f} $\\rightarrow$ {sa.mean():.3f}")
        rows.append(" & ".join(cells) + r" \\")
    body = r"""\begin{table*}[t]
\centering
\caption{Effect of the validation protocol (%s graph, seed 42, 6 folds). Mean AUC (accuracy, \%%) for
logistic regression; accuracy of the 1-nearest-neighbour memorisation probe; AUC raw GNN $\rightarrow$
GNN+SCGR.}
\label{tab:gradient}
\begin{tabular}{lccccc}
\toprule
Protocol & LogReg & 1-NN acc. & GCN & GIN & GAT \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (graph, "\n".join(rows))
    write("tab_gradient.tex", body)


# ---------------------------------------------------------------- T2/T3: protocol B confirmation
def available_seeds(graph):
    return [s for s in SEEDS if all(confirm(s, g, graph, m).exists() for g in GNNS
                                    for m in ("raw", "scgr"))
            and (ROOT / "results_confirm_B" / f"seed{s}_LogReg_{graph}.json").exists()]


def table_confirm(graph, label):
    seeds = available_seeds(graph)
    if not seeds:
        print("no data for", graph); return
    lr_auc, _ = stack([ROOT / "results_confirm_B" / f"seed{s}_LogReg_{graph}.json" for s in seeds],
                      lr_json)
    res = {}
    for g in GNNS:
        ra, rc = stack([confirm(s, g, graph, "raw") for s in seeds])
        sa, sc = stack([confirm(s, g, graph, "scgr") for s in seeds])
        res[g] = (ra, rc, sa, sc, ttest(sa - ra), ttest(sa - lr_auc))
    adj_raw = holm([v[4][1] for v in res.values()])
    adj_lr = holm([v[5][1] for v in res.values()])
    rows = []
    for (g, (ra, rc, sa, sc, (t, p), _)), a, b in zip(res.items(), adj_raw, adj_lr):
        d = sa - ra
        rows.append(f"{g} & {ra.mean():.3f} ({rc.mean():.1f}) & {sa.mean():.3f} ({sc.mean():.1f}) & "
                    f"{d.mean():+.3f} & {int((d > 0).sum())}/{len(d)} & {fp(a)} & "
                    f"{(sa - lr_auc).mean():+.3f} & {fp(b)} \\\\")
    body = r"""\begin{table*}[t]
\centering
\caption{Protocol B (seizure-grouped), %s graph, seeds %s (%d paired folds). Mean AUC (accuracy, \%%).
$p_{\mathrm{Holm}}$: corrected repeated resampled $t$-test, Holm-adjusted over the three GNNs.
Logistic regression AUC: %.3f.}
\label{%s}
\begin{tabular}{lccccccc}
\toprule
GNN & Raw & SCGR & $\Delta$AUC & Folds won & $p_{\mathrm{Holm}}$ & $\Delta$AUC vs LogReg & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (graph, ", ".join(map(str, seeds)), len(lr_auc), lr_auc.mean(), label, "\n".join(rows))
    write(f"tab_confirm_{graph}.tex", body)


# ---------------------------------------------------------------- T3: extension C3 (MSC + PLV)
def table_confirm_ext(graphs=("MSC", "PLV")):
    """Pre-registered extension C3 (PREREGISTRATION_B_EXT.md): Holm over the 6 comparisons
    (3 GNNs x 2 graphs); SCGR vs LogReg = separate Holm family of 6."""
    res = []
    for graph in graphs:
        seeds = available_seeds(graph)
        lr_auc, _ = stack([ROOT / "results_confirm_B" / f"seed{s}_LogReg_{graph}.json"
                           for s in seeds], lr_json)
        for g in GNNS:
            ra, rc = stack([confirm(s, g, graph, "raw") for s in seeds])
            sa, sc = stack([confirm(s, g, graph, "scgr") for s in seeds])
            res.append((graph, g, ra, rc, sa, sc, lr_auc, ttest(sa - ra)[1], ttest(sa - lr_auc)[1]))
    adj_raw = holm([r[7] for r in res]); adj_lr = holm([r[8] for r in res])
    rows, prev = [], None
    for (graph, g, ra, rc, sa, sc, lr_auc, _, _), a, b in zip(res, adj_raw, adj_lr):
        if prev is not None and graph != prev:
            rows.append(r"\midrule")
        d = sa - ra
        rows.append(f"{graph if graph != prev else ''} & {g} & {ra.mean():.3f} ({rc.mean():.1f}) & "
                    f"{sa.mean():.3f} ({sc.mean():.1f}) & {d.mean():+.3f} & {int((d > 0).sum())}/{len(d)} & "
                    f"{fp(a)} & {lr_auc.mean():.3f} & {(sa - lr_auc).mean():+.3f} & {fp(b)} \\\\")
        prev = graph
    body = r"""\begin{table*}[t]
\centering
\caption{Protocol B (seizure-grouped), MSC and PLV graphs, seeds 42, 1, 2, 3, 4 (%d paired folds per
row; pre-registered extension). Mean AUC (accuracy, \%%). $p_{\mathrm{Holm}}$: corrected repeated
resampled $t$-test, Holm-adjusted over the six GNN--graph comparisons (separate family of six for
the comparison with logistic regression).}
\label{tab:confirm_ext}
\begin{tabular}{llcccccccc}
\toprule
Graph & GNN & Raw & SCGR & $\Delta$AUC & Folds won & $p_{\mathrm{Holm}}$ & LogReg & $\Delta$AUC vs LogReg & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (len(res[0][2]), "\n".join(rows))
    write("tab_confirm_ext.tex", body)


# ---------------------------------------------------------------- T4: GCD comparison
def table_gcd():
    g = {k: [] for k in ["scgr", "raw", "gcd", "graw"]}
    for s in SEEDS:
        g["scgr"].append(gnn_json(confirm(s, "GCN", "PCC", "scgr")))
        g["raw"].append(gnn_json(confirm(s, "GCN", "PCC", "raw")))
        for m, k in [("gcd", "gcd"), ("raw", "graw")]:
            f = json.load(open(ROOT / "results_gcd" / f"B_seed{s}_PCC_gcn_{m}.json"))["folds"]
            g[k].append((np.array([x["auc"] for x in f]), np.array([x["accuracy"] for x in f])))
    auc = {k: np.concatenate([a for a, _ in v]) for k, v in g.items()}
    acc = {k: np.concatenate([c for _, c in v]) for k, v in g.items()}
    gs, gg = auc["scgr"] - auc["raw"], auc["gcd"] - auc["graw"]
    (ts, ps), (tg, pg), (td, pd) = ttest(gs), ttest(gg), ttest(gs - gg)
    body = r"""\begin{table*}[t]
\centering
\caption{SCGR versus GCD under protocol B (PCC, GCN backbone, %d paired folds). Each refinement is
compared with the raw GCN of its own implementation; the pre-registered primary test is the
difference of paired gains.}
\label{tab:gcd}
\begin{tabular}{lcc}
\toprule
 & SCGR & GCD \\
\midrule
Raw GCN AUC (acc.) & %.3f (%.1f) & %.3f (%.1f) \\
Refined AUC (acc.) & %.3f (%.1f) & %.3f (%.1f) \\
Gain $\Delta$AUC & %+.3f & %+.3f \\
Folds with positive gain & %d/%d & %d/%d \\
$p$ (gain $\neq 0$) & %s & %s \\
\midrule
\multicolumn{3}{l}{Primary: gain(SCGR) $-$ gain(GCD) $= %+.3f$, larger in %d/%d folds, $p = %s$} \\
\bottomrule
\end{tabular}
\end{table*}
""" % (len(gs), auc["raw"].mean(), acc["raw"].mean(), auc["graw"].mean(), acc["graw"].mean(),
       auc["scgr"].mean(), acc["scgr"].mean(), auc["gcd"].mean(), acc["gcd"].mean(),
       gs.mean(), gg.mean(), int((gs > 0).sum()), len(gs), int((gg > 0).sum()), len(gg),
       fp(ps), fp(pg), (gs - gg).mean(), int((gs - gg > 0).sum()), len(gs), fp(pd))
    write("tab_gcd.tex", body)


# ---------------------------------------------------------------- T5: ablation
def table_ablation():
    full = stack([confirm(s, "GCN", "PCC", "scgr") for s in SEEDS])
    raw = stack([confirm(s, "GCN", "PCC", "raw") for s in SEEDS])
    variants = [("no\\_con", "no_con", "contrastive"), ("no\\_rec", "no_rec", "reconstruction"),
                ("no\\_spec", "no_spec", "spectral"), ("con\\_only", "con_only", "rec.\\ + spectral")]
    data = {v: stack([ROOT / "results_ablation_B" / f"seed{s}_GCN_PCC_{v}.json" for s in SEEDS])
            for _, v, _ in variants}
    tests = {v: ttest(data[v][0] - full[0]) for _, v, _ in variants}
    adj = holm([tests[v][1] for _, v, _ in variants])
    rows = [f"Full SCGR & -- & {full[0].mean():.3f} ({full[1].mean():.1f}) & -- & -- & -- \\\\"]
    for (lab, v, rem), a in zip(variants, adj):
        d = data[v][0] - full[0]
        rows.append(f"{lab} & {rem} & {data[v][0].mean():.3f} ({data[v][1].mean():.1f}) & "
                    f"{d.mean():+.3f} & {int((d > 0).sum())}/{len(d)} & {fp(a)} \\\\")
    rows.append(f"Raw GCN & refinement & {raw[0].mean():.3f} ({raw[1].mean():.1f}) & "
                f"{(raw[0] - full[0]).mean():+.3f} & -- & -- \\\\")
    body = r"""\begin{table*}[t]
\centering
\caption{Ablation of the SCGR objectives (GCN, PCC, protocol B, %d paired folds). $\Delta$AUC and
folds are relative to full SCGR; $p_{\mathrm{Holm}}$ over the four variants.}
\label{tab:ablation}
\begin{tabular}{llcccc}
\toprule
Variant & Removed & AUC (acc.) & $\Delta$AUC & Folds higher & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (len(full[0]), "\n".join(rows))
    write("tab_ablation.tex", body)


# ---------------------------------------------------------------- T6: protocol C, all graphs
def table_patient():
    rows = []
    for graph in ["PCC", "MSC", "PLV"]:
        lr_auc, _ = baseline("C", graph, "LogReg")
        cells = [graph, f"{lr_auc.mean():.3f}"]
        for g in GNNS:
            ra, _ = gnn_json(protocol_file("C", g, graph, "raw"))
            sa, _ = gnn_json(protocol_file("C", g, graph, "scgr"))
            cells.append(f"{ra.mean():.3f} $\\rightarrow$ {sa.mean():.3f}")
        rows.append(" & ".join(cells) + r" \\")
    body = r"""\begin{table*}[t]
\centering
\caption{Protocol C (patient-grouped, unseen patients), seed 42, 6 folds. Mean AUC, raw GNN
$\rightarrow$ GNN+SCGR.}
\label{tab:patient}
\begin{tabular}{lcccc}
\toprule
Graph & LogReg & GCN & GIN & GAT \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % "\n".join(rows)
    write("tab_patient.tex", body)


if __name__ == "__main__":
    table_gradient()
    table_confirm("PCC", "tab:confirm_pcc")
    table_confirm_ext()
    table_gcd()
    table_ablation()
    table_patient()
