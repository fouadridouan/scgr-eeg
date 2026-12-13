"""Final analysis of pre-registered extension C3 (PREREGISTRATION_B_EXT.md).
Reuses ttest/holm/gnn/lr from analyse_confirm_B.py unchanged; Holm over the 6 comparisons
(3 GNNs x 2 graphs) as pre-registered; secondary SCGR-vs-LogReg = separate Holm family of 6."""
import sys, io, contextlib
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):
    import analyse_confirm_B as a

SEEDS = [42, 1, 2, 3, 4]
rows = []
for graph in ["MSC", "PLV"]:
    lr_auc = np.concatenate([a.lr(s, graph)[0] for s in SEEDS])
    for g in ["GCN", "GIN", "GAT"]:
        raw = [a.gnn(s, g, graph, "raw") for s in SEEDS]
        sc = [a.gnn(s, g, graph, "scgr") for s in SEEDS]
        assert all(x is not None for x in raw + sc), (graph, g)
        r_auc = np.concatenate([x[0] for x in raw]); s_auc = np.concatenate([x[0] for x in sc])
        r_acc = np.concatenate([x[1] for x in raw]); s_acc = np.concatenate([x[1] for x in sc])
        d = s_auc - r_auc; dl = s_auc - lr_auc
        t, p = a.ttest(d); tl, pl = a.ttest(dl)
        rows.append(dict(graph=graph, g=g, n=len(d), raw=r_auc.mean(), scgr=s_auc.mean(),
                         racc=r_acc.mean(), sacc=s_acc.mean(), lr=lr_auc.mean(),
                         d=d.mean(), wins=int((d > 0).sum()), t=t, p=p,
                         dl=dl.mean(), winsl=int((dl > 0).sum()), pl=pl))
ph = a.holm([r["p"] for r in rows]); plh = a.holm([r["pl"] for r in rows])
for r, x, y in zip(rows, ph, plh):
    r["pH"], r["plH"] = x, y
print("graph GNN  n  raw(acc)        SCGR(acc)       dAUC   wins   t     p       pHolm6 | LogReg  dAUCvsLR winsLR pHolm6")
for r in rows:
    print(f"{r['graph']} {r['g']} {r['n']} {r['raw']:.3f}({r['racc']:.1f}) {r['scgr']:.3f}({r['sacc']:.1f}) "
          f"{r['d']:+.3f} {r['wins']}/{r['n']} {r['t']:.2f} {r['p']:.2g} {r['pH']:.2g} | "
          f"{r['lr']:.3f} {r['dl']:+.3f} {r['winsl']}/{r['n']} {r['plH']:.2g}")
for graph in ["MSC", "PLV"]:
    ok = all(r["d"] > 0 and r["pH"] < 0.05 for r in rows if r["graph"] == graph)
    print(f"PRE-REGISTERED RULE {graph}: {'CONFIRMED' if ok else 'NOT CONFIRMED'}")

