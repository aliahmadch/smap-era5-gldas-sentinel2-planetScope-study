"""Robustness of the RQ1 error-table CIs to the bootstrap mean block length (supplement). Runs the EXACT rq1_01_error_table.py code
(its definitions are executed) for the main variant (master v3, 2025 Dryland 10 cm excluded) with block lengths x0.5 and x2
(values/anomalies 7 and 28 d; changes 3 and 10 d), and compares with the published run (14 / 5 d):
CI width ratio, and whether any CI changes its conclusion (contains 0 or not for R/bias; overlap between products in the pooled scopes).
Output: ../box4_block_robustness_v3/"""
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; OUT = ROOT / "3_product_agreement" / "box4_block_robustness_v3"; OUT.mkdir(exist_ok=True)
src = open(HERE / "rq1_01_error_table.py").read(); pre = src[: src.index("allrows = run(")]
base = pd.read_csv(ROOT / "3_product_agreement" / "box4_step1_v3" / "rq1_error_table_long.csv")
base = base[(base.variant == "main_clock_UTC_v3") & (~base.includes_dryland2025_shallow)]
key = ["view", "product", "target", "scope", "plot", "year", "metric"]; res = []
for scale in (0.5, 2.0):
    g = {"__name__": "rq1_block", "__file__": str(HERE / "rq1_01_error_table.py"), "sys": __import__("sys")}; g["sys"].argv = ["x", "v3"]; exec(pre, g)
    g["BLOCK"] = {"value": int(14 * scale), "anomaly": int(14 * scale), "change": max(2, int(round(5 * scale)))}
    T = pd.DataFrame(g["run"](g["MAIN"], False, g["SEED"])); T.to_csv(OUT / f"rq1_error_table_long_block_x{scale}.csv", index=False)
    J = base.merge(T, on=key, suffixes=("", "_alt"))
    J["width_ratio"] = (J.ci_hi_alt - J.ci_lo_alt) / (J.ci_hi - J.ci_lo)
    zero = J.metric.isin(["R", "bias", "Spearman_rho"])
    J["sign_conclusion_same"] = np.where(zero, ((J.ci_lo > 0) | (J.ci_hi < 0)) == ((J.ci_lo_alt > 0) | (J.ci_hi_alt < 0)), True)
    J["scale"] = scale; res.append(J)
R = pd.concat(res); R.to_csv(OUT / "block_robustness_comparison.csv", index=False)
S = R.groupby(["scale", "view"]).agg(n=("width_ratio", "size"), width_ratio_median=("width_ratio", "median"), width_ratio_p90=("width_ratio", lambda s: s.quantile(0.9)),
                                     conclusions_changed=("sign_conclusion_same", lambda s: int((~s).sum())))
S.to_csv(OUT / "block_robustness_summary.csv"); print(S.round(2).to_string())
ch = R[~R.sign_conclusion_same][key + ["scale", "estimate", "ci_lo", "ci_hi", "ci_lo_alt", "ci_hi_alt"]]; ch.to_csv(OUT / "block_robustness_changed_rows.csv", index=False)
print(ch.round(3).to_string(index=False))
