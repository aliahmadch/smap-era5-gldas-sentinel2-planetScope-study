"""Cross-check PlanetScope plot NDVI (ps_plot_daily_v1.csv) against Sentinel-2 v2 plot NDVI (px>=50% columns),
pairs within +/-1 day, plots with all PS pixels usable. Output ps_vs_s2_ndvi_pairs_v1.csv + printed stats. No figures."""
import pandas as pd, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
P = pd.read_csv(HERE / "ps_plot_daily_v1.csv"); P = P[P.n_usable == P.n_pixels_ge50]
S = pd.read_csv(HERE / "S2_plot_NDVI_v2_2023-2025.csv")
S = S.melt(id_vars=["date", "scene"], value_vars=[f"{t} px>=50%" for t in ["AquaSpy", "Dryland", "Water Schedule"]], var_name="treatment", value_name="s2_ndvi")
S["treatment"] = S.treatment.str.replace(" px>=50%", ""); S["date"] = pd.to_datetime(S.date); P["date"] = pd.to_datetime(P.date_utc)
rows = []
for _, p in P.iterrows():
    c = S[(S.treatment == p.treatment) & ((S.date - p.date).abs() <= pd.Timedelta(days=1))].dropna(subset=["s2_ndvi"])
    if len(c): c = c.iloc[(c.date - p.date).abs().argsort()].iloc[0]; rows.append(dict(ps_date=p.date_utc, s2_date=c.date.date(), lag_days=(c.date - p.date).days, season=p.season, treatment=p.treatment, ps_ndvi=p.ndvi_mean, s2_ndvi=c.s2_ndvi))
D = pd.DataFrame(rows); D.to_csv(HERE / "ps_vs_s2_ndvi_pairs_v1.csv", index=False)
def st(d): 
    e = d.ps_ndvi - d.s2_ndvi; return pd.Series(dict(n=len(d), R=np.corrcoef(d.ps_ndvi, d.s2_ndvi)[0, 1] if len(d) > 2 else np.nan, bias=e.mean(), rmse=np.sqrt((e**2).mean()), slope=np.polyfit(d.s2_ndvi, d.ps_ndvi, 1)[0] if len(d) > 2 else np.nan))
print("all", st(D).round(3).to_dict()); print(D.groupby("season").apply(st).round(3).to_string()); print(D.groupby("treatment").apply(st).round(3).to_string())
