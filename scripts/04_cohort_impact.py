"""Per-publication-year (cohort) impact for every OpenAlex CS topic.

Output: trends/cs_topic_impact_by_cohort_<y0>-<y1>.csv
Columns: n_y, hi_y (FWCI > 2), top10_y (citation_normalized_percentile.is_in_top_10_percent) per year; pooled hit rates
2014-20 and 2021-24, provisional last year, CS-relative rates, impact_momentum_log2 (+0.5/+1 smoothing), se_log2, reliable.
~36 group-by scans, ~1 min, ~$0.01.
"""
from _common import *

p = base_parser(__doc__)
p.add_argument("--y0", type=int, default=2014)
p.add_argument("--y1", type=int, default=2025, help="last cohort (treated as provisional)")
p.add_argument("--old", default="2014-2020")
p.add_argument("--new", default="2021-2024")
p.add_argument("--scope", default=CS_FIELD)
a = p.parse_args()
require_env()
H = load_helpers("research-trends")

coh, names = {}, {}
for y in range(a.y0, a.y1 + 1):
    base = f"{a.scope},publication_year:{y}"
    for k, extra in [("n", ""), ("hi", ",fwci:>2"), ("top10", ",citation_normalized_percentile.is_in_top_10_percent:true")]:
        g = H["tr_group_all"](base + extra, "primary_topic.id")
        coh[(k, y)] = {kk.split("/")[-1]: v[1] for kk, v in g.items()}
        names.update({kk.split("/")[-1]: v[0] for kk, v in g.items()})
    print(y, "done", flush=True)
C = pd.DataFrame(coh).fillna(0).astype(int)
C.columns = pd.MultiIndex.from_tuples(C.columns)

def yrs(s):
    lo, hi = map(int, s.split("-")); return list(range(lo, hi + 1))
O, N = yrs(a.old), yrs(a.new)
pool = lambda k, ys: C[k][[y for y in ys if y in C[k].columns]].sum(axis=1)
short = lambda s: f"{s.split('-')[0]}_{int(s.split('-')[1]) % 100:02d}"   # 2014-2020 -> 2014_20 (matches saved files)
o, n = short(a.old), short(a.new)
imp = pd.DataFrame(index=C.index)
imp["name"] = pd.Series(names)
imp[f"n_{o}"], imp[f"n_{n}"], imp[f"n_{a.y1}"] = pool("n", O), pool("n", N), C["n"][a.y1]
imp[f"hit_rate_{o}"] = pool("hi", O) / imp[f"n_{o}"].clip(lower=1)
imp[f"hit_rate_{n}"] = pool("hi", N) / imp[f"n_{n}"].clip(lower=1)
imp[f"hit_rate_{a.y1}_prov"] = C["hi"][a.y1] / imp[f"n_{a.y1}"].clip(lower=1)
imp[f"top10_{o}"] = pool("top10", O) / imp[f"n_{o}"].clip(lower=1)
imp[f"top10_{n}"] = pool("top10", N) / imp[f"n_{n}"].clip(lower=1)
cs_old = pool("hi", O).sum() / imp[f"n_{o}"].sum()
cs_new = pool("hi", N).sum() / imp[f"n_{n}"].sum()
imp[f"rel_hit_{o}"] = imp[f"hit_rate_{o}"] / cs_old
imp[f"rel_hit_{n}"] = imp[f"hit_rate_{n}"] / cs_new
hi_o, hi_n = pool("hi", O) + 0.5, pool("hi", N) + 0.5
imp["impact_momentum_log2"] = (np.log2(hi_n / (imp[f"n_{n}"] + 1) / cs_new) - np.log2(hi_o / (imp[f"n_{o}"] + 1) / cs_old))
imp["se_log2"] = np.sqrt(1 / hi_n + 1 / hi_o) / np.log(2)
imp["reliable"] = (imp[f"n_{o}"] >= 300) & (imp[f"n_{n}"] >= 300)
wide = pd.concat({f"{k}_{y}": C[k][y] for k in ["n", "hi", "top10"] for y in range(a.y0, a.y1 + 1)}, axis=1)
wide = wide.drop(columns=[f"n_{a.y1}"])
out = imp.join(wide).rename_axis("topic_id").sort_values("impact_momentum_log2", ascending=False)
fn = out_dir(a, "trends") / f"cs_topic_impact_by_cohort_{a.y0}-{a.y1}.csv"
out.to_csv(fn, float_format="%.5g")
r = out[out.reliable]
print(f"CS hit rate {a.old}: {cs_old:.4f}  {a.new}: {cs_new:.4f}  reliable topics: {len(r)}")
print("Spearman FWCI vs top-10% (new window):", round(r[f"hit_rate_{n}"].corr(r[f"top10_{n}"], method="spearman"), 3))
print(f"wrote {fn}")
