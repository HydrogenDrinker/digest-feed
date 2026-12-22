"""Quiet high-impact fields, judged on recent papers (replaces the quiet_high_impact label for choosing deep cuts).

Why: the old label uses 2014-2020 hit rates and a below-median size cut, which left 9 topics, two of them now below
the CS average. The label column itself is untouched, so earlier digests still reproduce.

Rule (all must hold; formulas in ../notes/metrics_and_methods.md, section "quiet_fields"):
  reliable, works_recent < --size-pct percentile, share momentum < --max-momentum, raw growth > --min-growth %/yr,
  and the 95% Wilson lower bound of the 2021-24 hit rate (FWCI > 2) is above the CS-wide rate.
Output: trends/quiet_fields_<labels stamp>.csv. No network needed, except with --authors (OpenAlex key).
"""
from _common import *

p = base_parser(__doc__)
p.add_argument("--labels", default=None, help="default: newest trends/cs_topic_trend_labels_*.csv")
p.add_argument("--cohort", default=None, help="default: newest trends/cs_topic_impact_by_cohort_*.csv")
p.add_argument("--size-pct", type=float, default=75)
p.add_argument("--max-momentum", type=float, default=0.3)
p.add_argument("--min-growth", type=float, default=-5)
p.add_argument("--authors", action="store_true", help="add author-concentration columns (1 OpenAlex call per topic)")
a = p.parse_args()
labf = Path(a.labels) if a.labels else newest("trends", "cs_topic_trend_labels_*.csv")
cohf = Path(a.cohort) if a.cohort else newest("trends", "cs_topic_impact_by_cohort_*.csv")

lab = pd.read_csv(labf, index_col=0)
coh = pd.read_csv(cohf).set_index("topic_id")
d = lab.join(coh.drop(columns=["name"]), how="inner")
hi, n = d[[f"hi_{y}" for y in range(2021, 2025)]].sum(axis=1), d.n_2021_24
cs_rate = coh[[f"hi_{y}" for y in range(2021, 2025)]].sum().sum() / coh.n_2021_24.sum()
z, r = 1.96, hi / n
d["hit_lo95_rel"] = (r + z * z / (2 * n) - z * np.sqrt(r * (1 - r) / n + z * z / (4 * n * n))) / (1 + z * z / n) / cs_rate
cut = np.percentile(d.works_recent, a.size_pct); med = d.works_recent.median()
q = d[d.reliable.astype(bool) & (d.works_recent < cut) & (d.momentum_log2 < a.max_momentum)
      & (d.abs_growth_pct_per_yr > a.min_growth) & (d.hit_lo95_rel > 1)].copy()
q["size"] = np.where(q.works_recent < med, "small", "mid")

# off-field tag: hand-assigned IS buckets where they exist, plus a hand list (same convention as IS_BUCKETS in 02)
OFF_FIELD = {"T13867": "economics", "T13913": "education", "T13482": "education", "T13081": "education"}
q["off_field"] = q.index.map(OFF_FIELD).fillna("")
isf = ROOT / "trends" / "information_systems" / "is_topics.csv"
if isf.exists():
    it = pd.read_csv(isf); it = it.set_index(it.columns[0]).bucket
    q["is_bucket"] = q.index.map(it)

# same-age raw-citation check (independent of FWCI), where available
saf = sorted((ROOT / "trends" / "same_age_citations").glob("same_age_topic_change_*.csv"))
if saf:
    sa = pd.read_csv(saf[-1]).set_index("topic_id")
    q = q.join(sa[["rel_nonai_log2", "z_rel_nonai"]].rename(columns=lambda c: "same_age_" + c))

# topics that already had a deep cut in a digest
done = {}
for f in sorted((ROOT / "digests").glob("digest_*.md")):
    m = re.search(r"^## 4\..*?\((T\d+)\)", f.read_text(encoding="utf-8"), re.M)
    if m:
        done[m[1]] = f.stem.replace("digest_", "")
q["deep_cut_done"] = q.index.map(done).fillna("")

if a.authors:   # share of the topic's 2021-24 high-impact works that list its most frequent author / top 5 (summed)
    require_env()
    tg = load_helpers("research-trends")["tr_get"]
    for t in q.index:
        g = tg("works", {"filter": f"primary_topic.id:{t},publication_year:2021-2024,fwci:>2",
                         "group_by": "authorships.author.id", "per-page": 200})["group_by"]
        c = sorted((x["count"] for x in g if "unknown" not in str(x["key"]).lower()), reverse=True)
        q.loc[t, "top_author_share"] = c[0] / hi[t] if c else np.nan
        q.loc[t, "top5_author_share_sum"] = sum(c[:5]) / hi[t] if c else np.nan

q = q.sort_values(["off_field", "rel_hit_2021_24"], ascending=[True, False])
cols = ["name", "size", "off_field", "is_bucket", "works_recent", "momentum_log2", "abs_growth_pct_per_yr", "rel_hit_2014_20",
        "rel_hit_2021_24", "hit_lo95_rel", "impact_momentum_log2", "se_log2", "same_age_rel_nonai_log2", "same_age_z_rel_nonai",
        "top_author_share", "top5_author_share_sum", "deep_cut_done", "label"]
stamp = labf.stem.replace("cs_topic_trend_labels_", "")
fn = out_dir(a, "trends") / f"quiet_fields_{stamp}.csv"
q[[c for c in cols if c in q]].rename_axis("topic_id").to_csv(fn, float_format="%.4g")
print(f"CS-wide 2021-24 hit rate {cs_rate:.4f}; size cut {cut:.0f} works (median {med:.0f})")
print(f"{len(q)} topics ({(q['size'] == 'small').sum()} small, {(q['size'] == 'mid').sum()} mid; {(q.off_field != '').sum()} off-field)")
print(f"old quiet_high_impact topics not kept: {sorted(set(lab.index[lab.label == 'quiet_high_impact']) - set(q.index))}")
print(f"wrote {fn}")
