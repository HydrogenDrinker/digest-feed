"""Data for a research digest (the digest text itself is written by hand/agent from these files).

Outputs (digests/):
  arxiv_weekly_counts_<week_end>.csv        cs.* primary v1 counts, this week vs prior week
  arxiv_title_phrase_change_<week_end>.csv  week-over-week title phrase change (z)
  rising_topics_<date>.csv                  hot/emerging topics (labels file) joined with cohort impact
  pulse_hf_<date>.csv, pulse_hn_arxiv_<date>.csv, pulse_github_<date>.csv   attention signals (not impact)
Inputs: titles CSV (01), trends/cs_topic_trend_labels_*.csv, trends/cs_topic_impact_by_cohort_*.csv.
Set GITHUB_TOKEN for authenticated GitHub search (optional).
"""
import datetime as dt
from _common import *

p = base_parser(__doc__)
p.add_argument("--titles", required=True)
p.add_argument("--week-end", default=None, help="last v1 day of 'this week' (default: last day in titles file)")
p.add_argument("--labels", default=None, help="default: newest trends/cs_topic_trend_labels_*.csv")
p.add_argument("--cohort", default=None, help="default: newest trends/cs_topic_impact_by_cohort_*.csv")
p.add_argument("--skip-pulse", action="store_true")
a = p.parse_args()
a.labels = a.labels or newest("trends", "cs_topic_trend_labels_*.csv")
a.cohort = a.cohort or newest("trends", "cs_topic_impact_by_cohort_*.csv")
D = out_dir(a, "digests"); stamp = today()

m = read_titles(a.titles)
cs = m[m.primary_cat.str.startswith("cs.", na=False)]
we = dt.date.fromisoformat(a.week_end or cs.created.max())
CUR = ((we - dt.timedelta(days=6)).isoformat(), we.isoformat())
PRI = ((we - dt.timedelta(days=13)).isoformat(), (we - dt.timedelta(days=7)).isoformat())
H = load_helpers("arxiv")
cur = cs[in_window(cs.created, CUR)].primary_cat.value_counts(); pri = cs[in_window(cs.created, PRI)].primary_cat.value_counts()
snap = pd.DataFrame({"this_week": cur, "prior_week": pri}).fillna(0).astype(int)
snap["change_pct"] = (100 * (snap.this_week / snap.prior_week.replace(0, np.nan) - 1)).round(1)
snap = snap.sort_values("this_week", ascending=False)
snap["name"] = snap.index.map(lambda c: H["ARXIV_CS_CATEGORIES"].get(c, c))
snap.rename_axis("category").to_csv(D / f"arxiv_weekly_counts_{we}.csv")
print(f"this week {CUR}: {snap.this_week.sum():,}  prior {PRI}: {snap.prior_week.sum():,}")
ga = cs[in_window(cs.created, CUR)].title.map(title_grams); gb = cs[in_window(cs.created, PRI)].title.map(title_grams)
rise = phrase_change(list(ga), list(gb)); rise.to_csv(D / f"arxiv_title_phrase_change_{we}.csv", index=False)
print(f"phrases tested {len(rise)}, max |z| {rise.z.abs().max():.2f} (Bonferroni two-sided 0.05 threshold ~4)")

lab = pd.read_csv(a.labels).rename(columns={"Unnamed: 0": "topic_id"}).set_index("topic_id")
coh = pd.read_csv(a.cohort).set_index("topic_id")
ris = lab[lab.label.isin(["hot", "emerging"])].sort_values("momentum_log2", ascending=False)
keep = [c for c in coh.columns if c.startswith(("hit_rate_", "impact_momentum", "se_log2", "reliable"))]
ris.join(coh[keep]).to_csv(D / f"rising_topics_{stamp}.csv", float_format="%.4g")

if not a.skip_pulse:
    P = load_helpers("research-pulse")
    hf = P["hf_daily_papers"](days=7).drop_duplicates("arxiv_id").sort_values("upvotes", ascending=False)
    hn_n, hn_pts = [], []
    for aid in hf.arxiv_id.head(15):
        try:
            h = P["hn_search"](aid, days=14, min_points=1, limit=5)
            n = 0 if h is None or len(h) == 0 or "points" not in h else len(h)
            hn_n.append(n); hn_pts.append(int(h.points.max()) if n else 0)
        except KeyError:            # helper raises KeyError('points') when Algolia returns no hits -> 0 stories
            hn_n.append(0); hn_pts.append(0)
        except Exception as e:
            hn_n.append(None); hn_pts.append(None); print("hn error", repr(e)[:80])
    hf["hn_stories"] = pd.Series(hn_n, index=hf.index[:15]); hf["hn_max_points"] = pd.Series(hn_pts, index=hf.index[:15])
    hf.to_csv(D / f"pulse_hf_{stamp}.csv", index=False)
    P["hn_search"]("arxiv.org", days=7, min_points=50, limit=50).to_csv(D / f"pulse_hn_arxiv_{stamp}.csv", index=False)
    gh = []
    for q, kw in [("llm", {}), ("agent", {}), ("", {"topic": "machine-learning"}), ("", {"topic": "deep-learning"})]:
        g = P["gh_trending_repos"](q, days=7, limit=15, **kw); g["query"] = q or kw.get("topic"); gh.append(g)
    pd.concat(gh).drop_duplicates("repo").sort_values("stars", ascending=False).to_csv(D / f"pulse_github_{stamp}.csv", index=False)
    print(f"HF papers {len(hf)}; GitHub results need hand-filtering for research relevance")
print(f"wrote outputs to {D}")
