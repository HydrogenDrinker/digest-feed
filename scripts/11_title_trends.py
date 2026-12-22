"""Title-phrase trends over several weeks (replaces the week-over-week test in 05 for claims about trends).

Why: with one week against one week and |z| > 4, a phrase in 30 titles had to reach about 69 to count, so three
digests found nothing. This compares the latest --recent weeks with up to --prior weeks before them.

  1. weekly document counts per phrase (cs.* primary, v1 date), same tokenisation as 05
  2. add-one log-odds z, divided by sqrt(phi); phi = week-to-week overdispersion, shrunk to the pooled value, >= 1
  3. Benjamini-Hochberg q-values; q < --q is a CANDIDATE, not a confirmed trend
  4. new terms: almost absent before, now frequent. The count threshold is raised until shuffled data give at most
     10% as many hits; if none qualifies the list is empty
  5. calibration: the same test on shuffled papers and on swapped weeks
Outputs (digests/): arxiv_title_trends_<end>.csv, arxiv_new_terms_<end>.csv, arxiv_title_trends_<end>_calibration.json
mix_adj_ratio = recent count / count expected if every category had kept its earlier phrase rate. Near 1 means the
phrase moved only because some category (say cs.CV after a deadline) posted more papers.
Seasonality (conference deadlines) is otherwise NOT removed; that needs the same weeks a year earlier.
Formulas: ../notes/metrics_and_methods.md, section "arxiv_title_trends". No network needed.
"""
import itertools
import json
import math
from _common import *

p = base_parser(__doc__)
p.add_argument("--titles", nargs="*", default=None, help="default: every trends/arxiv/arxiv_titles_v1_*.csv, merged")
p.add_argument("--end", required=True, help="last day of the latest week; keep it >= 4 days before the harvest")
p.add_argument("--recent", type=int, default=4)
p.add_argument("--prior", type=int, default=4, help="maximum; uses what is available, at least 3")
p.add_argument("--min-total", type=int, default=40)
p.add_argument("--q", type=float, default=0.10)
p.add_argument("--shuffles", type=int, default=100)
a = p.parse_args()
D = out_dir(a, "digests"); end = dt.date.fromisoformat(a.end)

files = [Path(f) for f in a.titles] if a.titles else sorted((ROOT / "trends" / "arxiv").glob("arxiv_titles_v1_*.csv"))
m = first_dates(pd.concat([read_titles(f) for f in files]))
cs = m[m.primary_cat.str.startswith("cs.", na=False)].copy()
first = dt.date.fromisoformat(cs.created.min())
avail = ((end - first).days + 1) // 7
nprior = min(a.prior, avail - a.recent)
if nprior < 3:
    sys.exit(f"only {avail} full weeks of titles before {end}; need at least {a.recent + 3}")
W = a.recent + nprior
cs["wk"] = cs.created.map(lambda s: (end - dt.date.fromisoformat(s)).days // 7)      # 0 = latest week
last_year = cs[(cs.wk >= 52) & (cs.wk < 52 + W)]
cs = cs[(cs.wk >= 0) & (cs.wk < W)].reset_index(drop=True)
wk = cs.wk.to_numpy(); rec, pri = list(range(a.recent)), list(range(a.recent, W))
n_wk = np.bincount(wk, minlength=W)
print(f"{len(files)} files, {len(cs):,} cs papers, {a.recent} recent vs {nprior} prior weeks; per week, latest first: {n_wk.tolist()}")
if n_wk.min() == 0:
    sys.exit("a week has no papers: there is a gap in the harvests")

grams = cs.title.map(title_grams)
df = Counter(); [df.update(g) for g in grams]
terms = [t for t, c in df.items() if c >= 8]; ix = {t: i for i, t in enumerate(terms)}
pairs = np.array([(i, ix[t]) for i, g in enumerate(grams) for t in g if t in ix])


def weekly(w):
    X = np.zeros((len(terms), W)); np.add.at(X, (pairs[:, 1], w[pairs[:, 0]]), 1)
    return X


def bh(pv):
    o = np.argsort(pv); r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
    out = np.empty(len(pv)); out[o] = np.minimum(np.minimum.accumulate(r[::-1])[::-1], 1)
    return out


def trend(X, n, A, B):
    x, y = X[:, A].sum(1), X[:, B].sum(1); nx, ny = n[A].sum(), n[B].sum()
    k = np.where(x + y >= a.min_total)[0]; x, y = x[k], y[k]
    zz = (np.log((x + 1) / (nx - x + 1)) - np.log((y + 1) / (ny - y + 1))) / np.sqrt(1 / (x + 1) + 1 / (y + 1))
    chi = 0
    for w, s, N in ((A, x, nx), (B, y, ny)):
        e = np.outer((s + .5) / N, n[w]); chi = chi + ((X[np.ix_(k, w)] - e) ** 2 / e).sum(1)
    pi = chi / (len(A) + len(B) - 2); pool = pi.mean()
    za = zz / np.sqrt(np.maximum(1, (pi + pool) / 2))
    return k, x, y, zz, za, bh(np.array([math.erfc(abs(v) / math.sqrt(2)) for v in za])), pool


def new_terms(X, mn):
    return np.where((X[:, pri].sum(1) <= 1) & (X[:, rec].sum(1) >= mn) & ((X[:, rec] > 0).sum(1) >= 3))[0]


X = weekly(wk); n = n_wk.astype(float)
k, x, y, zz, za, qv, pool = trend(X, n, rec, pri)
out = pd.DataFrame({"phrase": [terms[i] for i in k], "recent_titles": x.astype(int), "prior_titles": y.astype(int),
                    "recent_pct": 100 * x / n[rec].sum(), "prior_pct": 100 * y / n[pri].sum(), "z": zz, "z_adj": za, "q": qv})
out["share_ratio"] = ((x + .5) / n[rec].sum()) / ((y + .5) / n[pri].sum())
out["candidate"] = out.q < a.q
cat = cs.primary_cat.astype("category"); cc = cat.cat.codes.to_numpy(); nc = len(cat.cat.categories); isrec = wk < a.recent
size = np.array([np.bincount(cc[~isrec], minlength=nc), np.bincount(cc[isrec], minlength=nc)], float)
P = np.zeros((len(terms), nc)); q0 = pairs[~isrec[pairs[:, 0]]]; np.add.at(P, (q0[:, 1], cc[q0[:, 0]]), 1)
expected = (P * np.divide(size[1], size[0], out=np.zeros(nc), where=size[0] > 0)).sum(1)[k]
out["mix_adj_ratio"] = np.divide(x, expected, out=np.full(len(k), np.nan), where=expected > 0)
if last_year.wk.nunique() == W:              # same weeks a year earlier: is the rise seasonal, and is the level higher?
    lyn = [(last_year.wk < 52 + a.recent).sum(), (last_year.wk >= 52 + a.recent).sum()]
    ly = [Counter(), Counter()]
    for g, w in zip(last_year.title.map(title_grams), last_year.wk):
        ly[int(w >= 52 + a.recent)].update(g)
    s1, s0 = [np.array([(c[t] + .5) / N for t in out.phrase]) for c, N in zip(ly, lyn)]
    out["last_year_ratio"] = s1 / s0
    out["vs_last_year"] = ((x + .5) / n[rec].sum()) / s1
out = out.sort_values(["q", "phrase"]); out.to_csv(D / f"arxiv_title_trends_{end}.csv", index=False, float_format="%.4g")

rng = np.random.default_rng(1); MN = range(8, 41); hits, nulls = [], {v: [] for v in MN}
for _ in range(a.shuffles):
    Xs = weekly(rng.permutation(wk)); hits.append(int((trend(Xs, n, rec, pri)[5] < a.q).sum()))
    for v in MN:
        nulls[v].append(len(new_terms(Xs, v)))
mn = next((v for v in MN if len(new_terms(X, v)) and np.mean(nulls[v]) <= 0.1 * len(new_terms(X, v))), None)
nt = new_terms(X, mn) if mn else []
pd.DataFrame({"phrase": [terms[i] for i in nt], "recent_titles": [int(X[i, rec].sum()) for i in nt],
              "prior_titles": [int(X[i, pri].sum()) for i in nt]}, columns=["phrase", "recent_titles", "prior_titles"]
             ).to_csv(D / f"arxiv_new_terms_{end}.csv", index=False)
swaps = []
for c in itertools.combinations(range(W), a.recent):
    if list(c) != rec:
        swaps.append(int((trend(X, n, list(c), [i for i in range(W) if i not in c])[5] < a.q).sum()))
cal = {"end": str(end), "recent_weeks": a.recent, "prior_weeks": nprior, "papers_per_week_latest_first": n_wk.tolist(),
       "phrases_tested": len(k), "pooled_overdispersion": round(float(pool), 3), "candidates": int(out.candidate.sum()),
       "shuffled_runs_with_a_hit": float(np.mean(np.array(hits) > 0)), "shuffled_mean_hits": float(np.mean(hits)),
       "week_swaps": len(swaps), "week_swaps_with_a_hit": int(np.sum(np.array(swaps) > 0)),
       "new_term_threshold": mn, "new_terms": len(nt),
       "new_terms_at_10_real_vs_shuffled": [len(new_terms(X, 10)), float(np.mean(nulls[10]))]}
(D / f"arxiv_title_trends_{end}_calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")
print(json.dumps(cal, indent=1))
print(out[out.candidate][["phrase", "recent_titles", "prior_titles", "share_ratio", "mix_adj_ratio", "z_adj", "q"]].round(3).to_string(index=False))
