import os
import time

TR_BASE = "https://api.openalex.org"


def tr_get(path, params):
    """OpenAlex GET with api_key (OPENALEX_API_KEY; declare credentials=['OpenAlex']) and backoff. Tracks spend in TR_COST[0]."""
    import requests
    k = os.environ.get("OPENALEX_API_KEY")
    if not k:
        raise RuntimeError("OPENALEX_API_KEY missing: declare credentials=['OpenAlex'] on this python call.")
    p = dict(params)
    p["api_key"] = k
    for i in range(5):
        r = requests.get(TR_BASE + "/" + path, params=p, timeout=90)
        if r.status_code == 200:
            d = r.json()
            c = (d.get("meta") or {}).get("cost_usd")
            if c:
                TR_COST[0] += float(c)
            return d
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** i)
            continue
        raise RuntimeError(f"OpenAlex {r.status_code}: {r.text[:300]}")
    raise RuntimeError("OpenAlex retries exhausted")


TR_COST = [0.0]


def tr_group_all(filter_str, group_key="primary_topic.id"):
    """All groups for a works group_by (cursor-paged). Returns dict key->(display_name, count)."""
    out = {}
    params = {"filter": filter_str, "group_by": group_key, "per-page": 200, "cursor": "*"}
    while True:
        d = tr_get("works", params)
        for g in d.get("group_by", []):
            out[str(g["key"]).split("/")[-1]] = (g.get("key_display_name"), g["count"])
        cur = d["meta"].get("next_cursor")
        if not cur or not d.get("group_by"):
            return out
        params["cursor"] = cur


def tr_topic_year_matrix(start=2012, end=2025, scope="primary_topic.field.id:17", level="primary_topic.id"):
    """Works counts per (topic, year) for every topic in scope — one paged group_by per year.
    level: 'primary_topic.id' | 'primary_topic.subfield.id'. Returns (counts_df [topic x year], names Series)."""
    import pandas as pd
    cols, names = {}, {}
    for y in range(start, end + 1):
        g = tr_group_all(f"{scope},publication_year:{y}", level)
        cols[y] = {k: v[1] for k, v in g.items()}
        names.update({k: v[0] for k, v in g.items()})
    df = pd.DataFrame(cols).fillna(0).astype(int)
    return df, pd.Series(names, name="name")


def tr_impact(scope="primary_topic.field.id:17", years="2014-2020", level="primary_topic.id", fwci_cut=2):
    """Age-controlled impact per topic: share of works published in `years` with FWCI > fwci_cut
    (field-weighted citation impact; 1.0 = world average). Returns DataFrame [n_window, n_high, hit_rate]."""
    import pandas as pd
    allw = tr_group_all(f"{scope},publication_year:{years}", level)
    hi = tr_group_all(f"{scope},publication_year:{years},fwci:>{fwci_cut}", level)
    rows = [{"key": k, "n_window": v[1], "n_high": hi.get(k, (None, 0))[1]} for k, v in allw.items()]
    df = pd.DataFrame(rows).set_index("key")
    df["hit_rate"] = df["n_high"] / df["n_window"].clip(lower=1)
    return df


def tr_classify(counts, impact=None, recent=3, prior=3, last_complete=None, min_works=200):
    """Score topics from a counts matrix (topic x year).
    share = topic / scope total per year (removes OpenAlex coverage growth).
    momentum = mean share over last `recent` complete years / mean share over the `prior` years before (log2).
    Labels: emerging (small, momentum>=0.5), hot (large, momentum>=0.3), losing_share (momentum<=-0.4; share shrinks, absolute count may still grow),
    quiet_high_impact (below-median volume, |momentum|<0.3, hit_rate >= 75th pct), steady otherwise."""
    import numpy as np
    import pandas as pd
    years = sorted(counts.columns)
    if last_complete is None:
        last_complete = years[-1]
    ys = [y for y in years if y <= last_complete]
    share = counts[ys] / counts[ys].sum(axis=0)
    r = ys[-recent:]
    p = ys[-(recent + prior):-recent]
    out = pd.DataFrame({
        "works_recent": counts[r].sum(axis=1),
        "share_recent_pct": 100 * share[r].mean(axis=1),
        "share_prior_pct": 100 * share[p].mean(axis=1),
    })
    out["momentum_log2"] = np.log2((out.share_recent_pct + 1e-6) / (out.share_prior_pct + 1e-6))
    c0, c1 = counts[p].mean(axis=1), counts[r].mean(axis=1)
    out["abs_growth_pct_per_yr"] = 100 * ((c1.clip(lower=1) / c0.clip(lower=1)) ** (1 / recent) - 1)
    out = out[counts[ys].sum(axis=1) >= min_works]
    if impact is not None:
        out = out.join(impact[["hit_rate", "n_window"]], how="left")
    med_vol = out.works_recent.median()
    hr75 = out["hit_rate"].quantile(0.75) if "hit_rate" in out else None

    def lab(row):
        m = row.momentum_log2
        if row.works_recent < med_vol and m >= 0.5:
            return "emerging"
        if row.works_recent >= med_vol and m >= 0.3:
            return "hot"
        if m <= -0.4:
            return "losing_share"
        if hr75 is not None and row.works_recent < med_vol and abs(m) < 0.3 and row.get("hit_rate", 0) >= hr75:
            return "quiet_high_impact"
        return "steady"
    out["label"] = out.apply(lab, axis=1)
    return out.sort_values("momentum_log2", ascending=False)


def tr_resurgent_works(filter_str, published_before=2012, recent_years=3, top=200, min_recent=30):
    """'Sleeping beauty'/revival detector: among the most-cited works in `filter_str` published before
    `published_before`, ratio of mean yearly citations in the last `recent_years` vs their earlier yearly mean.
    Returns DataFrame sorted by revival ratio."""
    import pandas as pd
    params = {"filter": f"{filter_str},publication_year:<{published_before}", "sort": "cited_by_count:desc",
              "per-page": min(top, 200), "select": "id,display_name,publication_year,cited_by_count,counts_by_year,primary_topic"}
    d = tr_get("works", params)
    rows = []
    for w in d.get("results", []):
        cby = {c["year"]: c["cited_by_count"] for c in (w.get("counts_by_year") or [])}
        if not cby:
            continue
        last = max(cby)
        rec = [cby.get(y, 0) for y in range(last - recent_years + 1, last + 1)]
        early = [cby.get(y, 0) for y in range(min(cby), last - recent_years + 1)]
        rmean = sum(rec) / recent_years
        emean = (sum(early) / len(early)) if early else 0
        if sum(rec) < min_recent:
            continue
        rows.append({"id": w["id"].split("/")[-1], "title": w["display_name"], "year": w["publication_year"],
                     "cited_by": w["cited_by_count"], "recent_per_yr": round(rmean, 1), "earlier_per_yr": round(emean, 1),
                     "revival_ratio": round(rmean / max(emean, 1), 2),
                     "topic": (w.get("primary_topic") or {}).get("display_name")})
    return pd.DataFrame(rows).sort_values("revival_ratio", ascending=False)
