"""Collects research-digest data and writes data briefs. Run by .github/workflows/collect.yml, or by hand.

  python scripts/feed.py daily      arXiv, HF Daily Papers, Hacker News, GitHub -> pulse/, trends/arxiv/, digests/daily/
  python scripts/feed.py weekly     volume, title trends, surveys               -> digests/weekly_<Wednesday>.md
  python scripts/feed.py monthly    OpenAlex topic scan, impact, quiet fields, robotics -> trends/
  python scripts/feed.py setup      daily + monthly + weekly (first run)
  python scripts/feed.py backfill --from 2025-09-01    older arXiv titles; resumable, saves every week of data

The briefs hold numbers and links only, no interpretation. One failing source never stops the others: the error goes
to state.json, the brief says what is missing, and the exit code is 1 so GitHub sends a failure email.
Secrets: OPENALEX_API_KEY (optional; weekly surveys and monthly need it), GITHUB_TOKEN. Never written to any file.
"""
import json
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from _common import *

STATE = ROOT / "state.json"
TODAY = dt.datetime.now(dt.timezone.utc).date()
FAILED = []
D = dt.timedelta


# ---------- plumbing ----------
def redact(s):
    s = str(s)
    for k in ("OPENALEX_API_KEY", "GITHUB_TOKEN"):
        if os.environ.get(k):
            s = s.replace(os.environ[k], "***")
    return re.sub(r"(api_key=)[^&\s'\")]+", r"\1***", s)


def load_state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"sources": {}}


def save_state(**kw):
    s = load_state(); s.update(kw)
    STATE.write_text(json.dumps(s, indent=1, sort_keys=True), encoding="utf-8")


def step(name, fn, *args, needs_key=False):
    s = load_state(); rec = s["sources"].setdefault(name, {})
    if needs_key and not os.environ.get("OPENALEX_API_KEY"):
        rec["status"] = "skipped: OPENALEX_API_KEY not set"; save_state(**s); print(f"[skip] {name}"); return None
    t0 = time.time()
    try:
        out = fn(*args)
        s = load_state(); s["sources"][name] = {"status": "ok", "last_ok": TODAY.isoformat()}
        save_state(**s); print(f"[ok] {name} ({time.time() - t0:.0f} s)"); return out
    except (Exception, SystemExit) as e:
        s = load_state(); rec = s["sources"].setdefault(name, {})
        rec["status"] = "FAILED " + TODAY.isoformat() + ": " + " ".join(redact(f"{type(e).__name__}: {e}").split())[-300:]
        save_state(**s); FAILED.append(name); print(f"[FAILED] {name}: {rec['status']}"); return None


def run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], capture_output=True, text=True)
    print(redact(r.stdout[-3000:]))
    if r.returncode:
        raise RuntimeError(f"{script}: " + redact((r.stderr or r.stdout).strip() or "no output").splitlines()[-1][-250:])


def upsert(path, new, key, keep_first=()):
    """Merge rows by key; newest values win, except keep_first columns, which keep their first value."""
    if new is None or not len(new):
        return
    new = new.drop_duplicates(key, keep="last").astype({key: str})
    if path.exists():
        old = pd.read_csv(path, dtype={key: str})
        first = old.set_index(key)
        for c in keep_first:
            if c in first:
                new[c] = new[key].map(first[c]).where(new[key].isin(first.index), new[c])
        new = pd.concat([old, new]).drop_duplicates(key, keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    new.sort_values(key).to_csv(path, index=False)


def esc(s):
    return re.sub(r"([\[\]|<>*_`])", r"\\\1", " ".join(str(s).split()))


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


# ---------- arXiv ----------
def oai(d0, d1, set_spec="cs"):
    """OAI-PMH ListRecords with retries. Unlike the skill helper it raises instead of returning a partial harvest."""
    import requests
    A, O = "{http://arxiv.org/OAI/arXiv/}", "{http://www.openarchives.org/OAI/2.0/}"
    params, rows = {"verb": "ListRecords", "metadataPrefix": "arXiv", "set": set_spec, "from": str(d0), "until": str(d1)}, []
    while True:
        for i in range(6):
            wait = 15 * (i + 1)
            try:
                r = requests.get("https://oaipmh.arxiv.org/oai", params=params, timeout=180,
                                 headers={"User-Agent": "research-digest-feed (metadata trends)"})
                if r.status_code == 200:
                    root = ET.fromstring(r.content); break
                wait = min(int(r.headers.get("Retry-After") or wait), 300)
            except (requests.RequestException, ET.ParseError, ValueError):
                pass
            time.sleep(wait)
        else:
            raise RuntimeError(f"arXiv OAI-PMH unavailable for {d0}..{d1}")
        err = root.find(O + "error")
        if err is not None:
            if err.get("code") == "noRecordsMatch":
                return pd.DataFrame(rows)
            raise RuntimeError(f"arXiv OAI-PMH: {err.get('code')} {err.text}")
        for m in root.iter(A + "arXiv"):
            cats = (m.findtext(A + "categories") or "").split()
            rows.append({"id": m.findtext(A + "id"), "created": (m.findtext(A + "created") or "")[:10],
                         "primary_cat": cats[0] if cats else "", "categories": " ".join(cats),
                         "title": " ".join((m.findtext(A + "title") or "").split())})
        tok = root.find(".//" + O + "resumptionToken")
        if tok is None or not (tok.text or "").strip():
            return pd.DataFrame(rows)
        params = {"verb": "ListRecords", "resumptionToken": tok.text.strip()}
        time.sleep(3)


def store_titles(df, since):
    if not len(df):
        return 0
    df = df[df.created >= since]
    for month, g in df.groupby(df.created.str[:7]):
        upsert(ROOT / "trends" / "arxiv" / f"arxiv_titles_v1_{month}.csv", g, "id")
    return len(df)


def harvest(start, since, cursor, minutes=300):
    """Harvest by last-update date in 7-day slices; `cursor` in state.json moves only after a slice is saved."""
    t0, total, d0 = time.time(), 0, start
    while d0 <= TODAY:
        d1 = min(d0 + D(days=6), TODAY)
        total += store_titles(oai(d0, d1), since)
        save_state(**{cursor: min(d1, TODAY - D(days=1)).isoformat()})
        print(f"arXiv {d0}..{d1} saved, {total:,} records so far", flush=True)
        d0 = d1 + D(days=1)
        if d0 <= TODAY and time.time() - t0 > minutes * 60:
            raise RuntimeError(f"time limit reached at {d1}; run again to continue")
    return total


def arxiv_daily():
    s = load_state()
    start = dt.date.fromisoformat(s["arxiv_through"]) - D(days=2)      # re-read 2 days: late records
    return harvest(start, s["history_start"], "arxiv_through")


def arxiv_backfill(start):
    s = load_state()
    resume = s.get("backfill_through") if s.get("backfill_from") == start else None
    save_state(backfill_from=start)
    harvest(dt.date.fromisoformat(resume) if resume else dt.date.fromisoformat(start), start, "backfill_through")
    save_state(history_start=min(start, s["history_start"]))


def titles():
    fs = sorted((ROOT / "trends" / "arxiv").glob("arxiv_titles_v1_*.csv"))
    return first_dates(pd.concat([read_titles(f) for f in fs]))


# ---------- attention ----------
def hf_daily():
    P = load_helpers("research-pulse")
    df = P["hf_daily_papers"](days=5)
    if not len(df):
        raise RuntimeError("Hugging Face returned no papers for 5 days")
    df = df.drop(columns=["summary"]).assign(last_seen=TODAY.isoformat())
    for m, g in df.groupby(df.date.str[:7]):
        upsert(ROOT / "pulse" / f"hf_{m}.csv", g, "arxiv_id", keep_first=["date"])


def hn_daily():
    P = load_helpers("research-pulse")
    try:
        df = P["hn_search"]("arxiv.org", days=5, min_points=20)
    except KeyError:              # helper raises KeyError('points') on zero hits
        return
    df["last_seen"] = TODAY.isoformat()
    for m, g in df.groupby(df.date.str[:7]):
        upsert(ROOT / "pulse" / f"hn_{m}.csv", g, "hn")


def flag_spam(df):
    """Same repo name from 3+ owners = clone campaign (seen 2026-11-14). Flagged, never listed in a brief."""
    base = df.repo.str.split("/").str[1].str.lower().str.replace(r"[^a-z]", "", regex=True)
    owners = df.repo.str.split("/").str[0].groupby(base).nunique()
    return base.map(owners).ge(3) & base.ne("")


def github_daily():
    P = load_helpers("research-pulse"); out = []
    for q, kw in [("llm", {}), ("agent", {}), ("robotics", {}), ("", {"topic": "machine-learning"}), ("", {"topic": "deep-learning"})]:
        out.append(P["gh_trending_repos"](q, days=7, limit=50, **kw)); time.sleep(3)
    df = pd.concat(out).drop_duplicates("repo")
    df["clone_spam"] = flag_spam(df); df["last_seen"] = TODAY.isoformat()
    for m, g in df.groupby(df.created.str[:7]):
        upsert(ROOT / "pulse" / f"github_{m}.csv", g, "repo")


def pulse(kind, col, d0, d1):
    fs = sorted((ROOT / "pulse").glob(f"{kind}_*.csv"))
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"arxiv_id": str}) for f in fs])
    return df[in_window(df[col].astype(str), (str(d0), str(d1)))]


def attention_md(d0, d1, k):
    out = []
    hf = pulse("hf", "date", d0, d1)
    if len(hf):
        out += [f"### Hugging Face Daily Papers, {d0} to {d1} ({len(hf)} papers)", table(
            [(int(r.upvotes), f"[{esc(r.title)}](https://arxiv.org/abs/{r.arxiv_id})", "" if pd.isna(r.github_stars) else int(r.github_stars), r.date)
             for r in hf.fillna({"upvotes": 0}).sort_values("upvotes", ascending=False).head(k).itertuples()], ["upvotes", "paper", "repo stars", "date"])]
    hn = pulse("hn", "date", d0, d1)
    if len(hn):
        out += ["### Hacker News stories matching arxiv.org", table(
            [(int(r.points), int(r.comments), f"[{esc(r.title)}]({r.url})" if isinstance(r.url, str) else esc(r.title), f"[thread]({r.hn})")
             for r in hn.sort_values("points", ascending=False).head(k).itertuples()], ["points", "comments", "story", "hn"])]
    gh = pulse("github", "created", d0, d1)
    if len(gh):
        good = gh[~gh.clone_spam.astype(bool)].sort_values("stars", ascending=False).head(k)
        out += [f"### New GitHub repos ({int(gh.clone_spam.sum())} clone-spam repos hidden; not filtered for research relevance)", table(
            [(r.stars, f"[{esc(r.repo)}]({r.url})", esc("" if pd.isna(r.description) else r.description)) for r in good.itertuples()], ["stars", "repo", "description"])]
    return "\n\n".join(out) or "No data."


# ---------- briefs ----------
def status_md():
    s = load_state()["sources"]
    bad = [f"- **{k}**: {esc(v['status'])}" + (f" (last ok {v['last_ok']})" if v.get("last_ok") else " (never succeeded)")
           for k, v in sorted(s.items()) if v.get("status") != "ok"]
    return "**All sources ok.**" if not bad else "**Missing or stale data:**\n" + "\n".join(bad)


def daily_brief():
    m = titles(); cs = m[m.primary_cat.str.startswith("cs.")]
    days = cs[cs.created >= (TODAY - D(days=9)).isoformat()].created.value_counts().sort_index()
    txt = [f"# Daily data brief, {TODAY} (UTC)", status_md(), "## Attention, last 3 days (not impact)", attention_md(TODAY - D(days=3), TODAY, 10),
           "## arXiv cs.* papers by first-version date", table(days.items(), ["date", "papers"]),
           "The last 3-4 days are incomplete: arXiv's feed lags."]
    fn = ROOT / "digests" / "daily" / f"{TODAY}.md"; fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text("\n\n".join(txt) + "\n", encoding="utf-8")


def week_end():
    d = TODAY - D(days=4)
    return d - D(days=(d.weekday() - 2) % 7)       # latest Wednesday at least 4 days ago


def weekly_stats(end):
    through = load_state()["arxiv_through"]
    if through < (end + D(days=3)).isoformat():
        raise RuntimeError(f"arXiv data only reaches {through}; the week ending {end} would be undercounted")
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "titles.csv"
        m = titles(); m[m.created >= (end - D(days=20)).isoformat()].drop(columns=["cats"]).to_csv(f, index=False)
        run("05_digest_data.py", "--titles", f, "--week-end", end, "--skip-pulse")
    run("11_title_trends.py", "--end", end)
    m = titles(); cs = m[m.primary_cat.str.startswith("cs.")]
    m0 = load_state()["history_start"]               # complete months only
    t = cs[(cs.created.str[:7] < end.isoformat()[:7]) & (cs.created.str[:7] + "-01" >= m0)].groupby([cs.created.str[:7].rename("month"), "primary_cat"]).size().rename("papers").reset_index()
    t["share_pct"] = 100 * t.papers / t.groupby("month").papers.transform("sum")
    t.to_csv(ROOT / "trends" / "arxiv_monthly_shares.csv", index=False, float_format="%.3f")


def weekly_brief(end):
    dg = ROOT / "digests"; m = titles(); cs = m[m.primary_cat.str.startswith("cs.")]
    out = [f"# Weekly data brief, week ending {end}", status_md(),
           "Numbers and links only. Volume, attention and impact are separate and must stay separate."]
    wk = cs.created.map(lambda s: (end - dt.date.fromisoformat(s)).days // 7)
    c = cs[(wk >= 0) & (wk < 4)].assign(wk=wk).pivot_table(index="primary_cat", columns="wk", values="id", aggfunc="count", fill_value=0)
    c = c.reindex(columns=range(4), fill_value=0); tot = c.sum(); top = c.sum(axis=1).sort_values(ascending=False).head(15).index
    out += ["## Volume: arXiv cs.* (papers, share of cs.*)", table(
        [(k, *[f"{c.loc[k, w]:,} ({100 * c.loc[k, w] / max(tot[w], 1):.1f}%)" for w in (3, 2, 1, 0)], f"{100 * (cs[wk == 52].primary_cat == k).mean():.1f}%") for k in top]
        + [("**all cs.\\***", *[f"{tot[w]:,}" for w in (3, 2, 1, 0)], f"{(wk == 52).sum():,}")], ["category", "3 weeks earlier", "2 earlier", "1 earlier", "this week", "same week last year"])]
    f, g = dg / f"arxiv_title_trends_{end}.csv", dg / f"arxiv_title_trends_{end}_calibration.json"
    if f.exists() and g.exists():
        t, cal = pd.read_csv(f), json.loads(g.read_text())
        t = t[t.candidate]; ly = "last_year_ratio" in t
        out += [f"## Title trends: last {cal['recent_weeks']} weeks vs {cal['prior_weeks']} before",
                table([(esc(r.phrase), r.recent_titles, r.prior_titles, f"{r.share_ratio:.2f}x", f"{r.mix_adj_ratio:.2f}x", *((f"{r.last_year_ratio:.2f}x", f"{r.vs_last_year:.1f}x") if ly else ()), f"{r.q:.3f}") for r in t.head(25).itertuples()],
                      ["phrase", "recent", "before", "share ratio", "ratio within categories", *(("same rise last year", "level vs last year") if ly else ()), "q"]) if len(t) else "No candidates.",
                f"{len(t)} candidates, not confirmed trends (q < 0.10 of {cal['phrases_tested']:,} phrases). False-alarm check: {cal['shuffled_runs_with_a_hit']:.0%} of shuffled runs had any hit. "
                "A ratio within categories near 1 means the phrase only followed a wave of papers in one category. Other seasonality is not removed."]
        nt = pd.read_csv(dg / f"arxiv_new_terms_{end}.csv")
        out += ["**New terms:** " + (", ".join(f"{esc(r.phrase)} ({r.recent_titles})" for r in nt.itertuples()) or "none above chance.")]
    out += ["## Attention, last 7 days (not impact)", attention_md(TODAY - D(days=7), TODAY, 15)]
    sv = sorted(dg.glob("surveys_*.csv"))
    if sv and sv[-1].stem[8:] >= (TODAY - D(days=2)).isoformat():
        s = pd.read_csv(sv[-1]); s = s[s.kind == "most_recent"].sort_values("date", ascending=False)
        out += [f"## New surveys ({len(s)}; about 10% are false positives, check by eye)", table(
            [(r.date, f"[{esc(r.title)}]({r.link})", esc(r.venue), esc(r.topic_name)) for r in s.itertuples()], ["date", "survey", "venue", "topic"])]
    lab = newest("trends", "cs_topic_trend_labels_*.csv"); qf = sorted((ROOT / "trends").glob("quiet_fields_*.csv"))
    out += ["## OpenAlex tables in use", *filter(None, [load_state().get("scope_note")]), f"- Rising topics: `trends/{lab.name}`" + (f"\n- Deep-cut candidates: `trends/{qf[-1].name}`" if qf else "")]
    (dg / f"weekly_{end}.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")


def index_md():
    dg = ROOT / "digests"; w, d = sorted(dg.glob("weekly_*.md")), sorted((dg / "daily").glob("*.md"))
    L = ["# Latest", status_md()] + [f"- {n}: [{x[-1].stem}]({x[-1].relative_to(ROOT).as_posix()})" for n, x in (("Weekly brief", w), ("Daily brief", d)) if x]
    (ROOT / "LATEST.md").write_text("\n\n".join(L) + "\n", encoding="utf-8")


# ---------- OpenAlex ----------
def last_complete():
    return TODAY.year - 1 if TODAY.month >= 4 else TODAY.year - 2     # January-March: last year is still filling in


def openalex_scan():
    H = load_helpers("research-trends"); y = last_complete(); T = ROOT / "trends"
    n, names = H["tr_topic_year_matrix"](2016, TODAY.year)
    if n[y].sum() < 100000:
        raise RuntimeError(f"implausible CS total for {y}: {n[y].sum()}")
    imp = H["tr_impact"](years="2014-2020", fwci_cut=2)
    lab = H["tr_classify"](n, imp, last_complete=y).join(names)
    old = pd.read_csv(newest("trends", "cs_topic_year_counts_*.csv"), index_col=0)
    gone, new = old.index.difference(n.index), n.index.difference(old.index)
    note = ""
    if len(gone) + len(new) > 5:                 # OpenAlex moves topics between fields; shares then are not comparable
        note = f"{TODAY}: OpenAlex moved topics ({len(gone)} left CS, {len(new)} joined). Do not compare OpenAlex numbers with earlier scans."
        with open(T / "scope_changes.md", "a", encoding="utf-8") as fh:
            fh.write(f"## {note}\n\nLeft: " + "; ".join(f"{i} {old.topic[i]}" for i in gone) + "\n\nJoined: " + "; ".join(f"{i} {names[i]}" for i in new) + "\n\n")
    save_state(scope_note=note)
    n.insert(0, "topic", names.reindex(n.index)); n.to_csv(T / f"cs_topic_year_counts_2016-{TODAY.year}.csv")
    lab.to_csv(T / f"cs_topic_trend_labels_{TODAY:%Y-%m}.csv")


# Topics that sampled cs.RO papers map to (fields/arxiv_openalex_map_sample.csv, 2026-10). The CS scan misses most.
ROBOTICS = ["T10653", "T10879", "T11099", "T10191", "T10868", "T12290", "T11023", "T11615", "T10571", "T10462", "T10586"]


def robotics():
    """Own baseline: share of all CS + Engineering works. Not comparable with shares in the CS tables."""
    H = load_helpers("research-trends"); y = last_complete(); ga = H["tr_group_all"]
    scope = "primary_topic.id:" + "|".join(ROBOTICS)
    cs_ids = set(pd.read_csv(newest("trends", "cs_topic_year_counts_*.csv"), index_col=0).index)
    n, names = H["tr_topic_year_matrix"](y - 5, TODAY.year, scope=scope)
    tot = pd.Series({k: sum(ga(f"publication_year:{k},primary_topic.field.id:17|22", "primary_topic.field.id").get(f, (0, 0))[1] for f in ("17", "22"))
                     for k in range(y - 5, y + 1)})
    sh = 100 * n[list(tot.index)] / tot
    o = pd.DataFrame({"name": names, "in_cs_scan": pd.Series({t: t in cs_ids for t in ROBOTICS}), "works_recent": n[[y - 2, y - 1, y]].sum(axis=1),
                      "share_recent_pct": sh[[y - 2, y - 1, y]].mean(axis=1), "share_prior_pct": sh[[y - 5, y - 4, y - 3]].mean(axis=1)})
    o["momentum_log2"] = np.log2(o.share_recent_pct / o.share_prior_pct)
    for a_, b_ in ((2014, 2020), (2021, 2024)):
        o[f"hit_rate_{a_}_{b_ % 100}"] = H["tr_impact"](scope=scope, years=f"{a_}-{b_}").hit_rate
    o[f"works_{TODAY.year}_partial"] = n[TODAY.year]
    o.sort_values("momentum_log2", ascending=False).rename_axis("topic_id").to_csv(ROOT / "trends" / f"robotics_topics_{TODAY:%Y-%m}.csv", float_format="%.4g")


# ---------- jobs ----------
def daily():
    step("arxiv", arxiv_daily); step("huggingface", hf_daily); step("hackernews", hn_daily); step("github", github_daily)
    step("daily_brief", daily_brief)


def weekly():
    end = week_end()
    step("weekly_stats", weekly_stats, end)
    step("surveys", run, "06_survey_finder.py", "--from-digest", "--since", TODAY - D(days=9), needs_key=True)
    step("weekly_brief", weekly_brief, end)


def monthly():
    step("openalex_scan", openalex_scan, needs_key=True)
    step("cohort_impact", run, "04_cohort_impact.py", "--y1", last_complete(), needs_key=True)
    step("quiet_fields", run, "10_quiet_fields.py", "--authors", needs_key=True)
    step("robotics", robotics, needs_key=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", choices=["daily", "weekly", "monthly", "setup", "backfill"])
    p.add_argument("--from", dest="start", default=None, help="backfill: first paper date, YYYY-MM-DD")
    a = p.parse_args()
    if a.job in ("daily", "weekly", "setup"):
        daily()                                      # the weekly job refreshes the daily data first
    if a.job in ("monthly", "setup"):
        monthly()
    if a.job in ("weekly", "setup"):
        weekly()
    if a.job == "backfill":
        dt.date.fromisoformat(a.start or sys.exit("backfill needs --from YYYY-MM-DD"))
        step("backfill", arxiv_backfill, a.start)
    index_md()
    sys.exit(1 if FAILED else 0)
