"""Shared helpers for the ResearchResearch scripts.

Loads the helper libraries in ../skills_src (plain Python; deps: requests, pandas, numpy) and provides the
title-phrase utilities used by the digest and the field guide. Formulas: ../notes/metrics_and_methods.md.
"""
import os
import re
import sys
import argparse
import datetime as dt
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(line_buffering=True)   # keep progress visible if the process dies on exit
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills_src"
ARXIV_SOURCE_ID = "S4306400194"          # OpenAlex source id of arXiv
CS_FIELD = "primary_topic.field.id:17"   # OpenAlex Computer Science field
ADJ_SETS = "cs,stat,eess,physics:quant-ph,q-bio,q-fin,econ,math,physics:physics"


def load_helpers(*names, into=None):
    """exec skills_src/<name>/kernel.py into a namespace (dir names contain hyphens, so no import)."""
    ns = into if into is not None else {}
    for n in names:
        p = SKILLS / n / "kernel.py"
        exec(compile(p.read_text(encoding="utf-8"), str(p), "exec"), ns)
    return ns


def require_env(var="OPENALEX_API_KEY"):
    if not os.environ.get(var):
        sys.exit(f"{var} is not set. Export it in your shell before running (never hard-code it).")


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--out-root", default=None,
                   help="write outputs under this root instead of the project folder (use for test runs)")
    return p


def out_dir(args, *parts):
    root = Path(args.out_root).resolve() if args.out_root else ROOT
    d = root.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def newest(folder, pattern):
    """Latest file matching a dated name (sorted by name), and say which one. Avoids silently reusing an old scan."""
    fs = sorted((ROOT / folder).glob(pattern))
    if not fs:
        sys.exit(f"no {folder}/{pattern} found")
    print(f"using {folder}/{fs[-1].name}")
    return fs[-1]


def today():
    return dt.date.today().isoformat()


def in_window(s, w):
    return (s >= w[0]) & (s <= w[1])


def read_titles(path):
    df = pd.read_csv(path, dtype={"id": str, "created": str})   # ids MUST stay strings (2610.12340 != 2610.1234)
    df["created"] = df.created.str[:10]
    df["cats"] = df.categories.str.split()
    return df


def first_dates(df):
    """Recover first-submission dates. arXiv's OAI `created` moves when a paper is revised, so old papers look new.
    New-style ids are issued in order, so a paper's first date is close to that of its neighbours: the 25th percentile
    of `created` over the 101 nearest ids of the same month. `created` is kept if at most 3 days later than that,
    otherwise replaced. Papers whose id is older than the stored history are dropped (they are only revisions)."""
    df = df.sort_values("created").drop_duplicates("id")
    df = df[df.id.str.match(r"^\d{4}\.\d{5}$")]
    ym = "20" + df.id.str[:2] + "-" + df.id.str[2:4]
    df = df[ym >= df.created.min()[:7]].sort_values("id").reset_index(drop=True)
    o = pd.to_datetime(df.created).map(pd.Timestamp.toordinal)
    est = o.groupby(df.id.str[:4]).transform(lambda s: s.rolling(101, center=True, min_periods=1).quantile(.25))
    fix = {int(e): pd.Timestamp.fromordinal(int(e)).strftime("%Y-%m-%d") for e in est.unique()}
    df["created"] = df.created.where(o <= est + 3, est.map(lambda e: fix[int(e)]))
    return df


# ---------- title phrases (shared tokenisation; see metrics_and_methods.md) ----------
STOP_LIGHT = set("a an the of for and in on with to via from by as at is are be using towards toward into over under "
                 "through we our its it this that their beyond between can do does how what when why which without".split())
STOP_GENERIC = STOP_LIGHT | set("based new learning model models approach method methods study analysis framework system "
                                "systems large data neural network networks efficient robust".split())


def title_tokens(s):
    return [x for x in re.findall(r"[a-z][a-z0-9\-]+", str(s).lower()) if x not in STOP_LIGHT and len(x) > 2]


def title_grams(s):
    """Set of unigrams (minus generic words) + bigrams of consecutive light-filtered tokens (document frequency)."""
    w = title_tokens(s)
    g = {x for x in w if x not in STOP_GENERIC}
    g |= {a + " " + b for a, b in zip(w, w[1:])}
    return g


def distinctive_phrases(grams, mask, k=12, mindf=4, prior_frac=0.01):
    """Log-odds with informative Dirichlet prior (Monroe et al. 2008) of a subset vs the whole corpus.
    grams: Series of sets (whole corpus); mask: boolean Series for the subset. Returns ([(phrase, count)], n_subset)."""
    bg = Counter(); [bg.update(g) for g in grams]
    N = len(grams)
    sub = grams[mask]; n = len(sub)
    fg = Counter(); [fg.update(g) for g in sub]
    a0 = prior_frac * N
    out = []
    for term, c in fg.items():
        if c < mindf:
            continue
        b = bg[term]; p = b / N
        l1 = np.log((c + a0 * p) / (n - c + a0 * (1 - p)))
        l2 = np.log((b - c + a0 * p + 1e-9) / (N - n - (b - c) + a0 * (1 - p)))
        var = 1 / (c + a0 * p) + 1 / (max(b - c, 0) + a0 * p + 1e-9)
        out.append((term, c, (l1 - l2) / np.sqrt(var)))
    out.sort(key=lambda x: -x[2])
    keep = []
    for term, c, z in out:
        if any(term in kt.split() or kt in term.split() for kt, _ in keep):
            continue
        keep.append((term, c))
        if len(keep) >= k:
            break
    return keep, n


def phrase_change(grams_a, grams_b, min_total=25):
    """Week-over-week phrase change: add-one log-odds ratio / approx SE (doc frequency)."""
    fa = Counter(); [fa.update(g) for g in grams_a]
    fb = Counter(); [fb.update(g) for g in grams_b]
    na, nb = len(grams_a), len(grams_b)
    rows = []
    for term in set(fa) | set(fb):
        a, b = fa[term], fb[term]
        if a + b < min_total:
            continue
        z = (np.log((a + 1) / (na - a + 1)) - np.log((b + 1) / (nb - b + 1))) / np.sqrt(1 / (a + 1) + 1 / (b + 1))
        rows.append((term, a, b, round(100 * a / na, 2), round(100 * b / nb, 2), z))
    return pd.DataFrame(rows, columns=["phrase", "this_week", "prior_week", "pct_titles_now", "pct_titles_prior", "z"]
                        ).sort_values("z", ascending=False)
