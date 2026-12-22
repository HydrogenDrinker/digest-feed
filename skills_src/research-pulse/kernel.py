import os
import time
import datetime as dt


def pulse_days_ago(days):
    return (dt.datetime.utcnow() - dt.timedelta(days=days))


def hf_daily_papers(date=None, days=None, limit=100):
    """Hugging Face Daily Papers (community-curated, upvoted). date='YYYY-MM-DD' for one day, or days=N for the last N days.
    Returns DataFrame [date, arxiv_id, title, upvotes, comments, github_stars, summary]."""
    import requests
    import pandas as pd
    dates = [date] if date else [(pulse_days_ago(i)).strftime("%Y-%m-%d") for i in range(days or 1)]
    rows = []
    for d in dates:
        r = requests.get("https://huggingface.co/api/daily_papers", params={"date": d, "limit": limit}, timeout=60)
        if r.status_code != 200:
            continue
        for x in r.json():
            p = x.get("paper") or {}
            rows.append({"date": d, "arxiv_id": p.get("id"), "title": p.get("title") or x.get("title"),
                         "upvotes": p.get("upvotes"), "comments": x.get("numComments"),
                         "github_stars": p.get("githubStars"), "summary": (p.get("summary") or "")[:800]})
    df = pd.DataFrame(rows)
    return df.drop_duplicates("arxiv_id").sort_values("upvotes", ascending=False) if len(df) else df


def hf_trending(kind="models", limit=50, search=None):
    """Trending Hub repos: kind in models|datasets|spaces, sorted by trendingScore. Returns DataFrame."""
    import requests
    import pandas as pd
    p = {"sort": "trendingScore", "limit": limit}
    if search:
        p["search"] = search
    r = requests.get(f"https://huggingface.co/api/{kind}", params=p, timeout=60)
    r.raise_for_status()
    return pd.DataFrame([{"id": x.get("id"), "likes": x.get("likes"), "downloads": x.get("downloads"),
                          "trending": x.get("trendingScore"), "pipeline": x.get("pipeline_tag"),
                          "created": x.get("createdAt")} for x in r.json()])


def hn_search(query, days=30, min_points=20, limit=100):
    """Hacker News stories (Algolia) matching query in the last N days, with points/comments. Returns DataFrame."""
    import requests
    import pandas as pd
    since = int(pulse_days_ago(days).timestamp())
    r = requests.get("https://hn.algolia.com/api/v1/search", params={"query": query, "tags": "story",
                     "numericFilters": f"created_at_i>{since},points>{min_points}", "hitsPerPage": min(limit, 1000)}, timeout=60)
    r.raise_for_status()
    return pd.DataFrame([{"title": h.get("title"), "points": h.get("points"), "comments": h.get("num_comments"),
                          "url": h.get("url"), "hn": f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                          "date": (h.get("created_at") or "")[:10]} for h in r.json().get("hits", [])]).sort_values("points", ascending=False)


def gh_trending_repos(query="", days=30, topic=None, language=None, limit=50):
    """GitHub repos created in the last N days sorted by stars (proxy for 'trending'). Uses GITHUB_TOKEN if declared."""
    import requests
    import pandas as pd
    q = [query] if query else []
    q.append(f"created:>{pulse_days_ago(days).strftime('%Y-%m-%d')}")
    if topic:
        q.append(f"topic:{topic}")
    if language:
        q.append(f"language:{language}")
    h = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    r = requests.get("https://api.github.com/search/repositories", params={"q": " ".join(q), "sort": "stars", "order": "desc", "per_page": min(limit, 100)}, headers=h, timeout=60)
    r.raise_for_status()
    return pd.DataFrame([{"repo": x["full_name"], "stars": x["stargazers_count"], "created": x["created_at"][:10],
                          "description": (x.get("description") or "")[:200], "topics": ",".join(x.get("topics") or []),
                          "url": x["html_url"]} for x in r.json().get("items", [])])


def reddit_top(subreddit="MachineLearning", t="month", limit=50):
    """Top posts of a subreddit. Needs app-only OAuth: env REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET (custom credential)
    and oauth.reddit.com + www.reddit.com allowlisted. Anonymous JSON is refused (403) from this sandbox."""
    import requests
    import pandas as pd
    cid, sec = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
    if not (cid and sec):
        raise RuntimeError("Reddit needs REDDIT_CLIENT_ID/REDDIT_CLIENT_SECRET (Customize -> Credentials -> Add; declare on the cell).")
    ua = {"User-Agent": "research-pulse/0.1 (read-only research trend tracker)"}
    tok = requests.post("https://www.reddit.com/api/v1/access_token", auth=(cid, sec), data={"grant_type": "client_credentials"}, headers=ua, timeout=30).json()["access_token"]
    r = requests.get(f"https://oauth.reddit.com/r/{subreddit}/top", params={"t": t, "limit": limit}, headers={**ua, "Authorization": "bearer " + tok}, timeout=30)
    r.raise_for_status()
    return pd.DataFrame([{"title": c["data"]["title"], "score": c["data"]["score"], "comments": c["data"]["num_comments"],
                          "url": "https://www.reddit.com" + c["data"]["permalink"], "flair": c["data"].get("link_flair_text")}
                         for c in r.json()["data"]["children"]])


def openreview_notes(invitation, limit=1000, details=None):
    """OpenReview API v2 notes (e.g. 'ICLR.cc/2026/Conference/-/Submission'). Anonymous calls get ChallengeRequiredError here;
    set env OPENREVIEW_USERNAME/OPENREVIEW_PASSWORD (custom credential) to log in first. Returns list of raw notes."""
    import requests
    s = requests.Session()
    u, pw = os.environ.get("OPENREVIEW_USERNAME"), os.environ.get("OPENREVIEW_PASSWORD")
    if u and pw:
        tok = s.post("https://api2.openreview.net/login", json={"id": u, "password": pw}, timeout=30).json().get("token")
        if tok:
            s.headers["Authorization"] = "Bearer " + tok
    out, off = [], 0
    while len(out) < limit:
        p = {"invitation": invitation, "limit": min(1000, limit - len(out)), "offset": off}
        if details:
            p["details"] = details
        r = s.get("https://api2.openreview.net/notes", params=p, timeout=60)
        if r.status_code != 200:
            raise RuntimeError(f"OpenReview {r.status_code}: {r.text[:200]}")
        notes = r.json().get("notes", [])
        out.extend(notes)
        if len(notes) < p["limit"]:
            break
        off += len(notes)
    return out
