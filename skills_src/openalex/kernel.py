import os
import time
import json

OA_BASE = "https://api.openalex.org"
CS_FIELD_ID = "fields/17"


def oa_key():
    """Return the OpenAlex API key from OPENALEX_API_KEY (declare credentials=["OpenAlex"] on the cell)."""
    k = os.environ.get("OPENALEX_API_KEY")
    if not k:
        raise RuntimeError("OPENALEX_API_KEY missing: declare credentials=['OpenAlex'] on this python call. Never call OpenAlex keyless and never send mailto=.")
    return k


def oa_get(path, params=None, retries=4):
    """GET an OpenAlex endpoint (e.g. 'works', 'topics/T10028'); returns parsed JSON. Adds api_key; retries 429/5xx with backoff."""
    import requests
    p = dict(params or {})
    p["api_key"] = oa_key()
    url = path if path.startswith("http") else OA_BASE + "/" + path.lstrip("/")
    for i in range(retries):
        r = requests.get(url, params=p, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** i)
            continue
        raise RuntimeError(f"OpenAlex {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"OpenAlex failed after {retries} retries: {url}")


def oa_list(entity, filter=None, search=None, select=None, sort=None, max_results=200, per_page=200):
    """Cursor-paginate an entity list (works/authors/sources/institutions/topics/subfields/fields/funders/publishers/keywords).
    filter: dict or OpenAlex filter string, e.g. {"primary_topic.field.id": "17", "publication_year": "2024-2026"}.
    Returns list of records (up to max_results)."""
    if isinstance(filter, dict):
        filter = ",".join(f"{k}:{v}" for k, v in filter.items())
    params = {"per-page": min(per_page, 200), "cursor": "*"}
    if filter:
        params["filter"] = filter
    if search:
        params["search"] = search
    if select:
        params["select"] = select if isinstance(select, str) else ",".join(select)
    if sort:
        params["sort"] = sort
    out = []
    while len(out) < max_results:
        d = oa_get(entity, params)
        res = d.get("results", [])
        out.extend(res)
        cur = d.get("meta", {}).get("next_cursor")
        if not res or not cur:
            break
        params["cursor"] = cur
    return out[:max_results]


def oa_count(entity="works", filter=None, search=None):
    """Return meta.count for a query without fetching records."""
    if isinstance(filter, dict):
        filter = ",".join(f"{k}:{v}" for k, v in filter.items())
    params = {"per-page": 1}
    if filter:
        params["filter"] = filter
    if search:
        params["search"] = search
    return oa_get(entity, params)["meta"]["count"]


def oa_group_by(group_key, entity="works", filter=None, search=None):
    """Aggregate counts: e.g. oa_group_by('publication_year', filter={...}). Returns pandas DataFrame [key, key_display_name, count]."""
    import pandas as pd
    if isinstance(filter, dict):
        filter = ",".join(f"{k}:{v}" for k, v in filter.items())
    params = {"group_by": group_key}
    if filter:
        params["filter"] = filter
    if search:
        params["search"] = search
    d = oa_get(entity, params)
    return pd.DataFrame(d.get("group_by", []))


def oa_abstract(work):
    """Rebuild plain-text abstract from abstract_inverted_index."""
    inv = work.get("abstract_inverted_index") or {}
    pos = [(i, w) for w, idxs in inv.items() for i in idxs]
    return " ".join(w for _, w in sorted(pos))


def oa_works_df(works):
    """Flatten work records to a DataFrame of the commonly used columns."""
    import pandas as pd
    rows = []
    for w in works:
        pt = w.get("primary_topic") or {}
        src = ((w.get("primary_location") or {}).get("source") or {})
        rows.append({
            "id": (w.get("id") or "").replace("https://openalex.org/", ""),
            "title": w.get("display_name") or w.get("title"),
            "year": w.get("publication_year"),
            "date": w.get("publication_date"),
            "cited_by": w.get("cited_by_count"),
            "fwci": w.get("fwci"),
            "venue": src.get("display_name"),
            "type": w.get("type"),
            "topic": pt.get("display_name"),
            "subfield": (pt.get("subfield") or {}).get("display_name"),
            "doi": w.get("doi"),
            "authors": "; ".join(a.get("author", {}).get("display_name", "") for a in (w.get("authorships") or [])[:6]),
        })
    return pd.DataFrame(rows)


def oa_cs_taxonomy(field_id="17"):
    """Return (subfields_df, topics_df) for an OpenAlex field (default Computer Science), with works_count per topic."""
    import pandas as pd
    subs = oa_list("subfields", filter={"field.id": field_id}, max_results=500)
    sdf = pd.DataFrame([{"subfield_id": s["id"].split("/")[-1], "subfield": s["display_name"], "works_count": s.get("works_count"), "cited_by_count": s.get("cited_by_count")} for s in subs])
    tops = oa_list("topics", filter={"field.id": field_id}, max_results=5000)
    tdf = pd.DataFrame([{"topic_id": t["id"].split("/")[-1], "topic": t["display_name"], "subfield": (t.get("subfield") or {}).get("display_name"),
                         "works_count": t.get("works_count"), "cited_by_count": t.get("cited_by_count"),
                         "keywords": "; ".join((k if isinstance(k, str) else (k.get("display_name") or "")) for k in (t.get("keywords") or [])[:8]), "description": t.get("description")} for t in tops])
    return sdf.sort_values("works_count", ascending=False), tdf.sort_values(["subfield", "works_count"], ascending=[True, False])


def oa_find_topics(query, n=10):
    """Search OpenAlex topics by text (maps a phrase like 'graph neural networks' to topic ids)."""
    import pandas as pd
    d = oa_get("topics", {"search": query, "per-page": n})
    return pd.DataFrame([{"topic_id": t["id"].split("/")[-1], "topic": t["display_name"], "subfield": (t.get("subfield") or {}).get("display_name"),
                          "field": (t.get("field") or {}).get("display_name"), "works_count": t.get("works_count")} for t in d.get("results", [])])
