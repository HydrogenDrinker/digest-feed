import time
import re

ARXIV_CS_CATEGORIES = {
    "cs.AI": "Artificial Intelligence", "cs.AR": "Hardware Architecture", "cs.CC": "Computational Complexity",
    "cs.CE": "Computational Engineering, Finance, and Science", "cs.CG": "Computational Geometry",
    "cs.CL": "Computation and Language", "cs.CR": "Cryptography and Security", "cs.CV": "Computer Vision and Pattern Recognition",
    "cs.CY": "Computers and Society", "cs.DB": "Databases", "cs.DC": "Distributed, Parallel, and Cluster Computing",
    "cs.DL": "Digital Libraries", "cs.DM": "Discrete Mathematics", "cs.DS": "Data Structures and Algorithms",
    "cs.ET": "Emerging Technologies", "cs.FL": "Formal Languages and Automata Theory", "cs.GL": "General Literature",
    "cs.GR": "Graphics", "cs.GT": "Computer Science and Game Theory", "cs.HC": "Human-Computer Interaction",
    "cs.IR": "Information Retrieval", "cs.IT": "Information Theory", "cs.LG": "Machine Learning",
    "cs.LO": "Logic in Computer Science", "cs.MA": "Multiagent Systems", "cs.MM": "Multimedia",
    "cs.MS": "Mathematical Software", "cs.NA": "Numerical Analysis", "cs.NE": "Neural and Evolutionary Computing",
    "cs.NI": "Networking and Internet Architecture", "cs.OH": "Other Computer Science", "cs.OS": "Operating Systems",
    "cs.PF": "Performance", "cs.PL": "Programming Languages", "cs.RO": "Robotics", "cs.SC": "Symbolic Computation",
    "cs.SD": "Sound", "cs.SE": "Software Engineering", "cs.SI": "Social and Information Networks", "cs.SY": "Systems and Control",
}
ARXIV_ADJACENT = {
    "stat.ML": "Machine Learning (Statistics)", "eess.AS": "Audio and Speech Processing", "eess.IV": "Image and Video Processing",
    "eess.SP": "Signal Processing", "eess.SY": "Systems and Control (EESS)", "math.OC": "Optimization and Control",
    "math.IT": "Information Theory (Math)", "q-bio.NC": "Neurons and Cognition", "quant-ph": "Quantum Physics",
    "physics.comp-ph": "Computational Physics", "q-fin.CP": "Computational Finance", "econ.EM": "Econometrics",
}
ARXIV_LAST_CALL = [0.0]


def arxiv_fetch(params, tries=5):
    """Paced GET to export.arxiv.org/api/query (>=3 s spacing; on 429/503 waits 20,40,60.. s). Returns response text."""
    import requests
    for i in range(tries):
        wait = 3.2 - (time.time() - ARXIV_LAST_CALL[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get("https://export.arxiv.org/api/query", params=params, timeout=120)
            ARXIV_LAST_CALL[0] = time.time()
            if r.status_code == 200 and r.text.lstrip().startswith("<?xml"):
                return r.text
        except requests.RequestException:
            ARXIV_LAST_CALL[0] = time.time()
        time.sleep(20 * (i + 1))
    raise RuntimeError("arXiv API unavailable/rate-limited after retries; fall back to arxiv_oai_list or arxiv_new (RSS).")


def arxiv_query_string(query=None, cats=None, date_from=None, date_to=None):
    """Build arXiv search_query. query: plain phrase (-> all:"phrase") or raw fielded syntax (ti:, abs:, au:, all:)."""
    parts = []
    if query:
        parts.append(query if re.match(r"^\(?(ti|au|abs|all|cat|co|jr):", query) else f'all:"{query}"')
    if cats:
        parts.append("(" + " OR ".join(f"cat:{c}" for c in cats) + ")")
    if date_from or date_to:
        parts.append(f"submittedDate:[{date_from or '19910101'}0000 TO {date_to or '29991231'}2359]")
    return " AND ".join(parts) if parts else "all:*"


def arxiv_search(query=None, cats=None, date_from=None, date_to=None, max_results=100, sort="submittedDate"):
    """arXiv API search (newest first by default; sort='relevance' also valid). Dates 'YYYYMMDD'.
    Returns DataFrame [id, title, published, updated, primary_cat, cats, authors, summary, pdf]."""
    import xml.etree.ElementTree as ET
    import pandas as pd
    q = arxiv_query_string(query, cats, date_from, date_to)
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    rows, start = [], 0
    while start < max_results:
        n = min(200, max_results - start)
        root = ET.fromstring(arxiv_fetch({"search_query": q, "start": start, "max_results": n, "sortBy": sort, "sortOrder": "descending"}))
        ents = root.findall("a:entry", ns)
        for e in ents:
            pc = e.find("x:primary_category", ns)
            rows.append({
                "id": e.findtext("a:id", "", ns).split("/abs/")[-1],
                "title": " ".join(e.findtext("a:title", "", ns).split()),
                "published": e.findtext("a:published", "", ns)[:10],
                "updated": e.findtext("a:updated", "", ns)[:10],
                "primary_cat": pc.get("term") if pc is not None else None,
                "cats": ",".join(c.get("term") for c in e.findall("a:category", ns)),
                "authors": "; ".join(a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)[:8]),
                "summary": " ".join(e.findtext("a:summary", "", ns).split()),
                "pdf": e.findtext("a:id", "", ns).replace("/abs/", "/pdf/"),
            })
        if len(ents) < n:
            break
        start += n
    return pd.DataFrame(rows)


def arxiv_oai_list(date_from, date_until, set_spec="cs", max_records=20000):
    """Harvest arXiv metadata via OAI-PMH (oaipmh.arxiv.org, format 'arXiv'). Dates 'YYYY-MM-DD' (datestamp = last update).
    Returns DataFrame [id, title, categories, primary_cat, created, abstract]. Good for bulk category/keyword counts."""
    import requests
    import xml.etree.ElementTree as ET
    import pandas as pd
    ns = {"o": "http://www.openarchives.org/OAI/2.0/", "ax": "http://arxiv.org/OAI/arXiv/"}
    params = {"verb": "ListRecords", "metadataPrefix": "arXiv", "set": set_spec, "from": date_from, "until": date_until}
    rows = []
    while len(rows) < max_records:
        for i in range(5):
            r = requests.get("https://oaipmh.arxiv.org/oai", params=params, timeout=180)
            if r.status_code == 200:
                break
            time.sleep(int(r.headers.get("Retry-After", 10 * (i + 1))))
        root = ET.fromstring(r.content)
        for rec in root.iter("{http://www.openarchives.org/OAI/2.0/}record"):
            m = rec.find(".//ax:arXiv", ns)
            if m is None:
                continue
            cats = (m.findtext("ax:categories", "", ns) or "").split()
            rows.append({"id": m.findtext("ax:id", "", ns), "title": " ".join((m.findtext("ax:title", "", ns) or "").split()),
                         "categories": " ".join(cats), "primary_cat": cats[0] if cats else None,
                         "created": m.findtext("ax:created", "", ns), "abstract": " ".join((m.findtext("ax:abstract", "", ns) or "").split())})
        tok = root.find(".//o:resumptionToken", ns)
        if tok is None or not (tok.text or "").strip():
            break
        params = {"verb": "ListRecords", "resumptionToken": tok.text.strip()}
        time.sleep(3)
    return pd.DataFrame(rows[:max_records])


def arxiv_new(cat="cs.LG"):
    """Today's new announcements for a category via rss.arxiv.org (fast). Returns DataFrame [id,title,announce_type,summary,link]."""
    import requests
    import xml.etree.ElementTree as ET
    import pandas as pd
    r = requests.get(f"https://rss.arxiv.org/rss/{cat}", timeout=60)
    root = ET.fromstring(r.content)
    ns = {"arxiv": "http://arxiv.org/schemas/atom"}
    rows = []
    for it in root.iter("item"):
        link = it.findtext("link", "")
        rows.append({"id": link.rsplit("/", 1)[-1], "title": " ".join((it.findtext("title") or "").split()),
                     "announce_type": it.findtext("arxiv:announce_type", "", ns),
                     "summary": " ".join((it.findtext("description") or "").split())[:1500], "link": link})
    return pd.DataFrame(rows)


def arxiv_count(cats, date_from, date_to, query=None):
    """Total hits for a category/date window (optionally a phrase) via opensearch:totalResults. Dates 'YYYYMMDD'."""
    import xml.etree.ElementTree as ET
    txt = arxiv_fetch({"search_query": arxiv_query_string(query, cats, date_from, date_to), "max_results": 0})
    t = ET.fromstring(txt).findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    return int(t) if t else None
