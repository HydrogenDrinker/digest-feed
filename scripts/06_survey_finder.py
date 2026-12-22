"""Find recent surveys for OpenAlex topics: 3 most recent (since --since) + most-cited since --cited-since.

Topics: --topics T1,T2,...  or  --from-digest (rising + impact-shift + highest-impact + quiet-high-impact topics,
derived from the labels and cohort files exactly as in digest_2026-10-25.md).
Output: digests/surveys_<date>.csv.  ~10% of raw keyword matches are false positives: eyeball the result.
"""
from _common import *

INC = re.compile(r"\b(?:survey|review|overview|tutorial|state[- ]of[- ]the[- ]art|roadmap|open problems|systematic mapping)\b", re.I)
EXC = re.compile(r"(?:questionnaire|survey[- ]based|survey (?:data|study|results|respondents|experiment|research on)|survey of (?:students|teachers|users|employees|practitioners|developers|librarians|faculty|parents|\d)|national survey|online survey|\bpeer[- ]review|code review|(?:app|user|online|product|customer|movie|hotel|consumer|e-commerce|amazon|yelp) reviews?\b|review (?:helpfulness|rating|text|spam)|reviewer"
                 r"|^book review|special issue|editorial|fake review|review system|libguide review|survey clustering|review screening|expert review|in review\b|\breview of (?:the )?book"
                 r"|survey insights|implementation roadmap|roadmap to \d{4}|using published scientific literature review"
                 # added 2026-11-15 after manual review of false positives
                 r"|survey[- ](?:vehicle|calibrat\w*)|review[- ](?:level|bombing|outsourcing|and-edit|informativeness)"
                 r"|(?:output|engineering|contract|selective) review|exploratory survey|survey of student|perceptions? survey"
                 r"|^overview of the .{0,60}(?:task|track|challenge)|reidentification exercise|^review of:|survey (?:synthesis|generation))", re.I)
SURV = 'survey|review|overview|tutorial|"state of the art"|roadmap|"open problems"'


def bad_reviews(t):
    tl = t.lower()
    if re.search(r"review[- ]based|review[- ]aware|review[- ]driven|reviews? (?:text|data|mining)|sentiment", tl):
        return True
    for mm in re.finditer(r"\breviews\b", tl):
        if not re.search(r"(?:literature|systematic|umbrella|scoping|of) $", tl[max(0, mm.start() - 12):mm.start()]):
            return True
    return False


def is_survey(t):
    return bool(INC.search(t)) and not EXC.search(t) and not bad_reviews(t)


p = base_parser(__doc__)
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--topics")
g.add_argument("--from-digest", action="store_true")
p.add_argument("--labels", default=None, help="default: newest trends/cs_topic_trend_labels_*.csv")
p.add_argument("--cohort", default=None, help="default: newest trends/cs_topic_impact_by_cohort_*.csv")
p.add_argument("--since", default="2025-01-01")
p.add_argument("--cited-since", default="2024-01-01")
p.add_argument("--until", default=today())
p.add_argument("--min-venue-h", type=int, default=40)
p.add_argument("--per-topic", type=int, default=3)
a = p.parse_args()
require_env()
a.labels = a.labels or newest("trends", "cs_topic_trend_labels_*.csv")
a.cohort = a.cohort or newest("trends", "cs_topic_impact_by_cohort_*.csv")
H = load_helpers("openalex")
oa_list = H["oa_list"]

topics = {}
if a.topics:
    for t_ in a.topics.split(","): topics[t_.strip()] = ["requested"]
else:
    lab = pd.read_csv(a.labels).rename(columns={"Unnamed: 0": "tid"}).set_index("tid")
    coh = pd.read_csv(a.cohort).set_index("topic_id")
    rel = coh[coh.reliable].join(lab[["momentum_log2"]])
    rel["sig"] = rel.impact_momentum_log2.abs() > 2 * rel.se_log2
    newn = [c for c in coh.columns if c.startswith("n_") and c.count("_") == 2][1]          # n_2021_2024
    relh = [c for c in coh.columns if c.startswith("rel_hit_")][-1]
    picks = [("Rising topics", lab[lab.label.isin(["hot", "emerging"])].sort_values("momentum_log2", ascending=False).head(16).index),
             ("Rising impact", rel[rel.sig & (rel[newn] >= 2000)].sort_values("impact_momentum_log2", ascending=False).head(8).index),
             ("Falling impact", rel[rel.sig & (rel[newn] >= 2000)].sort_values("impact_momentum_log2").head(8).index),
             ("Highest-impact large topics", rel[rel[newn] >= 5000].sort_values(relh, ascending=False).head(8).index),
             ("Quiet high impact", lab[lab.label == "quiet_high_impact"].index)]
    for sec, ids in picks:
        for t_ in ids: topics.setdefault(t_, []).append(sec)
print(f"{len(topics)} topics")

def fetch(tid, since, sort, n):
    rows = []
    for x in oa_list("works", filter=f"primary_topic.id:{tid},from_publication_date:{since},to_publication_date:{a.until},title.search:{SURV}",
                     sort=sort, max_results=n, per_page=n,
                     select="id,title,publication_date,primary_location,primary_topic,cited_by_count,fwci,doi,language"):
        src = ((x.get("primary_location") or {}).get("source") or {})
        rows.append(dict(topic_id=tid, topic_name=(x.get("primary_topic") or {}).get("display_name"),
                         title=" ".join((x.get("title") or "").split()), date=x.get("publication_date"),
                         venue=src.get("display_name"), source_id=(src.get("id") or "").split("/")[-1], stype=src.get("type"),
                         cited_by=x.get("cited_by_count"), fwci=x.get("fwci"), doi=x.get("doi"), lang=x.get("language"),
                         oa_id=x["id"].split("/")[-1]))
    return rows

rec = pd.DataFrame([r for t_ in topics for r in fetch(t_, a.since, "publication_date:desc", 60)])
cit = pd.DataFrame([dict(r, rank=i) for t_ in topics for i, r in enumerate(fetch(t_, a.cited_since, "cited_by_count:desc", 40))])
sids = sorted((set(rec.source_id) | set(cit.source_id)) - {""}); hidx = {}
for k in range(0, len(sids), 50):
    for s_ in oa_list("sources", filter={"openalex_id": "|".join(sids[k:k + 50])}, select="id,summary_stats", max_results=60, per_page=50):
        hidx[s_["id"].split("/")[-1]] = (s_.get("summary_stats") or {}).get("h_index")

def ok(df):
    df = df.copy()
    df["venue_h"] = df.source_id.map(hidx)
    df["is_arxiv"] = (df.source_id == ARXIV_SOURCE_ID) | df.doi.fillna("").str.contains("10.48550")
    keep = ((df.lang == "en") & df.title.map(is_survey) & (df.stype.isin(["journal", "conference", "book series"]) | df.is_arxiv)
            & (df.is_arxiv | (df.venue_h.fillna(0) >= a.min_venue_h)))
    return df[keep]

r = ok(rec)
r["key"] = r.title.str.lower().str.replace(r"[^a-z0-9]", "", regex=True).str[:70]
r = r.sort_values(["topic_id", "key", "is_arxiv", "date"], ascending=[True, True, True, False]).drop_duplicates(["topic_id", "key"])
recent = r.sort_values(["topic_id", "date"], ascending=[True, False]).groupby("topic_id").head(a.per_topic).assign(kind="most_recent")
top = ok(cit).sort_values(["topic_id", "rank"]).groupby("topic_id").head(1).assign(kind=f"most_cited_since_{a.cited_since[:4]}")
out = pd.concat([recent, top])
out["link"] = out.doi.where(out.doi.notna() & (out.doi != ""), "https://openalex.org/" + out.oa_id)
out["digest_sections"] = out.topic_id.map(lambda t_: "; ".join(topics.get(t_, [])))
cols = ["topic_id", "topic_name", "digest_sections", "kind", "date", "title", "venue", "venue_h", "cited_by", "fwci", "link", "oa_id"]
fn = out_dir(a, "digests") / f"surveys_{today()}.csv"
out[cols].to_csv(fn, index=False)
missing = sorted(set(topics) - set(recent.topic_id))
print(f"{len(recent)} recent surveys for {recent.topic_id.nunique()} topics; no recent survey: {missing}")
print(f"wrote {fn}")
