"""Weekly scoop check: recent arXiv papers on how grading/scoring procedure changes LLM leaderboard rankings.

Usage: python scripts/rb_arxiv_watch.py [DAYS]   (default 30)
Writes results/rebuild/arxiv_watch_<date>.json and prints matching titles.
Recall check: a 30-day run on or before 2027-01-06 must list 2612.11906 (Psychias et al.).
"""
import datetime as dt
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "rebuild"
PAGE, MAX_PAGES = 100, 20
QUERY = ('(abs:verifier OR abs:grader OR abs:"answer extraction" OR abs:"answer parsing" OR abs:"scoring rule" '
         'OR abs:"scoring mode" OR abs:"evaluation harness" OR abs:"evaluation protocol" OR abs:judge) '
         'AND (abs:leaderboard OR abs:ranking OR abs:rankings) AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI OR cat:stat.ML)')
# ponytail: the API matches loosely (speculative-decoding "verifiers", robot "rankings"), so re-check locally.
PROCEDURE = re.compile(r"answer (extraction|parsing|matching)|scoring (rule|mode|function|procedure)|"
                       r"evaluation (harness|procedure|protocol)|grader|(answer|rule-based|math) verifier|"
                       r"math-verify|xverify|lm-eval|llm[- ]as[- ]a[- ]judge", re.I)
RANKING = re.compile(r"leaderboard|ranking|rank order|model ordering", re.I)


def fetch(query: str, start: int) -> str:
    url = ("http://export.arxiv.org/api/query?search_query=" + urllib.parse.quote(query)
           + f"&sortBy=submittedDate&sortOrder=descending&start={start}&max_results={PAGE}")
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")


def parse(feed: str) -> list[dict]:
    out = []
    for entry in re.findall(r"<entry>(.*?)</entry>", feed, re.S):
        get = lambda k: " ".join((re.search(rf"<{k}[^>]*>(.*?)</{k}>", entry, re.S) or [None, ""])[1].split())
        out.append({"id": get("id"), "published": get("published")[:10], "title": get("title"),
                    "summary": get("summary")})
    return out


def fetch_window(cutoff: str) -> tuple[list[dict], bool]:
    """All query results published on/after cutoff; second value False if MAX_PAGES cut the window short."""
    papers = []
    for page in range(MAX_PAGES):
        batch = parse(fetch(QUERY, page * PAGE))
        papers += [p for p in batch if p["published"] >= cutoff]
        if not batch or batch[-1]["published"] < cutoff:
            return papers, True
        time.sleep(3)  # arXiv API etiquette
    return papers, False


def main() -> None:
    cutoff = (dt.date.today() - dt.timedelta(days=DAYS)).isoformat()
    papers, complete = fetch_window(cutoff)
    hits = [p for p in papers if PROCEDURE.search(p["title"] + " " + p["summary"])
            and RANKING.search(p["title"] + " " + p["summary"])]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"arxiv_watch_{dt.date.today().isoformat()}.json"
    out.write_text(json.dumps({"query": QUERY, "days": DAYS, "cutoff": cutoff, "window_complete": complete,
                               "fetched_in_window": len(papers), "hits": hits}, indent=1), encoding="utf-8")
    print(f"{len(papers)} fetched since {cutoff} (window complete: {complete}); "
          f"{len(hits)} match both term groups -> {out}")
    for p in hits:
        print(f"  {p['published']}  {p['id']}  {p['title'][:110]}")


if __name__ == "__main__":
    main()
