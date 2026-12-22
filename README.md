# digest-feed

Collects AI/CS research-trend data on a schedule, so the digest can be written from it. Start at [LATEST.md](LATEST.md).

| job | when (Vietnam) | what |
|---|---|---|
| daily | every day, 05:23 | arXiv cs papers, Hugging Face Daily Papers, Hacker News, new GitHub repos → `digests/daily/` |
| weekly | Monday, 06:47 | volume, title trends, new surveys, for the week ending the previous Wednesday → `digests/weekly_*.md` |
| monthly | the 2nd, 08:17 | OpenAlex topic scan, impact, quiet fields, robotics → `trends/` |

GitHub can start scheduled jobs late, or occasionally drop one. The next arXiv run picks up where the last good one stopped.

## Set up (once)
1. Create an empty repo on GitHub named `digest-feed` (no README).
2. In this folder:
   ```powershell
   git init -b main
   git add -A
   git commit -m "digest feed"
   git remote add origin https://github.com/HydrogenDrinker/digest-feed.git
   git push -u origin main
   ```
3. Repo **Settings → Secrets and variables → Actions → New repository secret**: name `OPENALEX_API_KEY`, value your key. Never put the key in a file.
4. **Actions → collect → Run workflow**, job `setup`. It also catches up on arXiv since 10 November.

Optional: run job `backfill` once from `2025-09-01`. It gives the same weeks a year earlier, which is needed to separate real trends from conference seasons. It is long, and can be run again to continue if it stops.

## When something fails
GitHub emails you, and `LATEST.md` names the source. Other sources are still saved. Re-run from the Actions tab.

Run it locally instead: `pip install -r requirements.txt`, set `OPENALEX_API_KEY`, then `python scripts/feed.py daily`.

## Privacy
Holds only public metadata (titles, links, counts). Keep paper ideas and keys out of this repo.
Scripts 04, 05, 06, 10 and 11 and `skills_src/` are copies from `ResearchResearch`; change them there first.
