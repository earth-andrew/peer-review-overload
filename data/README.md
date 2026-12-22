# Public series for the policy-switch cases

Run `python data/fetch.py` to download them again (needs `requests`).

- `openalex_articles.csv`: journal articles per publication year with at least one author at an
  institution in Australia, New Zealand, Canada or the United Kingdom, and in total (OpenAlex).
- `oecd_researchers.csv`: researchers in full-time equivalents, higher-education sector (H_RS) and
  all sectors (T_RS), OECD Main Science and Technology Indicators. `status` B marks a break in the
  series (New Zealand 1992 and 2001; United Kingdom 1994 and 2005), so those series are not
  compared across a break.

Retrieved 22 December 2026.
