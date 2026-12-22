"""Country series around each reform: growth in articles per higher-education researcher and in
share of world articles, before and after the reform date, for the reform country and comparison
countries chosen in advance.

    python data/compare.py      # writes results/cases_country_series.csv

Growth is the slope of log(series) on year, in % a year. A per-researcher window is marked when the
OECD flags a series break inside it, and is then not used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
CASES = {  # reform: (country, date, years before, years after, comparison countries)
    "Australia 1993": ("AUS", 1993, (1984, 1992), (1992, 2002), ["CAN", "NZL"]),
    "UK 1992": ("GBR", 1992, (1985, 1991), (1992, 1995), ["CAN", "NLD", "USA"]),
    "Norway 2004": ("NOR", 2004, (1995, 2003), (2004, 2012), ["SWE", "FIN", "NLD", "DNK"]),
    "Denmark 2009": ("DNK", 2009, (2001, 2008), (2009, 2016), ["SWE", "FIN", "NLD", "NOR"]),
    "Czech Republic 2004": ("CZE", 2004, (1996, 2003), (2004, 2012), ["SVK", "HUN", "PRT"]),
    "Spain 1989": ("ESP", 1989, (1982, 1989), (1990, 1997), ["PRT", "ITA"]),
    "China 2020": ("CHN", 2020, (2014, 2019), (2020, 2024), ["KOR", "IND", "USA"]),
}


def growth(series, window):
    s = series.dropna()
    s = s[(s.index >= window[0]) & (s.index <= window[1])]
    return np.polyfit(s.index, np.log(s.values), 1)[0] * 100 if len(s) >= 4 else np.nan


def main():
    articles = pd.read_csv(HERE / "openalex_articles.csv", index_col="year")
    oecd = pd.read_csv(HERE / "oecd_researchers.csv")
    he = oecd[oecd.measure == "H_RS"]
    researchers = he.pivot(index="year", columns="country", values="researchers_fte")
    breaks = he[he.status == "B"].groupby("country").year.apply(set).to_dict()
    share = articles.div(articles.WORLD, axis=0)
    rows = []
    for case, (focal, date, pre, post, others) in CASES.items():
        for c in [focal] + others:
            per = articles[c] / researchers[c] if c in researchers else pd.Series(dtype=float)
            broken = {w: any(w[0] < y <= w[1] for y in breaks.get(c, ())) for w in (pre, post)}
            per_pre, per_post = growth(per, pre), growth(per, post)
            rows.append({"case": case, "country": c, "role": "reform" if c == focal else "comparison",
                         "window_before": f"{pre[0]}-{pre[1]}", "window_after": f"{post[0]}-{post[1]}",
                         "per_researcher_before": np.nan if broken[pre] else per_pre,
                         "per_researcher_after": np.nan if broken[post] else per_post,
                         "share_before": growth(share[c], pre), "share_after": growth(share[c], post)})
    out = pd.DataFrame(rows)
    out["per_researcher_change"] = out.per_researcher_after - out.per_researcher_before
    out["share_change"] = out.share_after - out.share_before
    out.round(2).to_csv(HERE.parent / "results" / "cases_country_series.csv", index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
