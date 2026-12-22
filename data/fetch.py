"""Download the public series used for the policy-switch cases.

    python data/fetch.py

Writes, in data/:
  openalex_articles.csv     journal articles per year by country of an author's institution, for
                            the reform cases (Australia, Norway, Denmark, Czech Republic, Spain,
                            United Kingdom, China) and comparison countries, and in total
  oecd_researchers.csv      researchers in full-time equivalents, higher-education sector and
                            all sectors, from the OECD Main Science and Technology Indicators,
                            with the OECD's series-break flags
"""
import io
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).parent
YEARS = "1980-2024"
COUNTRIES = {"AU": "AUS", "NZ": "NZL", "CA": "CAN", "GB": "GBR", "NO": "NOR", "DK": "DNK",
             "SE": "SWE", "FI": "FIN", "NL": "NLD", "CZ": "CZE", "SK": "SVK", "HU": "HUN",
             "ES": "ESP", "PT": "PRT", "IT": "ITA", "CN": "CHN", "KR": "KOR", "JP": "JPN",
             "IN": "IND", "US": "USA"}
OPENALEX = "https://api.openalex.org/works"
MSTI = ("https://sdmx.oecd.org/public/rest/data/OECD.STI.STP,DSD_MSTI@DF_MSTI,1.3/"
        "{areas}.A.H_RS+T_RS.FTE..?startPeriod=1980&endPeriod=2023&format=csvfilewithlabels")


def articles(country=None):
    flt = f"publication_year:{YEARS},type:article"
    if country:
        flt = f"institutions.country_code:{country}," + flt
    groups = requests.get(OPENALEX, params={"filter": flt, "group_by": "publication_year"},
                          timeout=60).json()["group_by"]
    return pd.Series({int(g["key"]): g["count"] for g in groups}).sort_index()


def researchers():
    raw = requests.get(MSTI.format(areas="+".join(COUNTRIES.values())), timeout=120).text
    m = pd.read_csv(io.StringIO(raw))
    m = m[m.TRANSFORMATION == "_Z"]          # levels only, not growth rates
    return m[["REF_AREA", "MEASURE", "TIME_PERIOD", "OBS_VALUE", "OBS_STATUS"]].rename(
        columns={"REF_AREA": "country", "MEASURE": "measure", "TIME_PERIOD": "year",
                 "OBS_VALUE": "researchers_fte", "OBS_STATUS": "status"})


if __name__ == "__main__":
    pubs = pd.DataFrame({iso3: articles(cc) for cc, iso3 in COUNTRIES.items()})
    pubs["WORLD"] = articles()
    pubs.index.name = "year"
    pubs.to_csv(HERE / "openalex_articles.csv")
    researchers().sort_values(["country", "measure", "year"]).to_csv(
        HERE / "oecd_researchers.csv", index=False)
    print(pubs.loc[[1985, 1990, 1995, 2000, 2005]])
