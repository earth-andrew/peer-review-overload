# Publication counts for the policy-switch cases

`openalex_articles_<country>.csv`: journal articles per publication year with at least one
author affiliated to an institution in that country, from OpenAlex
(`/works?filter=institutions.country_code:<CC>,publication_year:1980-2020,type:article&group_by=publication_year`),
retrieved 22 December 2026.

These first copies were transcribed from the API response through a web fetch, not downloaded
by a script. Before publication they should be replaced by a scripted pull and checked.
New Zealand and the world total are still to be retrieved.
