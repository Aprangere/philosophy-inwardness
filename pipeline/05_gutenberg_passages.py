# 05_gutenberg_passages.py: books of Project Gutenberg matched to the thinkers and cut into passages, in two rounds.
#   py pipeline/05_gutenberg_passages.py STEP      (run from the repository root)
#
#   first    English books with a philosophy subject, author matched to a thinker by name (206 authors kept in the study)
#   match    all English books of each thinker, author matched by identifier (data/texts/gutenberg_matches.csv)
#   second   downloads the books found by "match" and cuts them into passages (194 further authors kept in the study)
import io
import os
import re
import sqlite3
import tarfile
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from collections import defaultdict

import pandas as pd
import requests

from common import (DATA, OUT, USER_AGENT, birth_year, download_text, gutenberg_session, out, passages, run,
                    strip_boilerplate)

CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
RDF_URL = "https://www.gutenberg.org/cache/epub/feeds/rdf-files.tar.bz2"
CULTURA_DB = "cultura_03_2025.db"                  # not distributed here: https://doi.org/10.17605/OSF.IO/2EUXR
OCCUPATION_COLUMNS = ["social.sciences", "literature.and.poetry", "language.and.textual.scholarship", "history.and.documentation",
                      "politics.and.law", "intellectual", "communication.and.media", "NA.", "physical.sciences",
                      "logic.and.mathematics", "life.sciences.and.medicine", "na", "music", "visual.arts", "business.and.finance",
                      "military", "manual.labor", "exploration", "sports", "science", "art"]


def download_books(books, path, make_rows):
    """Downloads each book once and appends its passages to the file; books already in the file are skipped."""
    done = set(pd.read_csv(path, usecols=["book_id"]).book_id) if os.path.exists(path) else set()
    session = gutenberg_session()
    for n, book in enumerate(books.itertuples(index=False), 1):
        if book.gutenberg_id in done:
            continue
        text = download_text(session, book.gutenberg_id)
        rows = make_rows(book, text) if text else None
        if rows is not None and len(rows):
            rows.assign(book_id=book.gutenberg_id).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        if n % 25 == 0:
            print(f"{n}/{len(books)} books", flush=True)
        time.sleep(1.5)


# ================================================================== first round: matching by name
PHILOSOPHY = ["philosophy", "ethics", "metaphysics", "logic", "moral", "epistemology", "ontology", "aesthetics"]


def normalise_name(raw):
    """"Kant, Immanuel, 1724-1804" and "Immanuel Kant" both become "immanuel kant"."""
    if not isinstance(raw, str):
        return ""
    date = re.compile(r"^[\d\s\?\-\.]+$|^[\d\s\?\-\.]*(bce?|ce)\b.*$", re.IGNORECASE)
    parts = [p.strip() for p in unicodedata.normalize("NFKC", raw).split(",") if p.strip()]
    parts = [p for p in parts if not date.match(p)]
    if not parts:
        return ""
    return (f"{parts[1]} {parts[0]}" if len(parts) >= 2 else parts[0]).lower().strip()


def first_books():
    """Books of the first round with the thinker matched by the name of the first author."""
    r = requests.get(CATALOG_URL, headers={"User-Agent": USER_AGENT}, timeout=(30, 180))
    r.raise_for_status()
    c = pd.read_csv(io.StringIO(r.content.decode("utf-8", errors="replace")), dtype=str)
    c = c[(c.Type.str.strip() == "Text") & (c.Language.str.strip() == "en")]
    words = c.Subjects.fillna("").str.lower() + " " + c.Bookshelves.fillna("").str.lower()
    c = c[words.apply(lambda s: any(k in s for k in PHILOSOPHY))]
    scored = pd.read_excel(f"{DATA}/database/familiarity.xlsx", usecols=["name_en", "wikidata_id", "Score_Knowledge"])
    by_name = {normalise_name(str(r.name_en)): (r.wikidata_id, r.Score_Knowledge) for r in scored.itertuples()}
    by_name.pop("", None)
    authors = c.Authors.fillna("").str.split(";").str[0].str.strip()
    matches = [by_name.get(normalise_name(a), (None, 0)) for a in authors]
    books = pd.DataFrame({"gutenberg_id": c["Text#"].astype(int), "book_name": c.Title.str.replace(r"[\r\n]+", " ", regex=True).str.strip(),
                          "author_birth_year": [birth_year(a) for a in authors],
                          "wikidata_id": [m[0] for m in matches], "score": [m[1] for m in matches]})
    return books[books.wikidata_id.notna() & (books.score >= 4)]


def first():
    thinkers = pd.read_csv(f"{DATA}/database/retained_thinkers.csv").drop_duplicates(subset="wikidata_id")
    thinkers = thinkers[["wikidata_id", "name_en", "impact_year", "gender", "country", "region", "macro_region", "Score_Knowledge"]
                        + OCCUPATION_COLUMNS].set_index("wikidata_id")

    def rows(book, text):
        chunks = [c for c in passages(strip_boilerplate(text, "EBOOK")) if len(c.split()) > 20]
        t = thinkers.loc[book.wikidata_id]
        century = None if pd.isna(book.author_birth_year) else book.author_birth_year // 100 * 100
        return pd.DataFrame({"name_en": t.name_en, "wikidata_id": book.wikidata_id, "chunk_text": chunks,
                             "knowledge_score": t.Score_Knowledge, "impact_year": t.impact_year, "book_name": book.book_name,
                             "book_date": pd.NA, "author_birth_year": book.author_birth_year, "century": century,
                             **{k: t[k] for k in ["country", "region", "macro_region", "gender"] + OCCUPATION_COLUMNS}})

    books = first_books()
    download_books(books[books.wikidata_id.isin(thinkers.index)], out("texts/first_round.csv"), rows)


# ================================================================== second round: matching by identifier
# Three routes, in order: Wikidata's Gutenberg author id (P1938); the Wikipedia page shared by the Gutenberg author and Cultura;
# surname, given names and birth year (within 2 years). Only authors count: translators and editors are ignored. No subject filter.
MANUAL_REJECT = {"Jones, Easley S. (Easley Stephen)": "writing-manual author, not E. Stanley Jones (missionary)",
                 "Millar, John": "physician (Observations on antimony), not John Millar the philosopher"}
NS = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "dcterms": "http://purl.org/dc/terms/",
      "pgterms": "http://www.gutenberg.org/2009/pgterms/", "dcam": "http://purl.org/dc/dcam/"}
ABOUT, RESOURCE = "{%s}about" % NS["rdf"], "{%s}resource" % NS["rdf"]


def ascii_lower(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def wiki_key(url):
    """A Wikipedia address as "language:title"."""
    if not isinstance(url, str) or "wikipedia.org/wiki/" not in url:
        return ""
    host, title = url.split("wikipedia.org/wiki/", 1)
    language = host.rstrip(".").split("//")[-1].split(".")[0]
    return f"{language}:{urllib.parse.unquote(title).replace(' ', '_').split('#')[0]}".lower()


def surname_and_given(name):
    """"Chesterton, G. K. (Gilbert Keith)" -> ("chesterton", ["gilbert", "keith"])."""
    parts = [p.strip() for p in name.split(",") if p.strip()]
    surname = ascii_lower(parts[0]).split()[-1] if parts else ""
    given = []
    if len(parts) >= 2:
        long_form = re.search(r"\(([^)]+)\)", parts[1])
        given = ascii_lower(long_form.group(1) if long_form else parts[1]).replace(".", ". ").split()
    return surname, given


def given_names_agree(a, b):
    """Initials agree position by position; two full first names must be identical."""
    if not a or not b:
        return False
    full = lambda t: len(t) > 2 and not t.endswith(".")
    if full(a[0]) and full(b[0]) and a[0] != b[0]:
        return False
    return all(x[0] == y[0] for x, y in zip(a, b))


def rdf_catalog():
    """One row per (English text book, author), from the RDF catalogue of Project Gutenberg (about 125 MB)."""
    path = out("texts/rdf-files.tar.bz2")
    if not os.path.exists(path):
        with requests.get(RDF_URL, stream=True, timeout=(30, 600), headers={"User-Agent": USER_AGENT}) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    rows = []
    with tarfile.open(path, "r:bz2") as tar:
        for member in tar:
            if not member.name.endswith(".rdf"):
                continue
            book = ET.fromstring(tar.extractfile(member).read()).find("pgterms:ebook", NS)
            if book is None:
                continue
            kind = book.findtext("dcterms:type/rdf:Description/rdf:value", "", NS)
            languages = [e.text for e in book.findall("dcterms:language/rdf:Description/rdf:value", NS)]
            if kind != "Text" or "en" not in languages:
                continue
            subjects, locc = [], []
            for d in book.findall("dcterms:subject/rdf:Description", NS):
                scheme = d.find("dcam:memberOf", NS).get(RESOURCE, "")
                (locc if scheme.endswith("LCC") else subjects).append(d.findtext("rdf:value", "", NS))
            base = {"gutenberg_id": int(book.get(ABOUT).split("/")[-1]),
                    "title": re.sub(r"\s+", " ", book.findtext("dcterms:title", "", NS)).strip(),
                    "language": ";".join(languages), "subjects": "; ".join(subjects), "locc": ";".join(locc),
                    "downloads": book.findtext("pgterms:downloads", "", NS)}
            for agent in book.findall("dcterms:creator/pgterms:agent", NS):
                born = agent.findtext("pgterms:birthdate", None, NS)
                page = next((w.get(RESOURCE) for w in agent.findall("pgterms:webpage", NS)), "")
                rows.append({**base, "agent_id": int(agent.get(ABOUT).split("/")[-1]),
                             "agent_name": agent.findtext("pgterms:name", "", NS),
                             "agent_birth": int(born) if born else None, "agent_wiki": wiki_key(page)})
    return pd.DataFrame(rows)


def gutenberg_ids(ids):
    """Wikidata property P1938 (Project Gutenberg author id) of the thinkers, kept in a cache file."""
    path = out("texts/wikidata_p1938.csv")
    if not os.path.exists(path):
        found = []
        headers = {"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"}
        for i in range(0, len(ids), 100):
            values = " ".join("wd:" + q for q in ids[i:i + 100])
            query = f"SELECT ?item ?gid WHERE {{ VALUES ?item {{ {values} }} ?item wdt:P1938 ?gid . }}"
            r = requests.get("https://query.wikidata.org/sparql", params={"query": query}, headers=headers, timeout=60)
            r.raise_for_status()
            found += [(b["item"]["value"].split("/")[-1], int(b["gid"]["value"]))
                      for b in r.json()["results"]["bindings"] if b["gid"]["value"].isdigit()]
            time.sleep(0.5)
        pd.DataFrame(found, columns=["wikidata_id", "agent_id"]).drop_duplicates().to_csv(path, index=False)
    return pd.read_csv(path, dtype={"agent_id": int})


def match_authors(books, db):
    agents = books.drop_duplicates("agent_id")[["agent_id", "agent_name", "agent_birth", "agent_wiki"]]
    matched = {}                                                              # agent -> (thinker, route)
    for q, a in gutenberg_ids(db.wikidata_id.tolist()).itertuples(index=False):
        matched.setdefault(a, (q, "wikidata"))

    con = sqlite3.connect(CULTURA_DB)
    pages = pd.read_sql("SELECT individual_wikidata_id AS wikidata_id, wikipedia_page_url FROM individual_wikipedia", con)
    con.close()
    pages = pages[pages.wikidata_id.isin(db.wikidata_id)]
    by_page = {wiki_key(u): q for q, u in pages.itertuples(index=False) if wiki_key(u)}
    for a, page in agents[["agent_id", "agent_wiki"]].itertuples(index=False):
        if a not in matched and page in by_page:
            matched[a] = (by_page[page], "wikipedia")

    by_surname = defaultdict(list)
    for q, name, year in db[["wikidata_id", "name_en", "impact_year"]].itertuples(index=False):
        tokens = ascii_lower(name).replace(",", "").replace(".", ". ").split()
        if tokens:
            by_surname[tokens[-1]].append((q, tokens[:-1], year - 35))
    for a, name, born in agents[["agent_id", "agent_name", "agent_birth"]].itertuples(index=False):
        if a in matched or pd.isna(born) or re.search(r"\bMrs\.", name) or name in MANUAL_REJECT:
            continue
        surname, given = surname_and_given(name)
        candidates = {q for q, db_given, b in by_surname.get(surname, [])
                      if abs(b - born) <= 2 and (given_names_agree(given, db_given) or (not given and not db_given))}
        if len(candidates) == 1:
            matched[a] = (candidates.pop(), "name_year")

    m = pd.DataFrame([(a, q, how) for a, (q, how) in matched.items()], columns=["agent_id", "wikidata_id", "match_method"])
    return books.merge(m, on="agent_id").merge(
        db[["wikidata_id", "name_en", "impact_year", "Score_Knowledge", "macro_region"]], on="wikidata_id")


def match():
    db = pd.read_csv(f"{DATA}/database/retained_thinkers.csv",
                     usecols=["wikidata_id", "name_en", "impact_year", "Score_Knowledge", "macro_region"])
    matched = match_authors(rdf_catalog(), db.dropna(subset=["wikidata_id"]))
    matched.to_csv(out("texts/gutenberg_matches.csv"), index=False)
    print(matched.gutenberg_id.nunique(), "books,", matched.wikidata_id.nunique(), "thinkers")


def second():
    def rows(book, text):
        chunks = [c for c in passages(strip_boilerplate(text)) if len(c.split()) > 20]
        return pd.DataFrame({"gutenberg_id": book.gutenberg_id, "title": book.title, "wikidata_id": book.wikidata_id,
                             "name_en": book.name_en, "impact_year": book.impact_year, "match_method": book.match_method,
                             "chunk_id": [f"{book.gutenberg_id}_{i}" for i in range(len(chunks))],
                             "chunk_position": range(len(chunks)), "chunk_text": chunks})

    matched = pd.read_csv(f"{OUT}/texts/gutenberg_matches.csv").drop_duplicates("gutenberg_id")
    download_books(matched, out("texts/second_round.csv"), rows)


if __name__ == "__main__":
    run({"first": first, "match": match, "second": second})
