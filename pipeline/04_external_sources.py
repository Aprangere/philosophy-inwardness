# 04_external_sources.py: information from outside the models.
#   py pipeline/04_external_sources.py STEP      (run from the repository root)
#
#   sitelinks        number of Wikipedia language editions of each individual (Wikidata, about 5 minutes)
#   encyclopaedias   individuals with an entry in one of five philosophy encyclopaedias (Wikidata, about 1 minute)
#   taylor-ocr       text of Taylor's Sources of the Self from a scan of the book (not distributed; needs Tesseract)
#   taylor-tag       thinkers named in the index of the book
#   portraits        one portrait per thinker of Figure 3 (Wikipedia)
import io
import json
import os
import re
import shutil
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import defaultdict

import pandas as pd
import requests

from common import DATA, OUT, SPARQL_HEADERS, out, run


# ================================================================== Wikidata
def sparql(query):
    for attempt in range(6):
        try:
            r = requests.post("https://query.wikidata.org/sparql", data={"query": query}, headers=SPARQL_HEADERS, timeout=120)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("retry-after", 10)) + 2)
                continue
            r.raise_for_status()
            return r.json()["results"]["bindings"]
        except Exception as e:
            print("retry", repr(e)[:100], flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit("Wikidata query failed")


def item_id(binding):
    return binding["item"]["value"].rsplit("/", 1)[-1]


def sitelinks():
    ids = pd.read_excel(f"{DATA}/database/familiarity.xlsx", usecols=["wikidata_id"]).wikidata_id.dropna().astype(str).unique()
    ids = [i for i in ids if i.startswith("Q") and i[1:].isdigit()]
    found = {}
    for k in range(0, len(ids), 500):
        values = " ".join("wd:" + i for i in ids[k:k + 500])
        for b in sparql(f"SELECT ?item ?sl WHERE {{ VALUES ?item {{ {values} }} ?item wikibase:sitelinks ?sl . }}"):
            found[item_id(b)] = int(b["sl"]["value"])
        time.sleep(1)
    table = pd.DataFrame({"wikidata_id": ids})
    table["sitelinks"] = table.wikidata_id.map(found).fillna(0).astype(int)      # 0: no sitelink or item not found
    table.to_csv(out("database/sitelinks.csv"), index=False)


# Stanford Encyclopedia, Internet Encyclopedia, Encyclopedias of Renaissance and of Medieval Philosophy, Islamic Philosophy
ENCYCLOPAEDIAS = {"SEP (Stanford)": "P3123", "IEP (Internet)": "P5088", "Renaissance": "P9563", "Medieval": "P10782",
                  "Islamic": "P13254"}


def encyclopaedias():
    rows = []
    for name, prop in ENCYCLOPAEDIAS.items():
        rows += [(item_id(b), name) for b in sparql(f"SELECT DISTINCT ?item WHERE {{ ?item wdt:{prop} ?id . }}")]
        time.sleep(2)
    pd.DataFrame(rows, columns=["wikidata_id", "reference_work"]).drop_duplicates().to_csv(
        out("database/encyclopaedia_entries.csv"), index=False)


# ================================================================== Taylor, Sources of the Self
BOOK = "docs/references/pdf/Taylor - 2000 - Sources of the self the making of the modern identity.pdf"       # copyrighted
INDEX = f"{OUT}/names/taylor_index_raw.txt"           # pages 610-616 (the book's index), copied from the OCR text


def taylor_ocr():
    import fitz
    import pytesseract
    from PIL import Image
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    with open(out("names/taylor_ocr_text.txt"), "w", encoding="utf-8") as f:
        for i, page in enumerate(fitz.open(BOOK)):
            image = Image.open(io.BytesIO(page.get_pixmap(dpi=200).tobytes("png")))
            f.write(f"\n===PAGE {i + 1}===\n" + pytesseract.image_to_string(image))


def clean_token(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"[^A-Za-z'\- ]", "", s).strip().lower()


def firstname_matches(given, index_firstname):
    """Same surname: a full first name must share its stem with one of the index; with initials only, the initials must agree."""
    index_words = index_firstname.split()
    full = [t for t in given if len(t) > 1]
    if full:
        return any(len(w) > 1 and (w.startswith(g) or g.startswith(w)) for g in full for w in index_words)
    a, b = [t[0] for t in given], [w[0] for w in index_words]
    n = min(len(a), len(b))
    return n > 0 and a[:n] == b[:n]


def taylor_tag():
    with open(INDEX, encoding="utf-8") as f:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", f.read()) if b.strip()][1:]      # without the heading "INDEX"
    name_like = re.compile(r"^[A-Za-z.'’\- ]+$")
    index = defaultdict(list)                                                              # surname -> first names (or None)
    for block in blocks:
        parts = " ".join(block.split("\n")).split(",", 2)
        headword = parts[0].strip()
        if not headword or not name_like.match(headword.replace(".", "")):
            continue
        first = parts[1].strip() if len(parts) > 1 else ""
        first = clean_token(first) if first and name_like.match(first) else None
        index[clean_token(headword)].append(first)

    d = pd.read_csv(f"{DATA}/database/retained_thinkers.csv").drop_duplicates(subset=["name_en"])
    named = set()
    for name in d.name_en:
        tokens = [t for t in (clean_token(t) for t in re.sub(r"\(.*?\)", "", str(name)).split()) if t]
        while tokens and tokens[-1].replace(".", "") in {"jr", "sr", "ii", "iii", "iv"}:
            tokens = tokens[:-1]
        if tokens and any(first is None or firstname_matches(tokens[:-1], first) for first in index.get(tokens[-1], [])):
            named.add(name)
    named -= {"Jan von Plato"}                                       # a contemporary logician, matched through "Plato"
    d.assign(in_sources_of_self=d.name_en.isin(named).astype(int))[["name_en", "in_sources_of_self"]].to_csv(
        out("names/sources_of_self_tag.csv"), index=False)
    print(len(named), "thinkers named in the index")


# ================================================================== portraits
PAGES = {"Montaigne": "Michel_de_Montaigne", "Descartes": "René_Descartes", "Rousseau": "Jean-Jacques_Rousseau",
         "Kant": "Immanuel_Kant", "Stirner": "Max_Stirner", "Emerson": "Ralph_Waldo_Emerson", "Kierkegaard": "Søren_Kierkegaard",
         "Thoreau": "Henry_David_Thoreau", "Nietzsche": "Friedrich_Nietzsche", "William James": "William_James",
         "J. S. Mill": "John_Stuart_Mill", "Schopenhauer": "Arthur_Schopenhauer", "Tolstoy": "Leo_Tolstoy", "Bergson": "Henri_Bergson",
         "Wilde": "Oscar_Wilde", "Plato": "Plato", "Aristotle": "Aristotle", "Cicero": "Cicero", "Lucretius": "Lucretius",
         "Plotinus": "Plotinus", "Augustine": "Augustine_of_Hippo", "Calvin": "John_Calvin", "Aquinas": "Thomas_Aquinas",
         "Burke": "Edmund_Burke", "Confucius": "Confucius", "Maimonides": "Maimonides", "Dante": "Dante_Alighieri",
         "Boethius": "Boethius", "Hobbes": "Thomas_Hobbes", "Bunyan": "John_Bunyan", "Laozi": "Laozi",
         "Fichte": "Johann_Gottlieb_Fichte", "Sartre": "Jean-Paul_Sartre"}


def portraits():
    """The distributed portraits of Laozi, Boethius, Tolstoy and Lucretius were replaced by hand with the lead images of other
    Wikipedias (data/portraits/portraits_overrides.csv)."""
    agent = {"User-Agent": "philosophy-inwardness-figures/1.0 (academic figure preparation)"}

    def fetch(url, timeout):
        return urllib.request.urlopen(urllib.request.Request(url, headers=agent), timeout=timeout)

    rows = []
    for name, page in PAGES.items():
        path = out(f"portraits/{name.lower().replace(' ', '_').replace('.', '')}.jpg")
        image = None
        try:
            summary = json.load(fetch("https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(page), 20))
            image = (summary.get("thumbnail") or {}).get("source")
            if image and not os.path.exists(path):
                content = fetch(image, 30).read()
                with open(path, "wb") as f:
                    f.write(content)
                time.sleep(1.5)
        except Exception as e:
            print(name, e)
        rows.append(dict(name=name, page=page, image_url=image, file=path if image else None))
    pd.DataFrame(rows).to_csv(out("portraits/portraits_index.csv"), index=False)


if __name__ == "__main__":
    run({"sitelinks": sitelinks, "encyclopaedias": encyclopaedias, "taylor-ocr": taylor_ocr, "taylor-tag": taylor_tag,
         "portraits": portraits})
