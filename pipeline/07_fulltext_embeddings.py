# 07_fulltext_embeddings.py: Study 1, every passage of the philosophy books of Project Gutenberg and their embeddings.
#   py pipeline/07_fulltext_embeddings.py STEP      (run from the repository root)
#
#   download       English and French philosophy books, cut into passages
#   clean          removes books without a philosophy subject and passages of Gutenberg boilerplate
#   embed-openai   text-embedding-3-large (paid API, OPENAI_API_KEY in .env)
#   embed-bge      BAAI/bge-m3 on a local GPU
import io
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from common import DATA, USER_AGENT, birth_year, download_text, gutenberg_session, openai_client, out, passages, run, strip_boilerplate

# the two files: authors born after 1500 or without a birth year, then authors born up to 1500
PARTS = {"philosophy_fulltext": lambda year: year is None or year > 1500,
         "philosophy_fulltext_pre1500": lambda year: year is not None and year <= 1500}
# whole words in the catalogue's subjects and bookshelves
KEYWORDS = ["philosophy", "ethics", "metaphysics", "logic", "moral", "epistemology", "ontology", "aesthetics",
            "philosophie", "éthique", "métaphysique", "logique", "morale", "esthétique"]
KEYWORD_PATTERNS = [re.compile(r"\b" + re.escape(k) + r"\b", re.IGNORECASE) for k in KEYWORDS]


def catalog():
    path = out("texts/fulltext/pg_catalog.csv")
    if not os.path.exists(path):
        r = requests.get("https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv", headers={"User-Agent": USER_AGENT},
                         timeout=(30, 180))
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    return pd.read_csv(path, dtype=str)


def philosophy(c):
    words = c.Subjects.fillna("").str.lower() + " " + c.Bookshelves.fillna("").str.lower()
    return words.apply(lambda s: any(p.search(s) for p in KEYWORD_PATTERNS))


def download():
    c = catalog()
    c = c[(c.Type.str.strip() == "Text") & c.Language.str.strip().isin(["en", "fr"]) & philosophy(c)]
    session = gutenberg_session()
    for part, wanted in PARTS.items():
        path = out(f"texts/fulltext/{part}.csv")
        done = set(pd.read_csv(path, usecols=["gutenberg_id"]).gutenberg_id) if os.path.exists(path) else set()
        for _, book in c.sort_values("Language").iterrows():
            gid, author = int(book["Text#"]), str(book.Authors).split(";")[0].strip()
            year = birth_year(author)
            if gid in done or not wanted(year):
                continue
            text = download_text(session, gid)
            if text:
                rows = [{"gutenberg_id": gid, "title": re.sub(r"[\r\n]+", " ", str(book.Title)).strip(), "author": author,
                         "lang": book.Language.strip(), "subjects": str(book.Subjects), "birth_year": year,
                         "century": None if year is None else year // 100 * 100, "chunk_id": f"{gid}_{i}", "chunk_position": i,
                         "chunk_text": chunk, "word_count": len(chunk.split())}
                        for i, chunk in enumerate(passages(strip_boilerplate(text))) if len(chunk.split()) > 20]
                if rows:
                    new = not os.path.exists(path)
                    pd.DataFrame(rows).to_csv(path, mode="a", header=new, index=False, encoding="utf-8-sig" if new else "utf-8")
                    print(gid, len(rows), flush=True)
            time.sleep(1.5)


BOILERPLATE = re.compile(r"project gutenberg|transcribers?'?\s*note|end of (?:the |this )?project|start of (?:the |this )?project"
                         r"|small print|produced by\s+[A-Z]|this e[\-]?(?:text|book) was prepared|gutenberg literary archive",
                         re.IGNORECASE)


def clean_corpus(d, c):
    """The passages of books that pass the keyword filter, without those that contain Gutenberg boilerplate."""
    valid = set(c.loc[philosophy(c), "Text#"].dropna().str.strip())
    d = d[d.gutenberg_id.astype(str).str.strip().isin(valid)]
    return d[~d.chunk_text.map(lambda t: bool(BOILERPLATE.search(str(t))))]


def clean():
    for part in PARTS:
        d = pd.read_csv(out(f"texts/fulltext/{part}.csv"), dtype=str)
        kept = clean_corpus(d, catalog())
        kept.to_csv(out(f"texts/fulltext/{part}_clean.csv"), index=False, encoding="utf-8-sig")
        print(part, len(d), "->", len(kept), "passages")


# ================================================================== embeddings
SHARD = 10_000
FILES = [f"{DATA}/texts/fulltext/{part}_clean.csv" for part in PARTS]


def anchors():
    """The anchor sentences of the pre-registration of Study 1: pairs D0, P0 and M1-M9."""
    table = pd.read_csv(f"{DATA}/embeddings/openai/anchors.csv")
    assert list(table.id) == ["D0", "P0"] + [f"M{i}" for i in range(1, 10)]
    return table


def shards():
    """The English passages in the order of the files, in blocks of 10,000: (chunk ids, texts)."""
    ids, texts = [], []
    for path in FILES:
        for block in pd.read_csv(path, usecols=["lang", "chunk_id", "chunk_text"], chunksize=50_000):
            block = block[block.lang == "en"]
            ids += block.chunk_id.tolist()
            texts += block.chunk_text.fillna("").tolist()
            while len(ids) >= SHARD:
                yield ids[:SHARD], texts[:SHARD]
                ids, texts = ids[SHARD:], texts[SHARD:]
    if ids:
        yield ids, texts


def embed_all(model, embed):
    """Anchors and passages (cut at 12,000 characters), one file per block; blocks already on disk are skipped."""
    folder = out(f"embeddings/{model}/anchors.csv").rsplit("/", 1)[0]
    table = anchors()
    if not os.path.exists(f"{folder}/anchors_outward.npy"):
        table.to_csv(f"{folder}/anchors.csv", index=False)
        for side in ("inward", "outward"):
            np.save(f"{folder}/anchors_{side}.npy", embed(list(table[side]))[0])
    for k, (_, texts) in enumerate(shards()):
        path = f"{folder}/shard_{k:04d}.npy"
        if os.path.exists(path):
            continue
        vectors, tokens = embed([t[:12000] for t in texts])
        np.save(path, vectors.astype(np.float16))
        if tokens:
            with open(f"{folder}/tokens.csv", "a") as f:
                f.write(f"{k},{len(texts)},{tokens}\n")
        print("block", k, flush=True)


def embed_openai():
    client = openai_client().with_options(max_retries=0)

    def one(batch):
        for attempt in range(10):
            try:
                r = client.embeddings.create(model="text-embedding-3-large", input=batch)
                return np.array([d.embedding for d in r.data], dtype=np.float32), r.usage.total_tokens
            except Exception as e:
                print("retry", attempt, type(e).__name__, str(e)[:100], flush=True)
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError("embedding failed")

    def embed(texts):
        with ThreadPoolExecutor(6) as pool:
            parts = list(pool.map(one, [texts[i:i + 128] for i in range(0, len(texts), 128)]))
        return np.vstack([v for v, _ in parts]), sum(t for _, t in parts)

    embed_all("openai", embed)


def embed_bge():
    import torch
    from sentence_transformers import SentenceTransformer
    assert torch.cuda.is_available(), "CUDA not available"
    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    model.half()
    model.max_seq_length = 512

    def embed(texts):
        order = np.argsort([len(t) for t in texts])                  # similar lengths per batch, order restored afterwards
        vectors = np.zeros((len(texts), 1024), np.float32)
        vectors[order] = model.encode([texts[i] for i in order], batch_size=64, normalize_embeddings=True,
                                      show_progress_bar=False, convert_to_numpy=True)
        return vectors, 0

    embed_all("bge", embed)


if __name__ == "__main__":
    run({"download": download, "clean": clean, "embed-openai": embed_openai, "embed-bge": embed_bge})
