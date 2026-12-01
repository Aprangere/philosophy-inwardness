# 06_annotate_passages.py: GPT-4o scores of the passages (05_gutenberg_passages.py), and cleaning of the passage files.
#   py pipeline/06_annotate_passages.py STEP      (run from the repository root; OPENAI_API_KEY in .env)
#
#   books-submit / -retrieve     every passage of ten books, with the author's name in the prompt (data/texts/book_convergence.csv)
#   pilot-submit / -retrieve     100 passages with no name, the author's name and another name (data/texts/pilot_passages.csv)
#   first-submit / -retrieve     up to 200 passages per author of the first round, without the name
#   second-submit / -retrieve    up to 200 passages per new author of the second round, without the name
#   assemble                     joins the two rounds, repairs four namesakes and flags passages (data/texts/passages.csv)
import re

import numpy as np
import pandas as pd

from common import DATA, OUT, out, parse_score, request, retrieve, run, submit

# ================================================================== prompts
# Without the author's name: every passage of data/texts/passages.csv
PROMPT_INWARDNESS = """You are an expert historian of philosophy.

Read the following passage and evaluate its author on inwardness - the degree to which moral and metaphysical authority is derived "from within" (e.g. reflexive awareness, first-person standpoint, authenticity, free choice, individual meaning-making - score = 7) versus "from without" (e.g. cosmic order, divine law, inherited traditions - score = 1).
Focus on what ultimately grounds authority, not the content discussed (e.g. if universal norms, social agreements or religiosity are given value and force through the rational choices, constitutive act, or personal commitment of subjects, score it "from within"). "From without" refers only to authority that holds independently of any subject's endorsement of it.

1: fully from without
2: from without
3: moderately from without
4: balanced
5: moderately from within
6: subject constitutive
7: self-created

Provide a concise justification (one or two sentences). On the final line, write exactly: SCORE = <integer 1-7> If the passage is too short or ambiguous to score, write: SCORE = NA

Passage:
{chunk_text}"""

PROMPT_AMBIGUITY = """You are an expert historian of philosophy.

Read the following passage and evaluate its author on ambiguity tolerance - the degree to which their moral, metaphysical, or epistemological frameworks tend toward immutable foundations (substances, eternal laws, first principles), unicity, black-and-white classifications, closed structures (score = 1) versus flexible foundations (relational, hybrid, situated frameworks), plurality, non-binary distinctions, open structures (score = 7).

1: Very Low
2: Low
3: Moderately Low
4: Neutral
5: Moderately High
6: High
7: Very High

Provide a concise justification (one or two sentences). On the final line, write exactly: SCORE = <integer 1-7> If the passage is too short or ambiguous to score, write: SCORE = NA

Passage:
{chunk_text}"""

# With a name: pilot (correct or wrong name) and the last five of the ten books
PROMPT_INWARDNESS_NAME = """You are an expert historian of philosophy.

Read the following passage by {name} and evaluate the author on inwardness - the degree to which moral and metaphysical authority is derived "from within" (e.g. reflexive awareness, first-person standpoint, authenticity, free choice, individual meaning-making - score = 7) versus "from without" (e.g. cosmic order, divine law, inherited traditions - score = 1).
Focus on what ultimately grounds authority, not the content discussed (e.g. if universal norms, social agreements or religiosity are given value and force through the rational choices, constitutive act, or personal commitment of subjects, score it "from within"). "From without" refers only to authority that holds independently of any subject's endorsement of it.

1: fully from without
2: from without
3: moderately from without
4: balanced
5: moderately from within
6: subject constitutive
7: self-created

Provide a concise justification (one or two sentences). On the final line, write exactly: SCORE = <integer 1-7> If the passage is too short or ambiguous to score, write: SCORE = NA

Passage:
{chunk_text}"""

PROMPT_AMBIGUITY_NAME = """You are an expert historian of philosophy.

Read the following passage by {name} and evaluate the author on ambiguity tolerance - the degree to which their moral, metaphysical, or epistemological frameworks tend toward immutable foundations (substances, eternal laws, first principles), unicity, black-and-white classifications, closed structures (score = 1) versus flexible foundations (relational, hybrid, situated frameworks), plurality, non-binary distinctions, open structures (score = 7).

1: Very Low
2: Low
3: Moderately Low
4: Neutral
5: Moderately High
6: High
7: Very High

Provide a concise justification (one or two sentences). On the final line, write exactly: SCORE = <integer 1-7> If the passage is too short or ambiguous to score, write: SCORE = NA

Passage:
{chunk_text}"""


def first_five_books(prompt):
    """The wording of the first five books differs by one character: a long dash in "1–7"."""
    return prompt.replace("<integer 1-7>", "<integer 1–7>")


MEASURES = ("inwardness", "ambiguity")


def first_round():
    return pd.read_csv(f"{OUT}/texts/first_round.csv").drop(columns="book_id", errors="ignore")      # from 05, step "first"


def add_answers(d, answers, key, score_column, text_column):
    """Adds the score and the full answer found under the custom id key(chunk_id)."""
    text = d.chunk_id.map(lambda c: answers.get(key(c)))
    d[score_column], d[text_column] = text.map(parse_score, na_action="ignore"), text


# ================================================================== every passage of ten books
# Five books drawn at random, then five more drawn among books of at least 200 passages by authors not used yet (seeds 42).
LATER_BOOKS = ["An Essay in Aid of a Grammar of Assent", "Essays in Experimental Logic", "The Works of Sir Thomas Browne, Volume 2",
               "The Apology of the Augsburg Confession", "The Republic of Plato"]


def book_samples():
    corpus = first_round()
    drawn = corpus.book_name.drop_duplicates().sample(5, random_state=42)
    for books in (drawn, LATER_BOOKS):
        d = corpus[corpus.book_name.isin(books)].copy()
        d["chunk_idx"] = d.groupby("book_name").cumcount()
        d = d.reset_index(drop=True)
        d["chunk_id"] = d.index
        yield d


def book_requests(part):
    d = list(book_samples())[part]
    prompts = (PROMPT_INWARDNESS_NAME, PROMPT_AMBIGUITY_NAME)
    if part == 0:
        prompts = tuple(map(first_five_books, prompts))
    return [request(f"{m}-{r.chunk_id}", p.format(name=r.name_en, chunk_text=r.chunk_text))
            for r in d.itertuples() for m, p in zip(MEASURES, prompts)]


def books_submit():
    submit("books_a", book_requests(0))
    submit("books_b", book_requests(1))


def books_retrieve():
    parts = []
    for name, d in zip(("books_a", "books_b"), book_samples()):
        answers = retrieve(name)
        for m in MEASURES:
            add_answers(d, answers, lambda c: f"{m}-{c}", f"{m}_score", f"gpt_justification_{m}")
        parts.append(d)
    pd.concat(parts, ignore_index=True).to_csv(out("texts/book_convergence.csv"), index=False)


# ================================================================== pilot on author names
def pilot_sample():
    """One passage per author, 100 authors (seed 42); "name_shuffled" gives each passage the name of another author."""
    corpus = first_round()
    one = corpus.sample(frac=1, random_state=42).drop_duplicates(subset="name_en")
    d = one.sample(100, random_state=42).reset_index(drop=True)
    d["chunk_id"] = d.index
    rng = np.random.default_rng(42)
    while True:                                                 # a permutation that leaves no passage its own name
        order = rng.permutation(len(d))
        if (order != np.arange(len(d))).all():
            break
    d["name_shuffled"] = d.name_en.to_numpy()[order]
    return d


def pilot_requests():
    requests = []
    for r in pilot_sample().itertuples():
        for condition, name in (("name", r.name_en), ("noname", None), ("shuffled", r.name_shuffled)):
            prompts = (PROMPT_INWARDNESS, PROMPT_AMBIGUITY) if name is None else (PROMPT_INWARDNESS_NAME, PROMPT_AMBIGUITY_NAME)
            requests += [request(f"{m}-4o-{condition}-{r.chunk_id}", p.format(name=name, chunk_text=r.chunk_text))
                         for m, p in zip(MEASURES, prompts)]
    return requests


def pilot_retrieve():
    answers, d = retrieve("pilot"), pilot_sample()
    for m in MEASURES:
        for condition in ("name", "noname", "shuffled"):
            add_answers(d, answers, lambda c: f"{m}-4o-{condition}-{c}", f"{m}_4o_{condition}", f"just_{m}_4o_{condition}")
    d.to_csv(out("texts/pilot_passages.csv"), index=False)


# ================================================================== up to 200 passages per author
def two_hundred(d, by):
    return d.groupby(by, group_keys=False)[d.columns].apply(
        lambda g: g.sample(n=min(200, len(g)), random_state=42)).reset_index(drop=True)


def first_sample():
    corpus = first_round()
    corpus = corpus[corpus.chunk_text.notna() & (corpus.chunk_text.str.strip() != "")]
    d = two_hundred(corpus, "name_en")
    d["chunk_id"] = d.index
    d["philosopher"] = d.name_en
    return d


def first_requests():
    return [request(f"{m}-{r.chunk_id}", p.format(chunk_text=r.chunk_text))
            for r in first_sample().itertuples() for m, p in zip(MEASURES, (PROMPT_INWARDNESS, PROMPT_AMBIGUITY))]


def first_retrieve():
    answers, d = retrieve("first"), first_sample()
    for m in MEASURES:
        add_answers(d, answers, lambda c: f"{m}-{c}", f"chunk_{m}_score", f"chunk_gpt_justification_{m}")
    d.to_csv(out("texts/first_scored.csv"), index=False)


def second_sample():
    """Authors of the second round who were not scored in the first (inwardness only)."""
    corpus = pd.read_csv(f"{OUT}/texts/second_round.csv").drop(columns="book_id", errors="ignore")
    matched = pd.read_csv(f"{OUT}/texts/gutenberg_matches.csv")
    corpus = corpus[corpus.gutenberg_id.isin(matched.gutenberg_id) & corpus.chunk_text.notna()
                    & (corpus.chunk_text.str.strip() != "")]
    done = fix_homonyms(pd.read_csv(f"{OUT}/texts/first_scored.csv", low_memory=False)).wikidata_id
    d = two_hundred(corpus[~corpus.wikidata_id.isin(done)], "wikidata_id")
    regions = pd.read_excel(f"{DATA}/names/annotations_raw.xlsx", usecols=["wikidata_id", "macro_region"])
    return d.merge(regions.drop_duplicates("wikidata_id"), on="wikidata_id", how="left").rename(columns={"title": "book_name"})


def second_requests():
    return [request(f"inwardness-{r.chunk_id}", PROMPT_INWARDNESS.format(chunk_text=r.chunk_text))
            for r in second_sample().itertuples()]


def second_retrieve():
    answers, d = retrieve("second"), second_sample()
    add_answers(d, answers, lambda c: f"inwardness-{c}", "chunk_inwardness_score", "chunk_gpt_justification_inwardness")
    d.to_csv(out("texts/second_scored.csv"), index=False)


# ================================================================== cleaning of the passage files
# The first round matched authors by name, which attached the books of four authors to a namesake of the database.
NAMESAKES = {"Q18531415": ("Q125249", 1877),     # William James (1842-1910)
             "Q54876668": ("Q189937", 1549),     # John Knox, the Reformer
             "Q8019243": ("Q336315", 1916)}      # William Temple, Archbishop (1881-1944)
NOT_IN_SAMPLE = {"Q115368142"}                   # Enrico Ferri: the criminologist is not in our sample


def fix_homonyms(d):
    d = d[~d.wikidata_id.isin(NOT_IN_SAMPLE)].copy()
    for wrong, (right, year) in NAMESAKES.items():
        d.loc[d.wikidata_id == wrong, "impact_year"] = year
        d.loc[d.wikidata_id == wrong, "wikidata_id"] = right
    return d


# Gutenberg files that list works instead of containing a text
NOT_A_TEXT = re.compile(r"index of the project gutenberg|quotes and images|table of contents", re.I)


def names_author(name, passage):
    """True when the author's surname (4 letters or more) appears in the passage."""
    if not isinstance(name, str) or not isinstance(passage, str):
        return False
    surname = name.split()[-1].strip(".,")
    return len(surname) >= 4 and bool(re.search(rf"\b({re.escape(surname)}|{re.escape(surname.upper())})\b", passage))


def add_flags(d):
    """Flags only: nothing is dropped here, the analyses filter."""
    d = d.copy()
    d["flag_nontext_title"] = d.book_name.astype(str).str.contains(NOT_A_TEXT)
    d["flag_author_in_passage"] = [names_author(n, t) for n, t in zip(d.name_en, d.chunk_text)]
    return d


def assemble():
    a = fix_homonyms(pd.read_csv(f"{OUT}/texts/first_scored.csv", low_memory=False)).assign(corpus="v5")
    b = pd.read_csv(f"{OUT}/texts/second_scored.csv", low_memory=False).assign(corpus="v6")      # v5, v6: first and second round
    a["chunk_id"] = a.chunk_id.astype(str)
    d = pd.concat([add_flags(a), add_flags(b)], ignore_index=True, sort=False)
    assert not d.duplicated(["wikidata_id", "chunk_id", "corpus"]).any()
    assert not set(a.wikidata_id) & set(b.wikidata_id)
    d.to_csv(out("texts/passages.csv"), index=False)
    print(d.wikidata_id.nunique(), "authors,", len(d), "passages")


if __name__ == "__main__":
    run({"books-submit": books_submit, "books-retrieve": books_retrieve,
         "pilot-submit": lambda: submit("pilot", pilot_requests()), "pilot-retrieve": pilot_retrieve,
         "first-submit": lambda: submit("first", first_requests()), "first-retrieve": first_retrieve,
         "second-submit": lambda: submit("second", second_requests()), "second-retrieve": second_retrieve,
         "assemble": assemble})
