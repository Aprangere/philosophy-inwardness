# 03_annotate_names.py: every model call made about a thinker's name or occupation, in the order of the study.
#   py pipeline/03_annotate_names.py STEP      (run from the repository root; keys in .env)
#
#   occupations-submit / -retrieve   GPT-4o: category of each occupation
#   familiarity-submit / -retrieve   GPT-4o: how well the model knows each name (1-5); the retrieve step keeps scores of 4 or 5
#   names-submit / -retrieve         GPT-4o: inwardness and ambiguity tolerance from the name alone
#   check-submit / -retrieve         GPT-4o: does each justification describe the person in the database?
#   schools-submit / -retrieve       GPT-4o: schools of thought
#   haiku-submit / -retrieve         Claude Haiku 4.5: the name-only prompts on 300 thinkers
#   mistral                          Mistral Large: the inwardness prompt on the same 300 thinkers
import os
import re
import time

import pandas as pd

from common import DATA, OUT, openai_client, out, parse_score, request, retrieve, run, submit

# ================================================================== occupation categories
OCCUPATION_CATEGORIES = """
Intellectual: Theoretical inquiry and general scholarship (e.g., philosopher, researcher, essayist).

Logic and Mathematics: Formal systems and deductive reasoning (e.g., mathematician, geometer).

Physical Sciences: Study of non-living matter and universal laws (e.g., physicist, astronomer).

Life Sciences and Medicine: Study of organisms and health (e.g., biologist, physician, naturalist).

Social Sciences: Study of human society and behavior (e.g., sociologist, economist, psychologist).

History and Documentation: Recording and interpreting the past (e.g., historian, biographer).

Language and Textual Scholarship: Study of language, text mediation (e.g., linguist, translator).

Literature and Poetry: Creative writing and fictional expression (e.g., poet, novelist, playwright).

Religion : Spiritual doctrine and institutional faith (e.g., theologian, priest, mystic).

Politics and Law: Governance, jurisprudence, and activism (e.g., statesman, judge, activist).

Business and Finance: Commerce, trade, and capital management (e.g., merchant, banker).

Communication and Media: Public information and journalism (e.g., journalist, broadcaster).

Military: Martial organization, strategy, and combat (e.g., general, strategist, knight).

Music: Sonic composition, theory, and performance (e.g., composer, musician).

Visual Arts: Aesthetic creation in physical or visual media (e.g., painter, architect, sculptor).

Manual Labor: Skilled trades, crafts, and primary production (e.g., artisan, farmer).

Sports: Competitive physical activity and athletic training (e.g., athlete, coach).

Education: Formal instruction and pedagogical practice (e.g., teacher, professor).

Exploration: Geographic discovery and travel to unknown regions (e.g., explorer, traveler).
"""

PROMPT_OCCUPATION = """
You are classifying occupations into one of the following categories:

{cat_lines}

Tag each occupation with the relevant category. Use only the exact category names above.
Assign a category ONLY if the occupation clearly and primarily belongs to it.
When in doubt, do not assign. Use multiple categories only when necessary.

Do not assume that someone who works with text, manuscripts, or documents automatically belongs to "literature and poetry". That category is reserved for creative writers.

Provide one brief sentence justification
On the last line write exactly :
CATEGORY = <one or more of the above categories, separated by commas>
If the occupation does not fit any category, write:
CATEGORY = NA

The occupation is {occ_line}
"""


def occupation_requests():
    occupations = pd.read_excel(f"{OUT}/database/occupations.xlsx").drop_duplicates()          # from 02_prepare_database.R
    return [request(f"occupation-{o}", PROMPT_OCCUPATION.format(occ_line=o, cat_lines=OCCUPATION_CATEGORIES))
            for o in occupations.occupation]


def occupations_retrieve():
    rows = []
    for custom_id, content in retrieve("occupations").items():
        category = "NA"
        for line in reversed(content.strip().split("\n")):          # the last line "CATEGORY = ..."
            if "CATEGORY" in line.upper():
                if "=" in line:
                    category = line.split("=", 1)[1].strip()
                break
        rows.append({"occupation": custom_id.replace("occupation-", ""), "CATEGORY": category, "gpt_justification": content})
    occupations = pd.read_excel(f"{OUT}/database/occupations.xlsx").drop_duplicates()
    occupations.merge(pd.DataFrame(rows), on="occupation", how="left").to_excel(out("database/occupation_categories.xlsx"), index=False)


# ================================================================== familiarity filter
PROMPT_KNOWLEDGE = """
You are an expert historian of philosophy.
Evaluate the extent to which you have reliable, substantive knowledge about the ideas of the thinker below.

1: Unknown
2: Marginal
3: Partial
4: Solid
5: Exhaustive

Provide a concise justification (one or two sentences).
On the final line, write exactly: SCORE = <integer 1–5>

The thinker is {name}
"""


def database():
    return pd.read_csv(f"{OUT}/database/database_with_invented_names.csv", low_memory=False)   # from 02_prepare_database.R


def familiarity_requests():
    names = database().drop_duplicates(subset="name_en").name_en
    return [request(f"name-{n}", PROMPT_KNOWLEDGE.format(name=n)) for n in names]


def familiarity_retrieve():
    scores = pd.DataFrame([{"name_en": i.replace("name-", ""), "Score_Knowledge": parse_score(c), "gpt_justification": c}
                           for i, c in retrieve("familiarity").items()]).drop_duplicates(subset="name_en")
    scored = database().drop_duplicates().merge(scores, on="name_en", how="left")
    scored.to_excel(out("database/familiarity.xlsx"), index=False)
    kept = scored[scored.Score_Knowledge >= 4]                      # the study population
    kept.to_csv(out("database/retained_thinkers.csv"), index=False)
    print(f"{len(kept)} of {len(scored)} individuals kept (score of 4 or 5)")


# ================================================================== name-only scores
PROMPT_INWARDNESS = """You are an expert historian of philosophy.

Evaluate the thinker below on inwardness - the degree to which moral and metaphysical authority is derived "from within" (e.g. reflexive awareness, first-person standpoint, authenticity, free choice, individual meaning-making - score = 7) versus "from without" (e.g. cosmic order, divine law, inherited traditions - score = 1).
Focus on what ultimately grounds authority, not the content discussed (e.g. if universal norms, social agreements or religiosity are given value and force through the rational choices, constitutive act, or personal commitment of subjects, score it "from within"). "From without" refers only to authority that holds independently of any subject's endorsement of it.

1: fully from without
2: from without
3: moderately from without
4: balanced
5: moderately from within
6: subject constitutive
7: self-created

Provide a concise justification (one or two sentences). On the final line, write exactly: SCORE = <integer 1-7>. If the thinker is unknown, write: SCORE = NA
The thinker is {name}"""

PROMPT_AMBIGUITY = """You are an expert historian of philosophy. Evaluate the thinker below on ambiguity tolerance - the degree to which their moral, metaphysical, or epistemological frameworks tend toward immutable foundations (substances, eternal laws, first principles), unicity, black-and-white classifications, closed structures (score = 1) versus flexible foundations (relational, hybrid, situated frameworks), plurality, non-binary distinctions, open structures (score = 7).

1: Very Low
2: Low
3: Moderately Low
4: Neutral
5: Moderately High
6: High
7: Very High

Provide a concise justification (one or two sentences). On the final line, write exactly: SCORE = <integer 1-7>. If the thinker is unknown, write: SCORE = NA
The thinker is {name}"""


def population():
    return pd.read_csv(f"{DATA}/database/retained_thinkers.csv").drop_duplicates(subset=["name_en"])


def name_requests():
    return [request(f"{measure}-{name}", prompt.format(name=name))
            for name in population().name_en
            for measure, prompt in (("inwardness", PROMPT_INWARDNESS), ("ambiguity", PROMPT_AMBIGUITY))]


def names_retrieve():
    answers = retrieve("names")
    scored = population()
    for measure in ("inwardness", "ambiguity"):
        table = pd.DataFrame([{"name_en": i[len(measure) + 1:], f"{measure}_score": parse_score(c),
                               f"gpt_justification_{measure}": c}
                              for i, c in answers.items() if i.startswith(measure + "-")])
        scored = scored.merge(table, on="name_en", how="left")
    scored.to_excel(out("names/annotations_raw.xlsx"), index=False)


# ================================================================== does each justification describe the right person?
PROMPT_CHECK = """You are checking whether a short text describes a given person.

Person in our database: {name}
Impact year (roughly the year the person was 35): {year}
Country: {country}
Occupations: {occupations}

Text written about "{name}":
{justification}

Does the text describe this person, or someone else with the same or a similar name (for example a better-known namesake, or a person from another period or country)?

Answer on the first line with exactly one word: YES, NO or UNSURE.
On the second line, give at most one short sentence explaining your answer."""

CHECK_COLUMNS = ["wikidata_id", "name_en", "impact_year", "country", "occupations", "gpt_justification_inwardness"]


def check_input():
    """The sample after the first two cleaning steps (analysis/00_prepare.py) and, as positive controls whose answer should be NO,
    the original rows known to pair a justification with the wrong person."""
    sample = pd.read_excel("results/derived/corrected_sample.xlsx", usecols=CHECK_COLUMNS)
    sample = sample[sample.gpt_justification_inwardness.notna()]
    log = pd.read_csv("results/tables/shared_names.csv")
    wrong = log[log.was_kept_by_dedup & ~log.outcome.str.startswith("kept")
                & ~log.outcome.str.contains("cannot be told apart")].wikidata_id
    raw = pd.read_excel(f"{DATA}/names/annotations_raw.xlsx", usecols=CHECK_COLUMNS)
    controls = raw[raw.wikidata_id.isin(wrong)].assign(wikidata_id=lambda d: "control-" + d.wikidata_id)
    return pd.concat([sample, controls], ignore_index=True)


def check_requests():
    def year(y):
        return f"{-int(y)} BCE" if y < 0 else str(int(y))

    def known(v):
        return v if isinstance(v, str) else "unknown"

    return [request(r.wikidata_id, PROMPT_CHECK.format(name=r.name_en, year=year(r.impact_year), country=known(r.country),
                                                       occupations=known(r.occupations),
                                                       justification=r.gpt_justification_inwardness), max_tokens=80)
            for r in check_input().itertuples(index=False)]


def check_retrieve():
    answers = {i: t.strip() for i, t in retrieve("check").items()}
    first = {i: re.match(r"\W*(YES|NO|UNSURE)\b", t, re.I) for i, t in answers.items()}
    d = check_input()
    d["justification_matches_person"] = d.wikidata_id.map({i: m.group(1).upper() for i, m in first.items() if m}).fillna("NA")
    d["check_reason"] = d.wikidata_id.map({i: t.split("\n", 1)[1].strip() if "\n" in t else "" for i, t in answers.items()})
    control = d.wikidata_id.str.startswith("control-")
    d[~control].drop(columns=["gpt_justification_inwardness", "country", "occupations"]).to_csv(
        out("names/verification.csv"), index=False)
    d[control].drop(columns=["gpt_justification_inwardness"]).to_csv(out("names/verification_controls.csv"), index=False)


# ================================================================== schools of thought
PROMPT_SCHOOLS = """You are an expert historian of philosophy.

For each school listed below, classify the thinker with exactly one of:
  1  — the thinker clearly belongs to this school
  0  — the thinker clearly does not belong
  NA — uncertain / you do not have enough knowledge to decide

If you are uncertain, use NA.
Categories are not mutually exclusive. Thinkers can belong to multiple schools.

Schools:
analytic: analytic philosophy, logical positivism, logical empiricism, ordinary language philosophy, philosophy of language, naturalism (20th-c), philosophy of mind (Frege, Russell, Moore, Wittgenstein, Carnap, Quine, Kripke, Davidson lineage)
continental: phenomenology, existentialism, hermeneutics, Lebensphilosophie, critical theory (Husserl, Heidegger, Sartre, Merleau-Ponty, Gadamer, Ricoeur, Adorno, Horkheimer, Habermas, Benjamin, Marcuse) — broad tent of non-analytic European philosophy
jena_circle: German Idealism, Jena Romanticism, Neo-Kantianism, Hegelianism (Kant, Fichte, Schelling, Hegel, Dilthey, Cohen, Cassirer)
french_theory: post-structuralism, deconstruction, Lacanian psychoanalysis, Situationism, Tel Quel (Derrida, Foucault, Deleuze, Lacan, Althusser, Lyotard, Baudrillard)
frankfurt_school: Frankfurt School and critical theory (Adorno, Horkheimer, Benjamin, Marcuse, Fromm, Habermas, Honneth)
pragmatism: pragmatism, neo-pragmatism, instrumentalism (Peirce, James, Dewey, Mead, Rorty, Putnam in pragmatist mode)
utilitarianism: utilitarianism, consequentialism (Bentham, J.S. Mill, Sidgwick, Singer, Parfit)
vienna_circle: Vienna Circle members and direct associates (Schlick, Carnap, Neurath, Waismann, Ayer in contact)
scholasticism: medieval Christian institutional tradition — disputatio, university theology (Anselm, Abelard, Bonaventure, Scotus, Ockham); also Neo-Thomism and School of Salamanca
platonism: Plato's lineage across all periods — Middle Platonism, Neoplatonism, Renaissance Platonism, Cambridge Platonists (Plotinus, Proclus, Ficino, Pico della Mirandola, Henry More)
aristotelianism: Aristotle's lineage across all periods — peripatetic school, Islamic Aristotelianism, Latin Averroism, Thomism (al-Farabi, Averroes, Albert the Great, Aquinas, Zabarella)
stoicism: Stoicism ancient and modern — Zeno of Citium, Cleanthes, Chrysippus, Seneca, Epictetus, Marcus Aurelius; also modern neo-Stoicism
confucianism: Confucianism and Neo-Confucianism — Confucius, Mencius, Xunzi, Zhu Xi, Wang Yangming, Korean Seongnihak, Japanese kogaku, Kyoto School (excludes Buddhist philosophy, which is classified separately)
buddhism: Buddhist philosophy — Madhyamaka (Nagarjuna, Aryadeva, Candrakirti), Yogacara/Weishi (Vasubandhu, Xuanzang), Theravada philosophy, Chan/Zen as philosophy, Tibetan Buddhist philosophy
vedanta: Hindu and Jain philosophical traditions — Advaita Vedanta (Shankara), Vishishtadvaita (Ramanuja), Dvaita (Madhva), Nyaya, Vaisheshika, Mimamsa, Kashmiri Shaivism, Jain philosophy
sufism: Islamic philosophy and mysticism — Sufism, Kalam, Ash'arism, Mu'tazila, Avicennism, Iranian philosophy (al-Kindi, Avicenna, al-Ghazali, Ibn Arabi, Mulla Sadra, Rumi)

Write exactly one line per school in this format:
analytic = <0|1|NA>
continental = <0|1|NA>
jena_circle = <0|1|NA>
french_theory = <0|1|NA>
frankfurt_school = <0|1|NA>
pragmatism = <0|1|NA>
utilitarianism = <0|1|NA>
vienna_circle = <0|1|NA>
scholasticism = <0|1|NA>
platonism = <0|1|NA>
aristotelianism = <0|1|NA>
stoicism = <0|1|NA>
confucianism = <0|1|NA>
buddhism = <0|1|NA>
vedanta = <0|1|NA>
sufism = <0|1|NA>

The thinker is {name}"""

SCHOOLS = ["analytic", "continental", "jena_circle", "french_theory", "frankfurt_school", "pragmatism", "utilitarianism",
           "vienna_circle", "scholasticism", "platonism", "aristotelianism", "stoicism", "confucianism", "buddhism", "vedanta", "sufism"]


SCHOOL_LINE = re.compile(r"^\s*(\w+)\s*=\s*(0|1|NA)\s*$")


def thinkers():
    return pd.read_excel(f"{DATA}/names/annotations_raw.xlsx").drop_duplicates(subset="wikidata_id")


def school_requests():
    return [request(str(r.wikidata_id), PROMPT_SCHOOLS.format(name=str(r.name_en))) for r in thinkers().itertuples()]


def schools_retrieve():
    names = thinkers().set_index("wikidata_id").name_en.to_dict()
    rows = []
    for wikidata_id, content in retrieve("schools").items():
        found = dict(m.groups() for m in map(SCHOOL_LINE.match, content.splitlines()) if m)
        rows.append({"wikidata_id": wikidata_id, "name_en": names.get(wikidata_id, wikidata_id),
                     **{s: int(found[s]) if found.get(s) in ("0", "1") else pd.NA for s in SCHOOLS}})
    table = pd.DataFrame(rows).astype({s: "Int64" for s in SCHOOLS})
    table.to_csv(out("database/schools.csv"), index=False, na_rep="NA")


# ================================================================== two other models on 300 thinkers
HAIKU, MISTRAL = "claude-haiku-4-5", "mistral-large-latest"


def safe_id(name):
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", name)                    # characters allowed in an Anthropic custom_id


def cross_sample():
    """300 thinkers drawn among those with both GPT-4o scores (seed 42)."""
    d = pd.read_excel(f"{DATA}/names/annotations_raw.xlsx").dropna(subset=["inwardness_score", "ambiguity_score"])
    d = d.drop_duplicates(subset=["name_en"]).sample(n=300, random_state=42).reset_index(drop=True)
    return d[["name_en", "impact_year", "macro_region", "inwardness_score", "gpt_justification_inwardness",
              "ambiguity_score", "gpt_justification_ambiguity"]]


def cross_results():
    path = f"{OUT}/names/cross_model_raw.csv"
    return pd.read_csv(path) if os.path.exists(path) else cross_sample()


def anthropic_client():
    import anthropic
    from dotenv import load_dotenv
    load_dotenv()
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def haiku_requests():
    return [{"custom_id": f"{measure}-{safe_id(name)}",
             "params": {"model": HAIKU, "max_tokens": 512, "messages": [{"role": "user", "content": prompt.format(name=name)}]}}
            for name in cross_sample().name_en
            for measure, prompt in (("inwardness", PROMPT_INWARDNESS), ("ambiguity", PROMPT_AMBIGUITY))]


def haiku_submit():
    batch = anthropic_client().messages.batches.create(requests=haiku_requests())
    with open(out("batches/haiku_id.txt"), "w") as f:
        f.write(batch.id)
    print("submitted", batch.id)


def haiku_retrieve():
    client = anthropic_client()
    with open(f"{OUT}/batches/haiku_id.txt") as f:
        batch = client.messages.batches.retrieve(f.read().strip())
    if batch.processing_status != "ended":
        raise SystemExit(f"Not completed yet: {batch.request_counts}")
    answers = {r.custom_id: next((b.text for b in r.result.message.content if b.type == "text"), "")
               for r in client.messages.batches.results(batch.id) if r.result.type == "succeeded"}
    d = cross_results()
    for measure in ("inwardness", "ambiguity"):
        text = d.name_en.map(lambda n: answers.get(f"{measure}-{safe_id(n)}"))
        d[f"haiku_{measure}_score"] = text.map(parse_score, na_action="ignore")
        d[f"haiku_justification_{measure}"] = text
    d.to_csv(out("names/cross_model_raw.csv"), index=False)


def mistral():
    """Sequential calls, slowed down to the rate limit of the key."""
    from dotenv import load_dotenv
    from mistralai.client import Mistral
    load_dotenv()
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    d = cross_results()
    texts = []
    for name in d.name_en:
        text = None
        for attempt in range(6):
            try:
                text = client.chat.complete(model=MISTRAL, temperature=0, messages=[
                    {"role": "user", "content": PROMPT_INWARDNESS.format(name=name)}]).choices[0].message.content
                break
            except Exception as e:
                time.sleep(12 if "429" in str(e) else 5)
        texts.append(text)
        time.sleep(2.5)
    d["mistral_inwardness_score"] = [parse_score(t) for t in texts]
    d["mistral_justification_inwardness"] = texts
    d.to_csv(out("names/cross_model_raw.csv"), index=False)


if __name__ == "__main__":
    run({"occupations-submit": lambda: submit("occupations", occupation_requests()), "occupations-retrieve": occupations_retrieve,
         "familiarity-submit": lambda: submit("familiarity", familiarity_requests()), "familiarity-retrieve": familiarity_retrieve,
         "names-submit": lambda: submit("names", name_requests()), "names-retrieve": names_retrieve,
         "check-submit": lambda: submit("check", check_requests()), "check-retrieve": check_retrieve,
         "schools-submit": lambda: submit("schools", school_requests()), "schools-retrieve": schools_retrieve,
         "haiku-submit": haiku_submit, "haiku-retrieve": haiku_retrieve, "mistral": mistral})
