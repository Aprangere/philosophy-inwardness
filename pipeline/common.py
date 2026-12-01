# common.py: helpers shared by the scripts of this folder (OpenAI Batch API, Project Gutenberg texts).
# Inputs are read from data/; outputs go to rebuild/.
import json
import os
import re
import sys

DATA = "data"
OUT = "rebuild"
USER_AGENT = "PhilosophyResearchBot/1.0 (Academic Research)"
SPARQL_HEADERS = {"User-Agent": "inward-turn-research/1.0 (academic research on the history of philosophy; low-volume)",
                  "Accept": "application/sparql-results+json"}


def out(path):
    """rebuild/<path>, creating the folder."""
    full = f"{OUT}/{path}"
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full


def run(steps):
    """Command line of a pipeline script: py pipeline/NN_name.py STEP (run from the repository root)."""
    if len(sys.argv) < 2 or sys.argv[1] not in steps:
        sys.exit(f"Usage: py {sys.argv[0]} STEP\nSteps: " + ", ".join(steps))
    steps[sys.argv[1]]()


# ------------------------------------------------------------------ OpenAI Batch API
def request(custom_id, prompt, **settings):
    """One GPT-4o request at temperature 0."""
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}], "temperature": 0, **settings}
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}


def openai_client():
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv()
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def submit(name, requests):
    """Writes the requests to rebuild/batches/ in files of at most 50,000 and submits one batch per file.
    The batch ids are saved; a second call with the same name is refused, so that nothing is paid twice."""
    ids_file = out(f"batches/{name}_ids.json")
    if os.path.exists(ids_file):
        sys.exit(f"{ids_file} exists: already submitted.")
    client, ids = openai_client(), []
    for k in range(0, len(requests), 50_000):
        path = out(f"batches/{name}_{k // 50_000 + 1}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in requests[k:k + 50_000])
        upload = client.files.create(file=open(path, "rb"), purpose="batch")
        ids.append(client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h").id)
        print("submitted", ids[-1])
    with open(ids_file, "w") as f:
        json.dump(ids, f, indent=2)


def retrieve(name):
    """{custom_id: answer text} of the successful requests; stops while a batch is still running."""
    client = openai_client()
    with open(f"{OUT}/batches/{name}_ids.json") as f:
        jobs = [client.batches.retrieve(i) for i in json.load(f)]
    for job in jobs:
        print(job.id, job.status, job.request_counts)
    if any(job.status != "completed" for job in jobs):
        sys.exit("Not completed yet.")
    answers = {}
    for job in jobs:
        for line in client.files.content(job.output_file_id).text.strip().split("\n"):
            r = json.loads(line)
            if r["response"]["status_code"] == 200:
                answers[r["custom_id"]] = r["response"]["body"]["choices"][0]["message"]["content"]
    return answers


def parse_score(text):
    """The integer of the final line "SCORE = <n>", None for NA or no score."""
    m = re.search(r"SCORE\s*=\s*(\d+|NA)", text or "")
    return int(m.group(1)) if m and m.group(1) != "NA" else None


# ------------------------------------------------------------------ Project Gutenberg texts
def download_text(session, gid):
    """Plain text of a book, or None."""
    import requests
    for url in (f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
                f"https://www.gutenberg.org/files/{gid}/{gid}.txt"):
        try:
            r = session.get(url, timeout=(15, 180))
            if r.status_code == 200:
                return r.content.decode(r.encoding or "utf-8", errors="replace")
        except requests.RequestException:
            continue
    return None


def gutenberg_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=6, backoff_factor=4, status_forcelist=[429, 500, 502, 503, 504],
                                                      respect_retry_after_header=True)))
    return s


def strip_boilerplate(text, markers="E(?:BOOK|TEXT)"):
    """The text between the Project Gutenberg START and END markers."""
    start = re.search(rf"\*{{3}}\s*START OF (?:THE|THIS) PROJECT GUTENBERG {markers}[^\*]*\*{{3}}", text, re.I)
    end = re.search(rf"\*{{3}}\s*END OF (?:THE|THIS) PROJECT GUTENBERG {markers}[^\*]*\*{{3}}", text, re.I)
    return text[start.end() if start else 0: end.start() if end else len(text)].strip()


def passages(text, size=1500):
    """Passages of about 1,500 characters (250-300 words), cut between words."""
    chunks, current, length = [], [], 0
    for word in text.split():
        current.append(word)
        length += len(word) + 1
        if length >= size:
            chunks.append(" ".join(current))
            current, length = [], 0
    if current:
        chunks.append(" ".join(current))
    return chunks


def birth_year(author):
    """Birth year in a catalogue author string, "Kant, Immanuel, 1724-1804" -> 1724; years BCE are negative."""
    if not isinstance(author, str):
        return None
    bce = re.search(r",\s*(\d{1,4})\??\s+BCE?-", author, re.IGNORECASE)
    if bce:
        return -int(bce.group(1))
    m = re.search(r",\s*(\d{1,4})\??-", author)
    return int(m.group(1)) if m else None
