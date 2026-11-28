"""Download an immutable upstream snapshot and preserve exact passage IDs."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REVISION = "e0970de1b1207c2a9506adf238e6e1a22037e38a"
BASE = f"https://raw.githubusercontent.com/IBM/mt-rag-benchmark/{REVISION}/"
FILES = {
    "conversations.json": (
        "mtrag-human/conversations/conversations.json",
        "1a30baf5e025b4915e87556c64de37d7fe96e98f9f4ea9f3cf9322199e538f89",
    ),
    "cloud.jsonl.zip": (
        "corpora/passage_level/cloud.jsonl.zip",
        "a0c5427013c65556aeddfdc246dd6068f3a7fad08ce6ae7adddaa9e87aae246d",
    ),
    "queries.jsonl": (
        "mtrag-human/retrieval_tasks/cloud/cloud_rewrite.jsonl",
        "f999821b4179bd900a8c06fcf849a895f2a1eb56adb6ae10b5bc95bb468c6a4c",
    ),
    "lastturn.jsonl": (
        "mtrag-human/retrieval_tasks/cloud/cloud_lastturn.jsonl",
        "85851a3d24fd09d07b6817ad023604f42ed3313af34dc95431c039890ddda1cb",
    ),
    "qrels.tsv": (
        "mtrag-human/retrieval_tasks/cloud/qrels/dev.tsv",
        "925635635bf0e60b20d8ea0b18160cff878897acf8e0bf54e7096cc0ade8bd3b",
    ),
    "reference.jsonl": (
        "mtrag-human/generation_tasks/reference.jsonl",
        "b3dde4076f9f692a99513e424a0a39f57591dbe45600a4c1017aaa7a7edcfaac",
    ),
}
COLLECTION = "mt-rag-ibmcloud-elser-512-100-20240502"


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, (relative, expected) in FILES.items():
        target = directory / name
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temporary:
                staged = Path(temporary.name)
                try:
                    with urllib.request.urlopen(
                        BASE + relative, timeout=120
                    ) as response:
                        shutil.copyfileobj(response, temporary)
                    temporary.flush()
                    if checksum(staged) != expected:
                        raise ValueError(f"Checksum mismatch: {name}")
                except BaseException:
                    staged.unlink(missing_ok=True)
                    raise
            staged.replace(target)
        if checksum(target) != expected:
            raise ValueError(
                f"Checksum mismatch: {name}; remove the changed file before retrying"
            )
    corpus = directory / "corpus.jsonl"
    # Extract only the known member, never arbitrary archive paths.
    with zipfile.ZipFile(directory / "cloud.jsonl.zip") as archive:
        with archive.open("cloud.jsonl") as source:
            expected_corpus_hash = hashlib.sha256(source.read()).hexdigest()
        if not corpus.exists() or checksum(corpus) != expected_corpus_hash:
            with archive.open("cloud.jsonl") as source, corpus.open("wb") as target:
                shutil.copyfileobj(source, target)
    dump(
        directory / "manifest.json",
        {
            "repository": "https://github.com/IBM/mt-rag-benchmark",
            "revision": REVISION,
            "files": {
                name: {"path": path, "sha256": digest}
                for name, (path, digest) in FILES.items()
            },
            "corpus_sha256": checksum(corpus),
        },
    )


def rows(path):
    with Path(path).open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def keyed(items, field="_id"):
    result = {}
    for item in items:
        key = str(item[field])
        if key in result:
            raise ValueError(f"Duplicate ID: {key}")
        result[key] = item
    return result


@dataclass
class CloudData:
    corpus: dict
    queries: dict
    lastturn: dict
    qrels: dict
    tasks: dict
    fingerprint: str

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        corpus = keyed(rows(directory / "corpus.jsonl"))
        queries = keyed(rows(directory / "queries.jsonl"))
        lastturn = keyed(rows(directory / "lastturn.jsonl"))
        tasks = keyed(
            (
                r
                for r in rows(directory / "reference.jsonl")
                if r["Collection"] == COLLECTION
            ),
            "task_id",
        )
        qrels = {}
        with (directory / "qrels.tsv").open() as file:
            for row in csv.DictReader(file, delimiter="\t"):
                qid, passage, grade = (
                    row["query-id"],
                    row["corpus-id"],
                    int(row["score"]),
                )
                if (
                    qid not in queries
                    or qid not in lastturn
                    or qid not in tasks
                    or passage not in corpus
                ):
                    raise ValueError(
                        f"Unaligned query/task/passage ID: {qid}/{passage}"
                    )
                if grade < 0 or passage in qrels.get(qid, {}):
                    raise ValueError("Invalid or duplicate judgment")
                qrels.setdefault(qid, {})[passage] = grade
        if set(qrels) != set(queries) or set(queries) != set(lastturn):
            raise ValueError("Retrieval query sets and judgments differ")
        for task in tasks.values():
            if task["Answerability"] not in (
                ["ANSWERABLE"],
                ["PARTIAL"],
                ["UNANSWERABLE"],
                ["CONVERSATIONAL"],
            ):
                raise ValueError("Unknown answerability label")
            if (
                not task["input"]
                or task["input"][-1]["speaker"] != "user"
                or not task["targets"]
            ):
                raise ValueError(
                    "Task must end with a user turn and have a reference target"
                )
            if any(c["document_id"] not in corpus for c in task["contexts"]):
                raise ValueError("Reference context missing from corpus")
        accepted = {}
        for conversation in json.loads((directory / "conversations.json").read_text()):
            if (
                conversation["domain"] != COLLECTION
                or conversation["status"] != "accepted"
            ):
                continue
            messages = conversation["messages"]
            for i, message in enumerate(messages[:-1]):
                if (
                    message["speaker"] == "user"
                    and messages[i + 1]["speaker"] == "agent"
                ):
                    key = (message["text"], message["timestamp"])
                    if key in accepted:
                        raise ValueError("Ambiguous reviewed answer match")
                    accepted[key] = messages[i + 1]["text"]
        for task in tasks.values():
            user = task["input"][-1]
            key = (user["text"], user["metadata"]["created_at"])
            if accepted.get(key) != task["targets"][0]["text"]:
                raise ValueError(
                    "Reference target does not match an accepted conversation answer"
                )
        if not corpus or not tasks or not qrels:
            raise ValueError("Empty benchmark")
        fingerprint = hashlib.sha256(
            "".join(
                checksum(directory / p)
                for p in (
                    "corpus.jsonl",
                    "queries.jsonl",
                    "lastturn.jsonl",
                    "qrels.tsv",
                    "reference.jsonl",
                )
            ).encode()
        ).hexdigest()
        return cls(corpus, queries, lastturn, qrels, tasks, fingerprint)


def question(task, mode="history", rewritten=None):
    current = task["input"][-1]["text"]
    if mode == "lastturn":
        return current
    if mode == "rewrite":
        if rewritten is None:
            raise ValueError("No upstream standalone rewrite for this task")
        return rewritten["text"]
    previous = "\n".join(
        f"{turn['speaker']}: {turn['text']}" for turn in task["input"][:-1]
    )
    return current + (
        "\n\nEarlier conversation (context only):\n" + previous if previous else ""
    )
