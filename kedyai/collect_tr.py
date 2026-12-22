"""Curate Turkish text into auditable, shard_worker-compatible JSONL."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote

COMMON = set("ve ile bir bu için de da olan ya olarak gibi göre ise ama daha en çok veya ne her sonra ilk kadar tarafından aynı diğer hem ancak ayrıca önce hangi nasıl sadece için farklı yeni arasında vardır üzerine ilgili büyük önemli çünkü zaman böyle boyunca bazı kullanılır denir içinde konusunda yapılır olarak onun yer alır".split())


def clean(text):
    text = unicodedata.normalize("NFC", text).replace("\u200b", "")
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def assess(text):
    words = re.findall(r"[^\W\d_]+", text.lower())
    if len(words) < 30:
        return "short"
    if sum(map(len, words)) < .58 * len(text) or "<script" in text.lower():
        return "noise"
    if re.search(r"\S+@\S+\.\S+|(?:\+?90[\s.-]?)?0?5(?:[\s.-]?\d){9}\b", text):
        return "contact"
    if len(set(words) & COMMON) < 2 or not re.search("[ğüşıöç]", text.lower()):
        return "language"
    if len(set(words)) < .24 * len(words) or Counter(words).most_common(1)[0][1] > .16 * len(words):
        return "repetition"
    return "accepted"


def ingest(records, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if dest.exists():
        with dest.open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    seen.add(json.loads(line)["id"])
    stats = Counter()
    with dest.open("a", encoding="utf8") as out:
        for entry in records:
            text = clean(entry["text"])
            key = hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()
            reason = "duplicate" if key in seen else assess(text)
            stats[reason] += 1
            if reason != "accepted":
                continue
            row = dict(entry, id=key, text=text)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            seen.add(key)
    return dict(stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--corpus", type=Path, help="Eğitime hazır UTF-8 çıktı")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--topics", nargs="+")
    group.add_argument("--files", nargs="+", type=Path)
    args = parser.parse_args()
    if args.files:
        records = ({"title": p.stem, "source": p.name, "text": block}
                   for p in args.files for block in p.read_text(encoding="utf-8-sig").split("\n\n") if block.strip())
    else:
        from kedyai.wiki_learner import fetch_topic_articles
        records = ({"title": a["title"], "text": a["text"],
                    "source": "https://tr.wikipedia.org/wiki/" + quote(a["title"].replace(" ", "_")),
                    "attribution": "Türkçe Vikipedi katkıcıları • CC BY-SA • sayfa geçmişine bakın"}
                   for a in fetch_topic_articles(args.topics, count=args.count))
    if args.corpus and args.corpus.resolve() == Path(args.output).resolve():
        parser.error("--corpus ve --output farklı olmalı")
    print(json.dumps(ingest(records, args.output), ensure_ascii=False))
    if args.corpus:
        args.corpus.parent.mkdir(parents=True, exist_ok=True)
        with Path(args.output).open(encoding="utf8") as src, args.corpus.open("w", encoding="utf8") as out:
            for line in src:
                if line.strip():
                    out.write(json.loads(line)["text"] + "\n\n")


if __name__ == "__main__":
    main()
