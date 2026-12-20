"""KedyAI Dağıtık Veri Toplayıcı İşçi (Shard Worker).

Birden fazla PC veya ücretsiz CPU Google Colab oturumunda (GPU gerekmeden!)
çalışarak farklı kaynaklardan temiz, tekrarsız veri parçaları (shards) üretir
ve her işçiyi kendi izole GitHub dalına (`shards/<worker_id>`) yükler.

Her işçi yalnızca kendi dalına yazdığı için 5, 10 veya 50 cihaz aynı anda
çalışsa bile Git çakışması (merge conflict / non-fast-forward) ASLA oluşmaz.

Örnek kullanım:
    python -m kedyai.shard_worker --worker-id pc1 --source wiki --topics "bilim,uzay,fizik" --rounds 0
    python -m kedyai.shard_worker --worker-id pc2 --source hf_turkish --rounds 10
    python -m kedyai.shard_worker --worker-id pc3 --source code --code-langs "python" --rounds 10
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from kedyai.chat import DEFAULT_SYSTEM
from kedyai.code_stream import StarCoderStream, build_code_qa_records, format_code_for_pretrain
from kedyai.wiki_learner import (
    build_wiki_qa_records,
    fetch_random_articles,
    fetch_topic_articles,
    is_low_value_wiki_entry,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_SAFE_WORKER_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")


def sanitize_worker_id(worker_id: str) -> str:
    cleaned = worker_id.strip()
    if not _SAFE_WORKER_RE.match(cleaned):
        raise ValueError(
            "worker_id yalnızca harf, rakam, '-' ve '_' içerebilir (1-32 karakter). Örn: pc1, colab_bilim"
        )
    return cleaned


def compute_item_hash(title: str, text: str) -> str:
    norm = f"{title.strip().lower()}||{text.strip()[:500].lower()}"
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _make_shard_item(
    worker_id: str,
    source: str,
    title: str,
    pretrain_text: str = "",
    messages: list[dict[str, str]] | None = None,
) -> dict:
    key_text = pretrain_text or (messages[-1]["content"] if messages else "")
    return {
        "id": compute_item_hash(title, key_text),
        "worker_id": worker_id,
        "source": source,
        "title": title,
        "pretrain_text": pretrain_text,
        "messages": messages or [],
    }


def _collect_wiki_items(
    worker_id: str,
    count: int,
    topics: list[str],
    seen_titles: set[str],
    rng: random.Random,
    article_fetcher=None,
) -> list[dict]:
    if article_fetcher is not None:
        articles = article_fetcher(count, set(seen_titles), topics)
    elif topics:
        articles = fetch_topic_articles(topics, count=count, exclude_titles=set(seen_titles), rng=rng)
    else:
        articles = fetch_random_articles(count=count, exclude_titles=set(seen_titles))

    items: list[dict] = []
    for art in articles:
        title = str(art.get("title", "")).strip()
        text = str(art.get("text", "")).strip()
        summary = str(art.get("summary", "")).strip()
        if not title or title in seen_titles or is_low_value_wiki_entry(title, text):
            continue
        seen_titles.add(title)
        qa_recs = build_wiki_qa_records([{"title": title, "summary": summary}], system_prompt=DEFAULT_SYSTEM)
        first_msgs = qa_recs[0]["messages"] if qa_recs else []
        items.append(
            _make_shard_item(
                worker_id=worker_id,
                source="wikipedia_tr",
                title=title,
                pretrain_text=f"{title}\n{text}",
                messages=first_msgs,
            )
        )
    return items


def _collect_custom_items(worker_id: str, input_path: Path, seen_hashes: set[str]) -> list[dict]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Özel veri dosyası bulunamadı: {input_path}")

    items: list[dict] = []
    if input_path.suffix.lower() == ".jsonl":
        with open(input_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                msgs = rec.get("messages") or []
                text = str(rec.get("text") or rec.get("pretrain_text") or "").strip()
                title = str(rec.get("title") or f"{input_path.stem}_{idx}")
                item = _make_shard_item(worker_id, "custom", title, pretrain_text=text, messages=msgs)
                if item["id"] not in seen_hashes:
                    seen_hashes.add(item["id"])
                    items.append(item)
    else:
        raw_text = input_path.read_text(encoding="utf-8")
        blocks = [b.strip() for b in raw_text.split("\n\n") if len(b.strip()) >= 80]
        for idx, block in enumerate(blocks, start=1):
            title = f"{input_path.stem}_{idx}"
            item = _make_shard_item(worker_id, "custom", title, pretrain_text=block)
            if item["id"] not in seen_hashes:
                seen_hashes.add(item["id"])
                items.append(item)
    return items


class HFTurkishStream:
    """Açık Türkçe HuggingFace veri setlerinden işçi bazlı farklı dilimler çeker."""

    def __init__(self, worker_seed: int, dataset_names: list[str] | None = None) -> None:
        self.worker_seed = worker_seed
        self.dataset_names = dataset_names or ["TFLai/Turkish-Alpaca", "merve/turkish_instructions"]
        self._iter = None
        self._ds_idx = 0

    def _open_next_dataset(self):
        from datasets import load_dataset

        while self._ds_idx < len(self.dataset_names):
            name = self.dataset_names[self._ds_idx]
            self._ds_idx += 1
            try:
                ds = load_dataset(name, split="train")
                ds = ds.shuffle(seed=self.worker_seed)
                print(f"[HF Türkçe Akışı] Açıldı: {name} ({len(ds)} satır)", flush=True)
                return iter(ds)
            except Exception as exc:
                print(f"[HF Türkçe Akışı Uyarı] {name} atlandı: {exc}", flush=True)
        return None

    def next_items(self, worker_id: str, count: int, seen_hashes: set[str]) -> list[dict]:
        items: list[dict] = []
        attempts = 0
        while len(items) < count and attempts < count * 15:
            attempts += 1
            if self._iter is None:
                self._iter = self._open_next_dataset()
                if self._iter is None:
                    break
            try:
                row = next(self._iter)
            except StopIteration:
                self._iter = None
                continue
            except Exception:
                self._iter = None
                continue

            instr = str(
                row.get("instruction") or row.get("talimat") or row.get("question") or row.get("soru") or ""
            ).strip()
            inp = str(row.get("input") or row.get("giris") or "").strip()
            out = str(
                row.get("output") or row.get("cikti") or row.get("answer") or row.get("cevap") or ""
            ).strip()
            if not instr or not out or len(out) < 20 or len(out) > 650 or len(instr) > 260:
                continue
            if "```" in out or "<html>" in out.lower():
                continue

            user_msg = f"{instr}\n{inp}" if inp else instr
            msgs = [
                {"role": "system", "content": DEFAULT_SYSTEM},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": out},
            ]
            item = _make_shard_item(
                worker_id=worker_id,
                source="hf_turkish",
                title=instr[:80],
                pretrain_text=f"{user_msg}\n{out}",
                messages=msgs,
            )
            if item["id"] not in seen_hashes:
                seen_hashes.add(item["id"])
                items.append(item)
        return items


class ShardPublisher:
    """Bir işçinin veri parçalarını yalnızca kendi `shards/<worker_id>` dalına çakışmasız yükler."""

    def __init__(
        self,
        repo_url: str,
        worker_id: str,
        token: str | None = None,
        max_shards_kept: int = 60,
    ) -> None:
        self.repo_url = repo_url
        self.worker_id = sanitize_worker_id(worker_id)
        self.branch = f"shards/{self.worker_id}"
        self._token = (token or "").strip() or None
        self.max_shards_kept = max(5, int(max_shards_kept))
        self._raw_b64 = (
            base64.b64encode(f"x-access-token:{self._token}".encode("utf-8")).decode("ascii")
            if self._token
            else ""
        )

    def _redact(self, text: str) -> str:
        cleaned = text or ""
        if self._token:
            cleaned = cleaned.replace(self._token, "***")
        if self._raw_b64:
            cleaned = cleaned.replace(self._raw_b64, "***")
        return cleaned

    def _run_git(self, args: list[str], cwd: Path, use_auth: bool = False) -> subprocess.CompletedProcess[str]:
        cmd = ["git"]
        if use_auth and self._raw_b64:
            cmd.extend(["-c", f"http.extraheader=AUTHORIZATION: basic {self._raw_b64}"])
        cmd.extend(args)
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def push_shard(self, shard_name: str, items: list[dict], source: str) -> int:
        """Yeni shard JSONL dosyasını `shards/<worker_id>` dalına ekler (sıfır çakışma)."""
        if not items:
            return 0

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            stage = root / "worker_repo"

            # Önce mevcut worker dalını shallow klonla (yoksa yeni orphan dal oluştur)
            clone_res = self._run_git(
                ["clone", "--depth", "1", "--branch", self.branch, self.repo_url, str(stage)],
                cwd=root,
                use_auth=True,
            )
            if clone_res.returncode != 0:
                stage.mkdir(parents=True, exist_ok=True)
                init_res = self._run_git(["init", "-b", self.branch], cwd=stage, use_auth=False)
                if init_res.returncode != 0:
                    raise RuntimeError(self._redact(init_res.stderr or init_res.stdout))

            shards_dir = stage / "shards"
            shards_dir.mkdir(parents=True, exist_ok=True)
            shard_file = shards_dir / shard_name
            with open(shard_file, "w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

            # Eski shard sayısı limiti aştıysa en eskilerini temizle (dal şişmesin)
            all_shards = sorted(shards_dir.glob("*.jsonl"))
            if len(all_shards) > self.max_shards_kept:
                for old in all_shards[: len(all_shards) - self.max_shards_kept]:
                    old.unlink(missing_ok=True)
                all_shards = sorted(shards_dir.glob("*.jsonl"))

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            manifest = {
                "worker_id": self.worker_id,
                "branch": self.branch,
                "source": source,
                "updated_at": now_iso,
                "latest_shard": shard_name,
                "latest_count": len(items),
                "total_shards": len(all_shards),
                "shards": [p.name for p in all_shards],
            }
            (stage / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # Tek temiz commit ile push (geçmiş şişmez, yalnızca bu işçinin dalı güncellenir)
            # Mevcut .git'i silip taze tek-commit oluşturarak binary/dosya geçmiş birikmesini sıfırlarız
            shutil.rmtree(stage / ".git", ignore_errors=True)
            cmds = [
                (["init", "-b", self.branch], False),
                (["config", "user.name", f"KedyAI Worker ({self.worker_id})"], False),
                (["config", "user.email", "worker@kedyai.local"], False),
                (["add", "-A"], False),
                (["commit", "-m", f"[{self.worker_id}] {shard_name} (+{len(items)} öğe, {now_iso})"], False),
                (["push", "-f", self.repo_url, f"HEAD:{self.branch}"], True),
            ]
            for git_args, needs_auth in cmds:
                r = self._run_git(git_args, cwd=stage, use_auth=needs_auth)
                if r.returncode != 0:
                    raise RuntimeError(
                        f"Shard push hatası ({' '.join(git_args[:2])}): {self._redact((r.stderr or r.stdout).strip())}"
                    )
        return len(items)


def run_worker(
    worker_id: str,
    repo_url: str,
    token: str | None = None,
    source: str = "wiki",
    topics: list[str] | None = None,
    code_langs: list[str] | None = None,
    custom_input: str | Path | None = None,
    items_per_shard: int = 35,
    rounds: int = 0,
    interval_sec: float = 10.0,
    max_shards_kept: int = 60,
    seed: int | None = None,
    article_fetcher=None,
    code_streamer=None,
) -> dict:
    """Veri toplayıcı işçiyi çalıştırır ve her turda yeni bir shard'ı `shards/<worker_id>` dalına gönderir."""
    wid = sanitize_worker_id(worker_id)
    # Farklı işçilerin aynı rastgele sırayı çekmemesi için worker_id'den benzersiz tohum üret
    if seed is None:
        seed = int(hashlib.sha256(wid.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)

    publisher = ShardPublisher(
        repo_url=repo_url,
        worker_id=wid,
        token=token,
        max_shards_kept=max_shards_kept,
    )

    seen_titles: set[str] = set()
    seen_hashes: set[str] = set()
    topic_list = [t.strip() for t in (topics or []) if t.strip()]
    lang_list = [l.strip().lower() for l in (code_langs or ["python"]) if l.strip()]

    hf_stream = HFTurkishStream(worker_seed=seed) if source == "hf_turkish" else None
    active_code_streamer = code_streamer
    if source == "code" and active_code_streamer is None:
        active_code_streamer = StarCoderStream(languages=lang_list, seed=seed)

    print(
        f"KedyAI Veri İşçisi Başladı | worker={wid} | dal={publisher.branch} | "
        f"kaynak={source} | tur={'sonsuz' if rounds == 0 else rounds}",
        flush=True,
    )

    pushed_shards = 0
    total_items = 0
    round_idx = 0

    try:
        while rounds == 0 or round_idx < rounds:
            round_idx += 1
            t0 = time.perf_counter()
            items: list[dict] = []

            try:
                if source == "wiki":
                    items = _collect_wiki_items(
                        worker_id=wid,
                        count=items_per_shard,
                        topics=topic_list,
                        seen_titles=seen_titles,
                        rng=rng,
                        article_fetcher=article_fetcher,
                    )
                elif source == "hf_turkish":
                    assert hf_stream is not None
                    items = hf_stream.next_items(wid, items_per_shard, seen_hashes)
                elif source == "code":
                    assert active_code_streamer is not None
                    snippets = active_code_streamer.next_snippets(items_per_shard)
                    qa_recs = build_code_qa_records(snippets, system_prompt=DEFAULT_SYSTEM, max_qa=len(snippets))
                    for idx, sn in enumerate(snippets):
                        msgs = qa_recs[idx]["messages"] if idx < len(qa_recs) else []
                        items.append(
                            _make_shard_item(
                                worker_id=wid,
                                source=f"code_{sn['language']}",
                                title=f"{sn['language']}_{round_idx}_{idx}",
                                pretrain_text=format_code_for_pretrain([sn]),
                                messages=msgs,
                            )
                        )
                elif source == "custom":
                    if not custom_input:
                        raise ValueError("source='custom' için --input yolu zorunludur.")
                    items = _collect_custom_items(wid, Path(custom_input), seen_hashes)
                else:
                    raise ValueError(f"Desteklenmeyen kaynak: {source}")
            except Exception as exc:
                print(f"[{wid} Tur {round_idx}] Veri çekme uyarısı: {exc}", flush=True)
                time.sleep(max(3.0, interval_sec))
                continue

            if not items:
                print(f"[{wid} Tur {round_idx}] Yeni öğe bulunamadı.", flush=True)
                if source == "custom":
                    break
                if interval_sec > 0:
                    time.sleep(interval_sec)
                continue

            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            shard_name = f"shard_{wid}_{ts}_{round_idx:04d}.jsonl"
            try:
                count_pushed = publisher.push_shard(shard_name, items, source=source)
                pushed_shards += 1
                total_items += count_pushed
                dt = time.perf_counter() - t0
                sample_titles = ", ".join(it["title"][:35] for it in items[:4])
                print(
                    f"[{wid} Tur {round_idx}] Gönderildi -> {publisher.branch}/{shard_name} "
                    f"(+{count_pushed} öğe, toplam {total_items}, {dt:.1f} sn) | Örnek: {sample_titles}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[{wid} Tur {round_idx}] GitHub gönderim uyarısı: {publisher._redact(str(exc))}", flush=True)

            if source == "custom":
                break
            if interval_sec > 0 and (rounds == 0 or round_idx < rounds):
                time.sleep(interval_sec)
    except KeyboardInterrupt:
        print(f"\n[{wid}] Kullanıcı tarafından güvenle durduruldu.", flush=True)

    return {
        "worker_id": wid,
        "branch": publisher.branch,
        "pushed_shards": pushed_shards,
        "total_items": total_items,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KedyAI dağıtık veri toplayıcı işçi (çakışmasız shard push)")
    parser.add_argument("--worker-id", required=True, help="Benzersiz işçi kimliği (örn: pc1, pc2, pc3)")
    parser.add_argument("--github-user", default="kediberil", help="GitHub kullanıcı adı")
    parser.add_argument("--github-repo", default="kedyai", help="GitHub repo adı")
    parser.add_argument("--repo-url", default=None, help="Özel git repo URL (test/özel uzak depo için)")
    parser.add_argument(
        "--source",
        choices=["wiki", "hf_turkish", "code", "custom"],
        default="wiki",
        help="Veri toplama kaynağı",
    )
    parser.add_argument("--topics", default="", help="Virgülle ayrılmış Vikipedi konuları")
    parser.add_argument("--code-langs", default="python", help="source=code için virgülle ayrılmış diller")
    parser.add_argument("--input", default=None, help="source=custom için yerel .txt veya .jsonl dosya yolu")
    parser.add_argument("--items-per-shard", type=int, default=35, help="Her paketteki (shard) öğe sayısı")
    parser.add_argument("--rounds", type=int, default=0, help="Kaç paket göndersin (0 = durdurulana kadar sürekli)")
    parser.add_argument("--interval-sec", type=float, default=15.0, help="Paketler arası bekleme süresi (sn)")
    parser.add_argument("--max-shards-kept", type=int, default=60, help="Dalda tutulacak en fazla eski paket")
    parser.add_argument("--seed", type=int, default=None, help="Rastgelelik tohumu (varsayılan worker_id bazlı)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "").strip() or None
    repo_url = args.repo_url or f"https://github.com/{args.github_user}/{args.github_repo}.git"
    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    code_langs = [l.strip() for l in args.code_langs.split(",") if l.strip()]

    res = run_worker(
        worker_id=args.worker_id,
        repo_url=repo_url,
        token=token,
        source=args.source,
        topics=topics,
        code_langs=code_langs,
        custom_input=args.input,
        items_per_shard=args.items_per_shard,
        rounds=args.rounds,
        interval_sec=args.interval_sec,
        max_shards_kept=args.max_shards_kept,
        seed=args.seed,
    )
    print("\n=== İşçi Özeti ===", flush=True)
    for k, v in res.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
