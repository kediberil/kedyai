"""KedyAI Dağıtık Ana GPU Eğitimcisi (Master Trainer).

Birden fazla PC / Colab işçisinin kendi `shards/<worker_id>` dallarına
çakışmasız olarak yüklediği tüm yeni veri parçalarını otomatik keşfeder,
içerik hash'ine göre tekilleştirir (deduplicate), mevcut KedyAI modelinde
deneyim tekrarlı ön-eğitim + doğal Türkçe SFT uygular ve birleşik tek beyni
`GitHubAutoSync` ile `weights` / Releases (`latest-checkpoint`) üzerine yedekler.

Örnek kullanım:
    python -m kedyai.master_trainer --size small --resume-github --poll-sec 45 --cycles 0
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from kedyai.dataset import ChatSFTDataset, PretrainDataset
from kedyai.github_sync import GitHubAutoSync
from kedyai.model import KedyConfig, KedyLLM
from kedyai.polish_turkish import augment_turkish_convs, filter_clean_wiki_convs
from kedyai.shard_worker import compute_item_hash
from kedyai.tokenizer import ByteBPETokenizer, PretrainedGPT2Tokenizer, load_tokenizer
from kedyai.train import save_checkpoint, set_seed
from kedyai.wiki_learner import (
    _load_jsonl_messages,
    _preview_prompt_answer,
    _train_phase,
    is_low_value_wiki_entry,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class ShardHarvester:
    """GitHub reposundaki tüm `shards/*` dallarını otomatik keşfedip yalnızca yeni paketleri indirir."""

    def __init__(self, repo_url: str, token: str | None = None) -> None:
        self.repo_url = repo_url
        self._token = (token or "").strip() or None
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

    def _run_git(self, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        cmd = ["git"]
        if self._raw_b64:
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

    def discover_worker_branches(self) -> list[str]:
        """Uzak depodaki tüm `shards/*` dallarını listeler."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            res = self._run_git(
                ["ls-remote", "--heads", self.repo_url, "refs/heads/shards/*"],
                cwd=Path(tmp),
            )
            if res.returncode != 0:
                raise RuntimeError(self._redact((res.stderr or res.stdout).strip()))

            branches: list[str] = []
            for line in res.stdout.splitlines():
                parts = line.strip().split("\t")
                if len(parts) == 2 and parts[1].startswith("refs/heads/"):
                    branches.append(parts[1][len("refs/heads/") :])
            return sorted(branches)

    def fetch_new_items(
        self,
        processed_shards: set[str],
        seen_hashes: set[str],
    ) -> tuple[list[dict], list[str], dict[str, int]]:
        """Tüm aktif işçi dallarından daha önce işlenmemiş ve benzersiz öğeleri toplar."""
        branches = self.discover_worker_branches()
        new_items: list[dict] = []
        newly_processed: list[str] = []
        per_worker_counts: dict[str, int] = {}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            for idx, branch in enumerate(branches):
                stage = root / f"w_{idx}"
                res = self._run_git(
                    ["clone", "--depth", "1", "--branch", branch, self.repo_url, str(stage)],
                    cwd=root,
                )
                if res.returncode != 0:
                    print(
                        f"[Master Uyarı] '{branch}' çekilemedi: {self._redact((res.stderr or res.stdout).strip())}",
                        flush=True,
                    )
                    continue

                shards_dir = stage / "shards"
                if not shards_dir.is_dir():
                    continue

                for shard_file in sorted(shards_dir.glob("*.jsonl")):
                    shard_key = f"{branch}/{shard_file.name}"
                    if shard_key in processed_shards:
                        continue

                    added_from_shard = 0
                    with open(shard_file, "r", encoding="utf-8") as f:
                        for line in f:
                            raw = line.strip()
                            if not raw:
                                continue
                            try:
                                item = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            title = str(item.get("title", "")).strip()
                            pretrain_text = str(item.get("pretrain_text", "")).strip()
                            msgs = item.get("messages") or []
                            item_id = str(item.get("id") or compute_item_hash(title, pretrain_text))

                            if item_id in seen_hashes:
                                continue
                            if item.get("source") == "wikipedia_tr" and is_low_value_wiki_entry(title, pretrain_text):
                                continue
                            if not pretrain_text and not msgs:
                                continue

                            seen_hashes.add(item_id)
                            item["id"] = item_id
                            new_items.append(item)
                            added_from_shard += 1

                    newly_processed.append(shard_key)
                    worker_label = branch.split("/", 1)[-1]
                    per_worker_counts[worker_label] = per_worker_counts.get(worker_label, 0) + added_from_shard

        return new_items, newly_processed, per_worker_counts


def _load_state_set(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _append_state_lines(path: Path, values: list[str]) -> None:
    if not values:
        return
    with open(path, "a", encoding="utf-8") as f:
        for val in values:
            f.write(val + "\n")


def run_master_trainer(
    repo_url: str,
    github_user: str = "kediberil",
    github_repo: str = "kedyai",
    token: str | None = None,
    out_dir: str | Path = "checkpoints/wiki",
    size: str = "small",
    vocab_size: int = 4096,
    hf_tokenizer: str | None = None,
    pretrain_steps: int = 120,
    sft_steps: int = 120,
    batch_size: int = 8,
    grad_accum: int = 2,
    base_chat_repeat: int = 6,
    lr: float = 2.5e-4,
    sft_lr: float = 1.5e-4,
    base_pretrain: str | Path = "data/sample_pretrain.txt",
    base_chat: str | Path = "data/sample_chat.jsonl",
    poll_sec: float = 45.0,
    cycles: int = 0,
    min_items_to_train: int = 1,
    resume_github: bool = False,
    enable_github_sync: bool = True,
    sync_interval_sec: int = 60,
    seed: int = 42,
) -> dict:
    """Tüm işçilerden gelen shard'ları toplayıp tek KedyAI modelinde sürekli eğitir."""
    set_seed(seed)
    rng = random.Random(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "checkpoint.pt"
    tok_path = out_path / "tokenizer.json"
    corpus_path = out_path / "wiki_corpus.txt"
    wiki_sft_path = out_path / "wiki_sft.jsonl"
    log_path = out_path / "learned_articles.jsonl"
    processed_path = out_path / "processed_shards.txt"
    hashes_path = out_path / "seen_hashes.txt"

    syncer: GitHubAutoSync | None = None
    if enable_github_sync and token:
        syncer = GitHubAutoSync(
            github_user=github_user,
            github_repo=github_repo,
            token=token,
            watch_dirs=[out_path],
            branch="weights",
            interval_sec=sync_interval_sec,
            max_git_file_mb=95.0,
            release_tag="latest-checkpoint",
        )
        if resume_github and not ckpt_path.is_file():
            ok = syncer.restore_latest(out_path)
            print(
                f"GitHub geri yükleme: {'BAŞARILI (mevcut beyinden devam)' if ok else 'Önceki kayıt yok'}",
                flush=True,
            )
        syncer.start()

    harvester = ShardHarvester(repo_url=repo_url, token=token)
    processed_shards = _load_state_set(processed_path)
    seen_hashes = _load_state_set(hashes_path)

    base_pretrain_text = Path(base_pretrain).read_text(encoding="utf-8") if Path(base_pretrain).exists() else ""
    raw_base_chat = _load_jsonl_messages(Path(base_chat))
    aug_base_chat = augment_turkish_convs(raw_base_chat)
    coding_chat_path = Path("data/coding_chat.jsonl")
    aug_coding_chat = (
        augment_turkish_convs(_load_jsonl_messages(coding_chat_path))
        if coding_chat_path.is_file()
        else []
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    tokenizer: ByteBPETokenizer | None = None
    model: KedyLLM | None = None
    config: KedyConfig | None = None
    total_steps = 0
    best_val_loss = float("inf")

    if ckpt_path.is_file() and not tok_path.is_file():
        raise FileNotFoundError("Checkpoint bulundu ancak tokenizer.json eksik")
    if ckpt_path.is_file() and tok_path.is_file():
        tokenizer = load_tokenizer(tok_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        config = KedyConfig(**ckpt["config"])
        model = KedyLLM(config).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        from kedyai.train import verify_tokenizer
        verify_tokenizer(ckpt, tokenizer)
        model.phase_states = ckpt.get("training", {}).get("phases", {})
        progress = ckpt.get("progress", {})
        if "shards" in progress:
            processed_shards = set(progress["shards"])
            seen_hashes = set(progress["hashes"])
        total_steps = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(
            f"Master Trainer hazır | Cihaz: {device} | Mevcut model yüklendi "
            f"(parametre={model.num_parameters():,}, önceki adım={total_steps})",
            flush=True,
        )
    else:
        print(f"Master Trainer hazır | Cihaz: {device} | İlk shard geldiğinde yeni model oluşturulacak.", flush=True)

    trained_cycles = 0
    total_ingested_items = 0
    total_shards_ingested = 0
    poll_idx = 0

    try:
        while cycles == 0 or poll_idx < cycles:
            poll_idx += 1
            try:
                new_items, new_shard_keys, per_worker = harvester.fetch_new_items(
                    processed_shards=processed_shards,
                    seen_hashes=seen_hashes.copy(),
                )
            except Exception as exc:
                print(f"[Master Tarama #{poll_idx}] GitHub tarama uyarısı: {exc}", flush=True)
                if cycles == 0 or poll_idx < cycles:
                    time.sleep(max(5.0, poll_sec))
                continue

            if not new_items or len(new_items) < min_items_to_train:
                print(
                    f"[Master Tarama #{poll_idx}] Yeni işçi verisi bekleniyor "
                    f"(işlenen shard: {len(processed_shards)}, yeni öğe: {len(new_items)})...",
                    flush=True,
                )
                if cycles == 0 or poll_idx < cycles:
                    time.sleep(poll_sec)
                continue

            t_cycle = time.perf_counter()
            start_step = total_steps

            print(
                f"\n========== MASTER EĞİTİM TURU #{trained_cycles + 1} ==========\n"
                f"İşçilerden gelen yeni öğe: {len(new_items)} | Dağılım: {per_worker}",
                flush=True,
            )

            new_corpus_chunk = "\n\n".join(it["pretrain_text"] for it in new_items if it.get("pretrain_text"))
            new_convs = [it["messages"] for it in new_items if it.get("messages")]

            # İlk kez sıfırdan başlıyorsak tokenizer ve modeli oluştur
            if tokenizer is None or model is None or config is None:
                if hf_tokenizer:
                    print(f"Hazır HuggingFace tokenizer indiriliyor: {hf_tokenizer} ...", flush=True)
                    tokenizer = PretrainedGPT2Tokenizer.from_huggingface(hf_tokenizer)
                else:
                    init_texts = [base_pretrain_text, new_corpus_chunk]
                    for conv in aug_base_chat + new_convs:
                        for msg in conv:
                            if msg.get("content"):
                                init_texts.append(msg["content"])
                    tokenizer = ByteBPETokenizer()
                    tokenizer.train(init_texts, vocab_size=vocab_size, min_frequency=2)
                tokenizer.save(tok_path)
                config = KedyConfig.from_preset(size, vocab_size=tokenizer.vocab_size)
                model = KedyLLM(config).to(device)
                print(
                    f"Yeni Master model oluşturuldu: size={size} | vocab={tokenizer.vocab_size} | "
                    f"parametre={model.num_parameters():,}",
                    flush=True,
                )

            # 1) Deneyim Tekrarlı Ön-Eğitim
            pt_train_loss, pt_val_loss = 0.0, 0.0
            if new_corpus_chunk and pretrain_steps > 0:
                replay_parts = [new_corpus_chunk]
                if base_pretrain_text:
                    replay_parts.append(base_pretrain_text)
                if corpus_path.exists():
                    blocks = [b.strip() for b in corpus_path.read_text(encoding="utf-8").split("\n\n") if b.strip()]
                    if len(blocks) > 10:
                        replay_parts.append("\n\n".join(rng.sample(blocks, k=min(40, len(blocks)))))
                pt_tokens = PretrainDataset.encode_corpus("\n\n".join(replay_parts), tokenizer)
                if len(pt_tokens) >= 2:
                    pt_ds = PretrainDataset(pt_tokens, seq_len=config.max_seq_len, stride=max(1, config.max_seq_len // 2))
                    pt_train_loss, pt_val_loss = _train_phase(
                        model=model,
                        dataset=pt_ds,
                        steps=pretrain_steps,
                        batch_size=batch_size,
                        lr=lr,
                        device=device,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        use_scaler=use_scaler,
                        seed=seed + poll_idx * 17,
                        grad_accum=grad_accum,
                    )
                    total_steps += pretrain_steps

            # 2) Temiz Türkçe Sohbet + İşçilerden Gelen Yeni SFT (kodlama işçisi aktifse Türkçe kodlama SFT'si de otomatik devreye girer)
            all_pool = filter_clean_wiki_convs(_load_jsonl_messages(wiki_sft_path), min_answer_chars=20, max_answer_chars=700)
            replay_pool = rng.sample(all_pool, k=min(80, len(all_pool))) if all_pool else []
            repeated_base = aug_base_chat * max(1, int(base_chat_repeat))
            has_code_items = any(str(it.get("source", "")).startswith("code") for it in new_items)
            coding_boost = (aug_coding_chat * 2) if (has_code_items and aug_coding_chat) else []
            sft_convs = repeated_base + coding_boost + new_convs + replay_pool

            sft_train_loss, sft_val_loss = 0.0, 0.0
            if sft_convs and sft_steps > 0:
                sft_ds = ChatSFTDataset.from_messages(sft_convs, tokenizer, config.max_seq_len)
                if len(sft_ds) > 0:
                    sft_train_loss, sft_val_loss = _train_phase(
                        model=model,
                        dataset=sft_ds,
                        steps=sft_steps,
                        batch_size=batch_size,
                        lr=sft_lr,
                        device=device,
                        use_amp=use_amp,
                        amp_dtype=amp_dtype,
                        use_scaler=use_scaler,
                        seed=seed + poll_idx * 31,
                        grad_accum=grad_accum,
                    )
                    total_steps += sft_steps

            if total_steps == start_step:
                raise ValueError("Eğitim adımı yok. Veriler işlenmiş olarak işaretlenmedi.")
            processed_shards.update(new_shard_keys)
            new_ids = [it["id"] for it in new_items]
            seen_hashes.update(new_ids)
            best_val_loss = min(best_val_loss, sft_val_loss if sft_steps > 0 else pt_val_loss)
            save_checkpoint(
                ckpt_path,
                model,
                config,
                mode="cluster_master",
                step=total_steps,
                best_val_loss=best_val_loss,
                tokenizer=tokenizer, training={"phases": getattr(model, "phase_states", {})},
                progress={"shards": sorted(processed_shards), "hashes": sorted(seen_hashes)},
            )
            total_ingested_items += len(new_items)
            total_shards_ingested += len(new_shard_keys)
            _append_state_lines(processed_path, new_shard_keys)
            _append_state_lines(hashes_path, new_ids)
            if new_corpus_chunk:
                with open(corpus_path, "a", encoding="utf-8") as f:
                    f.write(new_corpus_chunk + "\n\n")

            if new_convs:
                with open(wiki_sft_path, "a", encoding="utf-8") as f:
                    for msgs in new_convs:
                        f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with open(log_path, "a", encoding="utf-8") as f:
                for it in new_items:
                    f.write(
                        json.dumps(
                            {
                                "timestamp": now_iso,
                                "worker_id": it.get("worker_id", "unknown"),
                                "source": it.get("source", "unknown"),
                                "title": it.get("title", ""),
                                "chars": len(it.get("pretrain_text", "")),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            trained_cycles += 1
            dt = time.perf_counter() - t_cycle

            print(
                f"Master Tur #{trained_cycles} tamamlandı ({dt:.1f} sn) | "
                f"pretrain_loss: {pt_train_loss:.4f} | sft_loss: {sft_train_loss:.4f} | "
                f"toplam işlenen öğe: {total_ingested_items}",
                flush=True,
            )
            for q in ("merhaba", "selam", "sen kimsin"):
                ans = _preview_prompt_answer(model, tokenizer, q, device)
                print(f"  Canlı Test [{q}] -> {ans}", flush=True)

            if cycles == 0 or poll_idx < cycles:
                time.sleep(poll_sec)

    except KeyboardInterrupt:
        print("Durduruldu. Son tamamlanan turun kaydı korundu.")
    finally:
        if syncer is not None:
            try:
                syncer.sync_now(force=True)
            except Exception as exc:
                print(f"[Master Sync Uyarı]: {syncer._redact(str(exc))}", flush=True)
            syncer.stop(final_sync=False)

    return {
        "trained_cycles": trained_cycles,
        "total_shards_ingested": total_shards_ingested,
        "total_ingested_items": total_ingested_items,
        "total_steps": total_steps,
        "checkpoint": str(ckpt_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KedyAI dağıtık ana GPU eğitimcisi (tüm işçi shard'larını birleştirir)")
    parser.add_argument("--github-user", default="kediberil", help="GitHub kullanıcı adı")
    parser.add_argument("--github-repo", default="kedyai", help="GitHub repo adı")
    parser.add_argument("--repo-url", default=None, help="Özel git repo URL")
    parser.add_argument("--out-dir", default="checkpoints/wiki", help="Checkpoint ve günlük klasörü")
    parser.add_argument("--size", choices=["nano", "micro", "small"], default="small", help="Yeni model boyutu")
    parser.add_argument("--vocab-size", type=int, default=4096, help="Yeni tokenizer sözlük boyutu")
    parser.add_argument(
        "--hf-tokenizer",
        default=None,
        help="Hazır HuggingFace GPT-2 BPE tokenizer reposu (örn: ytu-ce-cosmos/turkish-gpt2)",
    )
    parser.add_argument("--pretrain-steps", type=int, default=120, help="Her paket grubundaki ön-eğitim adımı")
    parser.add_argument("--sft-steps", type=int, default=120, help="Her paket grubundaki Türkçe SFT adımı")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch boyutu")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradyan biriktirme")
    parser.add_argument("--base-chat-repeat", type=int, default=6, help="Günlük Türkçe sohbet ağırlık çarpanı")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Ön-eğitim öğrenme hızı")
    parser.add_argument("--sft-lr", type=float, default=1.5e-4, help="SFT öğrenme hızı")
    parser.add_argument("--poll-sec", type=float, default=45.0, help="İşçi dallarını tarama aralığı (sn)")
    parser.add_argument("--cycles", type=int, default=0, help="Kaç tarama döngüsü çalışsın (0 = sonsuz)")
    parser.add_argument("--min-items", type=int, default=10, help="Eğitim tetiklemek için en az yeni öğe")
    parser.add_argument("--resume-github", action="store_true", help="Başlangıçta mevcut modeli GitHub'dan geri yükle")
    parser.add_argument("--no-sync", action="store_true", help="GitHubAutoSync'i devre dışı bırak")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "").strip() or None
    repo_url = args.repo_url or f"https://github.com/{args.github_user}/{args.github_repo}.git"

    res = run_master_trainer(
        repo_url=repo_url,
        github_user=args.github_user,
        github_repo=args.github_repo,
        token=token,
        out_dir=args.out_dir,
        size=args.size,
        vocab_size=args.vocab_size,
        hf_tokenizer=args.hf_tokenizer,
        pretrain_steps=args.pretrain_steps,
        sft_steps=args.sft_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        base_chat_repeat=args.base_chat_repeat,
        lr=args.lr,
        sft_lr=args.sft_lr,
        poll_sec=args.poll_sec,
        cycles=args.cycles,
        min_items_to_train=args.min_items,
        resume_github=args.resume_github,
        enable_github_sync=not args.no_sync,
        seed=args.seed,
    )
    print("\n=== Master Trainer Özeti ===", flush=True)
    for k, v in res.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
