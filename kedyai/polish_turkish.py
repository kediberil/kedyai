"""KedyAI Türkçe Dil Genişletme ve Temiz Sohbet Cilası (100% Sıfırdan Model İçin).

Mevcut eğitilmiş KedyAI checkpoint'ini (`checkpoints/wiki/checkpoint.pt`) alır:
1. `wiki_sft.jsonl` içindeki köy/mahalle taslaklarını (`is_low_value_wiki_entry`) temizler.
2. `data/sample_chat.jsonl` içindeki doğal Türkçe sohbetleri küçük harf / noktalama
   varyasyonlarıyla zenginleştirir (ör. 'Merhaba!' -> 'merhaba', 'Sen kimsin?' -> 'sen kimsin').
3. İsteğe bağlı olarak HuggingFace'teki açık Türkçe soru-cevap / talimat veri setlerinden
   (yalnızca veri, sıfır hazır AI modeli!) binlerce temiz Türkçe diyalog ekler.
4. Mevcut ağırlığın üstüne temiz ve dengeli Türkçe SFT uygulayarak akıcı, doğal Türkçe
   sohbet ve genel kültür cevapları üretmesini sağlar.

Örnek kullanım:
    python -m kedyai.polish_turkish --checkpoint checkpoints/wiki/checkpoint.pt --steps 1200 --use-hf-turkish
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from kedyai.chat import DEFAULT_SYSTEM
from kedyai.dataset import ChatSFTDataset
from kedyai.model import KedyConfig, KedyLLM
from kedyai.tokenizer import load_tokenizer
from kedyai.train import (
    build_optimizer,
    evaluate,
    get_lr,
    infinite_batches,
    save_checkpoint,
    set_seed,
    split_dataset,
)
from kedyai.wiki_learner import _load_jsonl_messages, _preview_prompt_answer, is_low_value_wiki_entry

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Açık ve ücretsiz Türkçe soru-cevap / talimat veri seti adayları
DEFAULT_HF_TURKISH_DATASETS: list[str] = [
    "TFLai/Turkish-Alpaca",
    "merve/turkish_instructions",
]

# Türkçeye özgü büyük -> küçük harf dönüşümü (İ -> i, I -> ı)
_TR_LOWER_MAP = str.maketrans({"İ": "i", "I": "ı", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"})


def tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER_MAP).lower()


def augment_turkish_convs(convs: list[list[dict[str, str]]]) -> list[list[dict[str, str]]]:
    """Kullanıcı sorularının küçük harfli / noktalama işaretsiz doğal varyasyonlarını ekler."""
    augmented: list[list[dict[str, str]]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for msgs in convs:
        augmented.append(msgs)
        if len(msgs) == 3 and msgs[1].get("role") == "user" and msgs[2].get("role") == "assistant":
            u_orig = msgs[1]["content"].strip()
            a_orig = msgs[2]["content"].strip()
            seen_pairs.add((u_orig, a_orig))

            # Küçük harf ve sondaki !?. işaretleri temizlenmiş günlük yazım varyasyonu
            u_casual = tr_lower(u_orig).rstrip("?!., ").strip()
            if u_casual and u_casual != u_orig and (u_casual, a_orig) not in seen_pairs:
                seen_pairs.add((u_casual, a_orig))
                augmented.append(
                    [
                        msgs[0],
                        {"role": "user", "content": u_casual},
                        {"role": "assistant", "content": a_orig},
                    ]
                )
    return augmented


def filter_clean_wiki_convs(
    wiki_convs: list[list[dict[str, str]]],
    min_answer_chars: int = 100,
    max_answer_chars: int = 450,
) -> list[list[dict[str, str]]]:
    """Vikipedi SFT havuzundan köy/mahalle taslaklarını ve çok kısa/bozuk cevapları temizler."""
    cleaned: list[list[dict[str, str]]] = []
    for msgs in wiki_convs:
        if len(msgs) < 2:
            continue
        user_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        asst_msg = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if len(asst_msg) < min_answer_chars or len(asst_msg) > max_answer_chars:
            continue
        if is_low_value_wiki_entry(user_msg, asst_msg):
            continue
        cleaned.append(msgs)
    return cleaned


def load_hf_turkish_convs(
    max_samples: int = 8000,
    dataset_names: list[str] | None = None,
    seed: int = 42,
    skip_code_heavy: bool = True,
) -> list[list[dict[str, str]]]:
    """HuggingFace'teki açık Türkçe talimat/sohbet veri setlerinden temiz örnekler çeker."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[Bilgi] 'datasets' kurulu değil; HuggingFace Türkçe veri seti atlandı.", flush=True)
        return []

    candidates = dataset_names or DEFAULT_HF_TURKISH_DATASETS
    collected: list[list[dict[str, str]]] = []

    for ds_name in candidates:
        if len(collected) >= max_samples:
            break
        try:
            print(f"Açık Türkçe veri seti indiriliyor: {ds_name} ...", flush=True)
            ds = load_dataset(ds_name, split="train")
            ds = ds.shuffle(seed=seed)
            added = 0
            for row in ds:
                if len(collected) >= max_samples:
                    break
                instr = str(
                    row.get("instruction") or row.get("talimat") or row.get("question") or row.get("soru") or ""
                ).strip()
                inp = str(row.get("input") or row.get("giris") or "").strip()
                out = str(
                    row.get("output") or row.get("cikti") or row.get("answer") or row.get("cevap") or ""
                ).strip()

                if not instr or not out or len(out) < 20 or len(out) > 600 or len(instr) > 250:
                    continue
                if skip_code_heavy and ("```" in out or "def " in out or "<html>" in out.lower()):
                    continue

                user_text = f"{instr}\n{inp}" if inp else instr
                collected.append(
                    [
                        {"role": "system", "content": DEFAULT_SYSTEM},
                        {"role": "user", "content": user_text},
                        {"role": "assistant", "content": out},
                    ]
                )
                added += 1
            print(f"  -> {ds_name}: {added} temiz Türkçe diyalog eklendi.", flush=True)
        except Exception as exc:
            print(f"  -> {ds_name} atlandı: {exc}", flush=True)

    return collected


def polish_turkish_model(
    checkpoint_path: str | Path = "checkpoints/wiki/checkpoint.pt",
    tokenizer_path: str | Path = "checkpoints/wiki/tokenizer.json",
    out_dir: str | Path = "checkpoints/wiki",
    base_chat: str | Path = "data/sample_chat.jsonl",
    wiki_sft: str | Path = "checkpoints/wiki/wiki_sft.jsonl",
    steps: int = 1200,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 1.5e-4,
    eval_interval: int = 150,
    base_chat_repeat: int = 12,
    max_clean_wiki: int = 1500,
    use_hf_turkish: bool = True,
    max_hf_samples: int = 6000,
    seed: int = 42,
) -> dict:
    """Mevcut KedyAI modelini doğal, akıcı ve köy-taslağından arınmış Türkçe sohbetle cilalar."""
    set_seed(seed)
    rng = random.Random(seed)

    ckpt_file = Path(checkpoint_path)
    tok_file = Path(tokenizer_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    tokenizer = load_tokenizer(tok_file)
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    from kedyai.train import verify_tokenizer, training_state, restore_optimizer, tokenizer_id
    verify_tokenizer(ckpt, tokenizer)
    config = KedyConfig(**ckpt["config"])
    model = KedyLLM(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    prev_step = int(ckpt.get("step", 0))

    print(
        f"Türkçe Dil Cilası Başlıyor | Cihaz: {device} | Parametre: {model.num_parameters():,} | "
        f"Önceki adım: {prev_step}",
        flush=True,
    )

    # 1) Temel günlük Türkçe sohbet (küçük harf/noktalama varyasyonlu ve güçlü ağırlıklı)
    raw_base = _load_jsonl_messages(Path(base_chat))
    aug_base = augment_turkish_convs(raw_base)
    repeated_base = aug_base * max(1, int(base_chat_repeat))

    # 2) Köy/mahalle taslaklarından arındırılmış temiz Vikipedi Q&A
    raw_wiki = _load_jsonl_messages(Path(wiki_sft))
    clean_wiki = filter_clean_wiki_convs(raw_wiki)
    if len(clean_wiki) > max_clean_wiki:
        clean_wiki = rng.sample(clean_wiki, k=max_clean_wiki)
    print(
        f"Veri özeti -> Temel sohbet: {len(aug_base)} (x{base_chat_repeat}={len(repeated_base)}) | "
        f"Temiz Vikipedi: {len(clean_wiki)} (ham: {len(raw_wiki)})",
        flush=True,
    )

    # 3) İsteğe bağlı açık HuggingFace Türkçe soru-cevap verisi (yalnızca veri, sıfır yabancı model!)
    hf_convs: list[list[dict[str, str]]] = []
    if use_hf_turkish and max_hf_samples > 0:
        hf_convs = load_hf_turkish_convs(max_samples=max_hf_samples, seed=seed)

    all_convs = repeated_base + clean_wiki + hf_convs
    rng.shuffle(all_convs)

    dataset = ChatSFTDataset.from_messages(all_convs, tokenizer, config.max_seq_len)
    if len(dataset) == 0:
        raise ValueError("Türkçe dil cilası için geçerli sohbet örneği bulunamadı!")

    train_ds, val_ds = split_dataset(dataset, seed=seed)
    print(f"Toplam SFT örneği -> eğitim: {len(train_ds)} | doğrulama: {len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=device.type == "cuda")
    train_iter = infinite_batches(train_loader)

    warmup_steps = max(1, min(60, steps // 10))
    optimizer = build_optimizer(model, lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    if ckpt.get("mode") == "turkish_polish":
        restore_optimizer(optimizer, scaler, ckpt.get("training"))

    best_val_loss = float("inf")
    out_ckpt = out_path / "checkpoint.pt"
    out_tok = out_path / "tokenizer.json"
    if out_tok.exists() and tokenizer_id(load_tokenizer(out_tok)) != tokenizer_id(tokenizer):
        raise ValueError("Çıktı klasöründeki tokenizer farklı.")
    if not out_tok.exists():
        tokenizer.save(out_tok)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        cur_lr = get_lr(step - 1, steps, lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(max(1, grad_accum)):
            x, y = next(train_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / max(1, grad_accum)
            step_loss += loss.detach() / max(1, grad_accum)
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step == 1 or step % eval_interval == 0 or step == steps:
            val_loss = evaluate(model, val_loader, device, use_amp, amp_dtype, max_batches=20)
            elapsed = time.perf_counter() - t0
            print(
                f"Adım {step:4d}/{steps} ({elapsed:.0f} sn) | lr: {cur_lr:.2e} | "
                f"train_loss: {step_loss:.4f} | val_loss: {val_loss:.4f}",
                flush=True,
            )
            for q in ("merhaba", "selam", "sen kimsin", "yapay zeka nedir"):
                ans = _preview_prompt_answer(model, tokenizer, q, device)
                print(f"  [{q}] -> {ans}", flush=True)

            if not len(val_ds) or val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    out_ckpt,
                    model,
                    config,
                    mode="turkish_polish",
                    step=prev_step + step,
                    best_val_loss=best_val_loss,
                    tokenizer=tokenizer, training=training_state(optimizer, scaler),
                )
                print(f"  -> En iyi Türkçe model kaydedildi: {out_ckpt} (val_loss={best_val_loss:.4f})", flush=True)

    return {
        "best_val_loss": best_val_loss,
        "train_samples": len(train_ds),
        "clean_wiki_used": len(clean_wiki),
        "hf_turkish_used": len(hf_convs),
        "checkpoint": str(out_ckpt),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KedyAI Türkçe dil genişletme ve temiz sohbet cilası")
    parser.add_argument("--checkpoint", default="checkpoints/wiki/checkpoint.pt", help="Mevcut checkpoint yolu")
    parser.add_argument("--tokenizer", default="checkpoints/wiki/tokenizer.json", help="Mevcut tokenizer yolu")
    parser.add_argument("--out-dir", default="checkpoints/wiki", help="Kaydedilecek çıktı klasörü")
    parser.add_argument("--base-chat", default="data/sample_chat.jsonl", help="Temel günlük Türkçe sohbet dosyası")
    parser.add_argument("--wiki-sft", default="checkpoints/wiki/wiki_sft.jsonl", help="Vikipedi Q&A havuzu")
    parser.add_argument("--steps", type=int, default=1200, help="Cila eğitim adımı")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch boyutu")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradyan biriktirme")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Öğrenme hızı")
    parser.add_argument("--eval-interval", type=int, default=150, help="Önizleme ve kayıt aralığı")
    parser.add_argument("--base-chat-repeat", type=int, default=12, help="Günlük Türkçe sohbet ağırlık çarpanı")
    parser.add_argument("--max-clean-wiki", type=int, default=1500, help="Kullanılacak temiz Vikipedi Q&A sayısı")
    parser.add_argument("--use-hf-turkish", action="store_true", help="Açık Türkçe HuggingFace verisi de ekle")
    parser.add_argument("--max-hf-samples", type=int, default=6000, help="HF Türkçe verisinden alınacak örnek sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    res = polish_turkish_model(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        out_dir=args.out_dir,
        base_chat=args.base_chat,
        wiki_sft=args.wiki_sft,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        eval_interval=args.eval_interval,
        base_chat_repeat=args.base_chat_repeat,
        max_clean_wiki=args.max_clean_wiki,
        use_hf_turkish=args.use_hf_turkish,
        max_hf_samples=args.max_hf_samples,
        seed=args.seed,
    )
    print("\n=== Türkçe Dil Cilası Özeti ===", flush=True)
    for k, v in res.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
