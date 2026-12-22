"""KedyAI eğitim betiği: Ön-eğitim (pretrain) ve Sohbet İnce Ayarı (SFT).

Örnek kullanım:
    python -m kedyai.train --mode pretrain --size nano --data data/sample_pretrain.txt --steps 200
    python -m kedyai.train --mode sft --data data/sample_chat.jsonl --resume checkpoints/checkpoint.pt --steps 200
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from kedyai.dataset import ChatSFTDataset, PretrainDataset, format_chat_prompt
from kedyai.model import KedyConfig, KedyLLM
from kedyai.tokenizer import ByteBPETokenizer, EOS_ID, PretrainedGPT2Tokenizer, load_tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int) -> float:
    """Doğrusal ısınma (warmup) + kosinüs azalma (cosine decay) öğrenme hızı planı."""
    min_lr = max_lr * 0.1
    if total_steps <= 1:
        return max_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def _extract_texts_for_tokenizer(data_path: Path, mode: str) -> list[str]:
    if mode == "pretrain":
        return [data_path.read_text(encoding="utf-8")]
    texts: list[str] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            for msg in item.get("messages", []):
                content = msg.get("content", "")
                if content:
                    texts.append(content)
    return texts


def split_dataset(dataset, seed: int):
    """Keep the held-out token range disjoint, even with overlapping windows."""
    if isinstance(dataset, PretrainDataset):
        n = len(dataset.tokens)
        if n < 4:
            return dataset, Subset(dataset, [])
        cut = min(n - 2, max(2, round(n * 0.9)))
        return tuple(PretrainDataset(part, dataset.seq_len, dataset.stride)
                     for part in (dataset.tokens[:cut], dataset.tokens[cut:]))
    groups = {}
    for i in range(len(dataset)):
        key = tuple(dataset.samples[i][0]) if isinstance(dataset, ChatSFTDataset) else i
        groups.setdefault(key, []).append(i)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    count = max(1, round(len(keys) * .1)) if len(keys) > 1 else 0
    return tuple(Subset(dataset, [i for k in part for i in groups[k]])
                 for part in (keys[count:], keys[:count]))


def tokenizer_id(tok):
    import hashlib
    payload = (["byte", sorted(tok.merges.items())] if isinstance(tok, ByteBPETokenizer)
               else ["gpt2", tok.encoder, tok._merges_list])
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def verify_tokenizer(ckpt, tok):
    import warnings
    if ckpt["config"]["vocab_size"] != tok.vocab_size:
        raise ValueError("Tokenizer sözlük boyutu uyuşmuyor")
    if not ckpt.get("tokenizer_id"):
        warnings.warn("Eski checkpoint: tokenizer kimliği doğrulanamadı", stacklevel=2)
    elif ckpt["tokenizer_id"] != tokenizer_id(tok):
        raise ValueError("Checkpoint ile tokenizer kimliği uyuşmuyor")


def restore_optimizer(optimizer, scaler, state):
    if not state or not state.get("optimizer"):
        return
    fused = optimizer.param_groups[0]["fused"]
    optimizer.load_state_dict(state["optimizer"])
    for group in optimizer.param_groups:
        group["fused"] = fused
    if scaler.is_enabled() and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])


def training_state(optimizer, scaler):
    return {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}


def infinite_batches(loader: DataLoader):
    """DataLoader bittiğinde yeni epoch ile sonsuz akış sağlar."""
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def evaluate(
    model: KedyLLM,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_batches: int = 20,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    count = 0
    try:
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
            if loss is not None and not torch.isnan(loss):
                total_loss += float(loss.item())
                count += 1
    finally:
        if was_training:
            model.train()
    return total_loss / count if count else float("nan")


@torch.no_grad()
def sample_preview(
    model: KedyLLM,
    tokenizer: ByteBPETokenizer,
    mode: str,
    device: torch.device,
) -> str:
    """Eğitim sırasında modelin gelişimini görmek için kısa bir Türkçe örnek üretir."""
    if mode == "sft":
        prompt = format_chat_prompt(
            [
                {
                    "role": "system",
                    "content": "Sen KedyAI adlı, sıfırdan geliştirilmiş yardımsever ve samimi bir Türkçe yapay zeka asistanısın.",
                },
                {"role": "user", "content": "Sen kimsin?"},
            ],
            add_generation_prompt=True,
        )
    else:
        prompt = "Yapay zeka,"

    prompt_ids = tokenizer.encode(prompt, allow_special=True)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=48,
        temperature=0.7,
        top_k=30,
        top_p=0.9,
        repetition_penalty=1.1,
        eos_id=EOS_ID,
    )
    gen_ids = out[0, len(prompt_ids) :].tolist()
    if EOS_ID in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(EOS_ID)]
    text = tokenizer.decode(gen_ids, skip_special=True).strip()
    return text.replace("\n", " ")


def build_optimizer(model: KedyLLM, lr: float) -> torch.optim.AdamW:
    """Weight decay'i yalnızca 2B+ ağırlık matrislerine uygular; norm/vektörlere uygulamaz."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        fused=next(model.parameters()).is_cuda,
        betas=(0.9, 0.95),
    )


def save_checkpoint(
    path: Path,
    model: KedyLLM,
    config: KedyConfig,
    mode: str,
    step: int,
    best_val_loss: float,
    *, tokenizer=None, training=None, progress=None,
) -> None:
    """Checkpoint'i geçici dosyaya yazıp atomik olarak değiştirir (yarım dosya okunmasını önler)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_dict(),
            "mode": mode,
            "step": step,
            "best_val_loss": best_val_loss,
            "tokenizer_id": tokenizer_id(tokenizer) if tokenizer is not None else None,
            "training": training or {},
            "progress": progress or {},
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KedyAI eğitim betiği (pretrain / sft)")
    parser.add_argument("--mode", choices=["pretrain", "sft"], required=True, help="Eğitim modu")
    parser.add_argument(
        "--size",
        choices=["nano", "micro", "small"],
        default="nano",
        help="Model boyutu preset'i (yeni model oluştururken)",
    )
    parser.add_argument("--data", required=True, help="Eğitim verisi yolu (.txt veya .jsonl)")
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer JSON yolu (yoksa veriden eğitilip out-dir/tokenizer.json olarak kaydedilir)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=1024,
        help="Yeni tokenizer eğitilirken hedef sözlük boyutu",
    )
    parser.add_argument(
        "--hf-tokenizer",
        default=None,
        help="Hazır HuggingFace GPT-2 BPE tokenizer reposu (örn: ytu-ce-cosmos/turkish-gpt2)",
    )
    parser.add_argument("--steps", type=int, default=200, help="Toplam optimizasyon adımı")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch boyutu")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradyan biriktirme adımı")
    parser.add_argument("--lr", type=float, default=None, help="Tepe öğrenme hızı (varsayılan moda göre)")
    parser.add_argument("--eval-interval", type=int, default=25, help="Değerlendirme ve önizleme aralığı")
    parser.add_argument("--resume", default=None, help="Devam edilecek checkpoint.pt yolu")
    parser.add_argument("--out-dir", default="checkpoints", help="Çıktı klasörü")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    data_path = Path(args.data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    print(f"Cihaz: {device} | Mod: {args.mode} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'})")

    # Tokenizer yükle veya sıfırdan eğit
    tok_path: Path
    if args.tokenizer:
        tok_path = Path(args.tokenizer)
    else:
        default_tok = out_dir / "tokenizer.json"
        resume_tok = Path(args.resume).parent / "tokenizer.json" if args.resume else None
        tok_path = resume_tok if resume_tok is not None else default_tok

    if tok_path.exists():
        tokenizer = load_tokenizer(tok_path)
        print(f"Tokenizer yüklendi: {tok_path} (sözlük boyutu: {tokenizer.vocab_size})")
    else:
        if args.resume:
            raise FileNotFoundError(
                f"Checkpoint devamı/SFT için tokenizer dosyası bulunamadı: {tok_path}"
            )
        if args.hf_tokenizer:
            print(f"Hazır HuggingFace tokenizer indiriliyor: {args.hf_tokenizer} ...")
            tokenizer = PretrainedGPT2Tokenizer.from_huggingface(args.hf_tokenizer)
        else:
            print(f"Yeni Byte-Level BPE tokenizer eğitiliyor (hedef: {args.vocab_size})...")
            texts = _extract_texts_for_tokenizer(data_path, args.mode)
            tokenizer = ByteBPETokenizer()
            tokenizer.train(texts, vocab_size=args.vocab_size, min_frequency=2)
        saved_tok = out_dir / "tokenizer.json"
        tokenizer.save(saved_tok)
        print(f"Tokenizer kaydedildi: {saved_tok} (gerçek sözlük boyutu: {tokenizer.vocab_size})")

    # Model oluştur veya checkpoint'ten yükle
    if args.resume:
        ckpt = torch.load(Path(args.resume), map_location="cpu", weights_only=True)
        config = KedyConfig(**ckpt["config"])
        verify_tokenizer(ckpt, tokenizer)
        model = KedyLLM(config).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(
            f"Checkpoint yüklendi: {args.resume} (önceki mod: {ckpt.get('mode')}, adım: {ckpt.get('step')})"
        )
    else:
        config = KedyConfig.from_preset(args.size, vocab_size=tokenizer.vocab_size)
        model = KedyLLM(config).to(device)
        print(f"Yeni model oluşturuldu: size={args.size} | parametre={model.num_parameters():,}")

    output_tok = out_dir / "tokenizer.json"
    if output_tok.exists() and tokenizer_id(load_tokenizer(output_tok)) != tokenizer_id(tokenizer):
        raise ValueError("Çıktı klasöründeki tokenizer farklı. Boş bir klasör seçin.")
    if not output_tok.exists():
        tokenizer.save(output_tok)
    # Veri setini yükle
    if args.mode == "pretrain":
        stride = max(1, config.max_seq_len // 2)
        full_dataset = PretrainDataset.from_file(data_path, tokenizer, config.max_seq_len, stride=stride)
    else:
        full_dataset = ChatSFTDataset.from_file(data_path, tokenizer, config.max_seq_len)

    if len(full_dataset) == 0:
        raise ValueError("Eğitim veri seti boş! Veri dosyasını ve max_seq_len ayarını kontrol edin.")

    train_ds, val_ds = split_dataset(full_dataset, seed=args.seed)
    print(f"Veri örnekleri -> eğitim: {len(train_ds)} | doğrulama: {len(val_ds)} | seq_len: {config.max_seq_len}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=device.type == "cuda")
    train_iter = infinite_batches(train_loader)

    max_lr = args.lr if args.lr is not None else (5e-4 if args.mode == "pretrain" else 2e-4)
    warmup_steps = max(1, min(50, args.steps // 10))
    optimizer = build_optimizer(model, max_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    same_phase = args.resume and ckpt.get("mode") == args.mode
    offset = int(ckpt["step"]) if same_phase else 0
    if same_phase:
        restore_optimizer(optimizer, scaler, ckpt.get("training"))
    best_val_loss = float("inf")
    ckpt_path = out_dir / "checkpoint.pt"
    tokens_processed = 0
    t_start = time.perf_counter()

    model.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1, args.steps, max_lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            x, y = next(train_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            tokens_processed += int(x.numel())

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / args.grad_accum

            step_loss += loss.detach() / args.grad_accum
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

        should_eval = step == 1 or step % args.eval_interval == 0 or step == args.steps
        if should_eval:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            tok_per_sec = tokens_processed / elapsed
            val_loss = evaluate(model, val_loader, device, use_amp, amp_dtype)
            sample = sample_preview(model, tokenizer, args.mode, device)
            print(
                f"Adım {step:4d}/{args.steps} | lr: {lr:.2e} | "
                f"train_loss: {step_loss:.4f} | val_loss: {val_loss:.4f} | "
                f"{tok_per_sec:,.0f} tok/sn"
            )
            print(f"  Önizleme: {sample}")

            if not len(val_ds) or val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(ckpt_path, model, config, args.mode, offset + step, best_val_loss,
                                tokenizer=tokenizer, training=training_state(optimizer, scaler))
                print(f"  -> En iyi checkpoint kaydedildi: {ckpt_path} (val_loss={best_val_loss:.4f})")

    # Son durumu da ayrı olarak kaydet
    final_path = out_dir / "checkpoint_last.pt"
    save_checkpoint(final_path, model, config, args.mode, offset + args.steps, best_val_loss,
                    tokenizer=tokenizer, training=training_state(optimizer, scaler))
    print(f"Eğitim tamamlandı! En iyi val_loss: {best_val_loss:.4f} | Kayıt: {ckpt_path}")


if __name__ == "__main__":
    main()
