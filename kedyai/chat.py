"""Eğitilmiş KedyAI modeliyle terminal üzerinden etkileşimli sohbet arayüzü.

Örnek kullanım:
    python -m kedyai.chat --checkpoint checkpoints/checkpoint.pt --tokenizer checkpoints/tokenizer.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from kedyai.dataset import format_chat_prompt
from kedyai.model import KedyConfig, KedyLLM
from kedyai.tokenizer import ByteBPETokenizer, EOS_ID, load_tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

DEFAULT_SYSTEM = (
    "Sen KedyAI adlı, sıfırdan geliştirilmiş yardımsever ve samimi bir Türkçe yapay zeka asistanısın."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KedyAI etkileşimli terminal sohbeti")
    parser.add_argument("--checkpoint", default="checkpoints/checkpoint.pt", help="Model checkpoint yolu")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json", help="Tokenizer JSON yolu")
    parser.add_argument("--system", default=DEFAULT_SYSTEM, help="Sistem rolü talimatı")
    parser.add_argument("--temperature", type=float, default=0.7, help="Üretim sıcaklığı (0=deterministik)")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K filtreleme değeri")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P (nucleus) eşiği")
    parser.add_argument("--max-tokens", type=int, default=96, help="Maksimum yeni token sayısı")
    return parser.parse_args(argv)


def _trim_history_to_fit(
    system_prompt: str,
    history: list[dict[str, str]],
    tokenizer: ByteBPETokenizer,
    max_prompt_tokens: int,
) -> list[int]:
    """Konuşma geçmişini bağlam penceresine (max_seq_len - max_tokens) sığacak şekilde kırpar."""
    while True:
        messages = [{"role": "system", "content": system_prompt}, *history]
        prompt_text = format_chat_prompt(messages, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(prompt_text, allow_special=True)
        if len(prompt_ids) <= max_prompt_tokens or len(history) <= 1:
            if len(prompt_ids) > max_prompt_tokens:
                return prompt_ids[-max_prompt_tokens:]
            return prompt_ids
        # En eski kullanıcı/asistan mesaj çiftini kaldır
        if len(history) >= 2 and history[0]["role"] == "user" and history[1]["role"] == "assistant":
            history.pop(0)
            history.pop(0)
        else:
            history.pop(0)


def generate_reply(
    model: KedyLLM,
    tokenizer: ByteBPETokenizer,
    system_prompt: str,
    history: list[dict[str, str]],
    device: torch.device,
    temperature: float,
    top_k: int,
    top_p: float,
    max_tokens: int,
) -> str:
    max_prompt_tokens = max(16, model.config.max_seq_len - max_tokens)
    prompt_ids = _trim_history_to_fit(system_prompt, history, tokenizer, max_prompt_tokens)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out = model.generate(
        idx,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=1.1,
        eos_id=EOS_ID,
    )
    gen_ids = out[0, len(prompt_ids) :].tolist()
    if EOS_ID in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(EOS_ID)]
    return tokenizer.decode(gen_ids, skip_special=True).strip()


def load_model_and_tokenizer(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    device: torch.device,
):
    tokenizer = load_tokenizer(tokenizer_path)
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    from kedyai.train import verify_tokenizer
    verify_tokenizer(ckpt, tokenizer)
    config = KedyConfig(**ckpt["config"])
    model = KedyLLM(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, tokenizer


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device)
    print("==============================================")
    print("  KedyAI Sohbet Arayüzüne Hoş Geldin!")
    print(f"  Cihaz: {device} | Parametre: {model.num_parameters():,}")
    print("  Komutlar: /sifirla  /cikis  /yardim")
    print("==============================================")

    history: list[dict[str, str]] = []

    while True:
        try:
            user_text = input("\nSen: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGörüşmek üzere!")
            break

        if not user_text:
            continue

        cmd = user_text.lower()
        if cmd == "/cikis":
            print("Görüşmek üzere!")
            break
        if cmd == "/sifirla":
            history.clear()
            print("KedyAI: Sohbet geçmişi sıfırlandı.")
            continue
        if cmd == "/yardim":
            print("Komutlar:")
            print("  /sifirla  - Konuşma geçmişini temizler")
            print("  /cikis    - Sohbetten çıkar")
            print("  /yardim   - Bu yardımı gösterir")
            continue

        history.append({"role": "user", "content": user_text})
        reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            system_prompt=args.system,
            history=history,
            device=device,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )
        print(f"KedyAI: {reply}")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
