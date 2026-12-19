"""KedyAI Coder (QLoRA) için yerel, çevrimdışı terminal sohbet arayüzü.

Gereksinimler (yalnızca KedyAI Coder için ek kurulum):
    pip install transformers peft accelerate bitsandbytes

Örnek kullanım:
    python -m kedyai.coder_chat --adapter checkpoints/kedyai_coder_lora
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEFAULT_CODER_SYSTEM = (
    "Sen KedyAI Coder adlı, Türkçe konuşan ve temiz, anlaşılır, çalışır kod yazan "
    "uzman bir yapay zeka yazılım asistanısın."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KedyAI Coder (QLoRA) yerel sohbet arayüzü")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Temel HuggingFace model adı veya yerel yol")
    parser.add_argument("--adapter", default="checkpoints/kedyai_coder_lora", help="Eğitilmiş LoRA adaptör klasörü")
    parser.add_argument("--system", default=DEFAULT_CODER_SYSTEM, help="Sistem talimatı")
    parser.add_argument("--temperature", type=float, default=0.3, help="Üretim sıcaklığı")
    parser.add_argument("--max-tokens", type=int, default=512, help="Maksimum yeni token sayısı")
    parser.add_argument("--offline", action="store_true", help="Yalnızca yerel önbellekten (internetsiz) yükle")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    adapter_dir = Path(args.adapter)
    if not adapter_dir.exists():
        raise SystemExit(
            f"LoRA adaptör klasörü bulunamadı: {adapter_dir}\n"
            "Önce notebooks/kedyai_coder_lora.ipynb ile eğitip GitHub 'coder-lora' dalından indir."
        )

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            f"Eksik paket: {exc}\n"
            "Kurmak için:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install transformers peft accelerate bitsandbytes"
        ) from exc

    use_cuda = torch.cuda.is_available()
    load_kwargs: dict = {
        "local_files_only": args.offline,
    }

    if use_cuda:
        try:
            from transformers import BitsAndBytesConfig

            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["device_map"] = "auto"
        except Exception:
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float32

    print(f"KedyAI Coder yükleniyor ({'CUDA' if use_cuda else 'CPU'})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), local_files_only=args.offline)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    print("==============================================")
    print("  KedyAI Coder Hazır! (Komutlar: /sifirla /cikis)")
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
        if user_text.lower() == "/cikis":
            print("Görüşmek üzere!")
            break
        if user_text.lower() == "/sifirla":
            history.clear()
            print("KedyAI Coder: Sohbet geçmişi sıfırlandı.")
            continue

        history.append({"role": "user", "content": user_text})
        messages = [{"role": "system", "content": args.system}, *history[-6:]]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        print(f"\nKedyAI Coder:\n{reply}")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
