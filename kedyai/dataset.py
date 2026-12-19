"""KedyAI veri seti sınıfları ve sohbet şablonu yardımcıları.

İki aşamalı LLM eğitimini destekler:
1) PretrainDataset: Ham Türkçe metinlerden sonraki token tahmini (Next-Token Prediction).
2) ChatSFTDataset: JSONL sohbet örneklerinden yalnızca asistan cevaplarını öğreten
   (user/system kısımları -100 ile maskelenmiş) ince ayar veri seti.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from kedyai.tokenizer import ByteBPETokenizer, EOS_ID, PAD_ID

ROLE_TOKENS: dict[str, str] = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}


def format_chat_prompt(
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """Mesaj listesini KedyAI özel token formatına çevirir."""
    parts: list[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        role_tok = ROLE_TOKENS.get(role)
        if role_tok is None:
            raise ValueError(f"Desteklenmeyen rol: {role}")
        parts.append(f"{role_tok}{content}<|eos|>")
    if add_generation_prompt:
        parts.append("<|assistant|>")
    return "".join(parts)


class PretrainDataset(Dataset):
    """Ham metin dosyasından (seq_len uzunluğunda) kayan pencere (x, y) üretir."""

    def __init__(
        self,
        tokens: list[int],
        seq_len: int,
        stride: int | None = None,
    ) -> None:
        self.tokens = tokens
        self.seq_len = seq_len
        self.stride = stride if stride is not None else seq_len
        if len(tokens) < 2:
            raise ValueError("Ön-eğitim için en az 2 token gereklidir.")

        if len(tokens) <= seq_len:
            self.starts = [0]
            self.pad_short = True
        else:
            max_start = len(tokens) - seq_len - 1
            self.starts = list(range(0, max_start + 1, self.stride))
            if self.starts[-1] != max_start:
                self.starts.append(max_start)
            self.pad_short = False

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        tokenizer: ByteBPETokenizer,
        seq_len: int,
        stride: int | None = None,
    ) -> PretrainDataset:
        """UTF-8 metin dosyasını okuyup paragrafları <|eos|> ile birleştirerek yükler."""
        text = Path(path).read_text(encoding="utf-8")
        tokens = cls.encode_corpus(text, tokenizer)
        return cls(tokens=tokens, seq_len=seq_len, stride=stride)

    @staticmethod
    def encode_corpus(text: str, tokenizer: ByteBPETokenizer) -> list[int]:
        """Ham metni boş satırlara göre ayırıp <|eos|> ile bağlayarak token listesi üretir."""
        tokens: list[int] = []
        blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
        if not blocks:
            blocks = [text.strip()] if text.strip() else []
        for block in blocks:
            encoded = tokenizer.encode(block, allow_special=False)
            if encoded:
                tokens.extend(encoded)
                tokens.append(EOS_ID)
        return tokens

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        if self.pad_short:
            chunk = self.tokens[start : start + self.seq_len + 1]
            x_ids = chunk[:-1]
            y_ids = chunk[1:]
            pad_len = self.seq_len - len(x_ids)
            if pad_len > 0:
                x_ids = x_ids + [PAD_ID] * pad_len
                y_ids = y_ids + [-100] * pad_len
        else:
            x_ids = self.tokens[start : start + self.seq_len]
            y_ids = self.tokens[start + 1 : start + self.seq_len + 1]
        return (
            torch.tensor(x_ids, dtype=torch.long),
            torch.tensor(y_ids, dtype=torch.long),
        )


class ChatSFTDataset(Dataset):
    """JSONL sohbet verisi; yalnızca asistan cevapları (ve bitiş <|eos|>) kayıp hesabına girer."""

    def __init__(
        self,
        samples: list[tuple[list[int], list[int]]],
    ) -> None:
        self.samples = samples

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        tokenizer: ByteBPETokenizer,
        max_seq_len: int,
    ) -> ChatSFTDataset:
        """Her satırı {"messages": [{"role": ..., "content": ...}, ...]} olan JSONL dosyasını okur."""
        records: list[list[dict[str, str]]] = []
        with open(Path(path), "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                item = json.loads(raw)
                messages = item.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError(f"Satır {line_no}: geçerli 'messages' listesi bulunamadı.")
                records.append(messages)
        return cls.from_messages(records, tokenizer, max_seq_len)

    @classmethod
    def from_messages(
        cls,
        conversations: list[list[dict[str, str]]],
        tokenizer: ByteBPETokenizer,
        max_seq_len: int,
    ) -> ChatSFTDataset:
        """Mesaj listelerini tokenlaştırır; system/user tokenlarını -100 ile maskeler."""
        samples: list[tuple[list[int], list[int]]] = []
        for messages in conversations:
            ids: list[int] = []
            is_assistant_target: list[bool] = []

            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                role_tok = ROLE_TOKENS.get(role)
                if role_tok is None:
                    raise ValueError(f"Desteklenmeyen rol: {role}")

                header_ids = tokenizer.encode(role_tok, allow_special=True)
                content_ids = tokenizer.encode(content, allow_special=False)
                end_ids = [EOS_ID]

                if role == "assistant":
                    # Rol başlığı maskeli (modeli asistan başlangıcından sonra tahmin etmeye eğitiriz)
                    ids.extend(header_ids)
                    is_assistant_target.extend([False] * len(header_ids))
                    # Asistan cevabı ve bitiş <|eos|> tokenı gerçek hedef
                    ids.extend(content_ids)
                    is_assistant_target.extend([True] * len(content_ids))
                    ids.extend(end_ids)
                    is_assistant_target.extend([True] * len(end_ids))
                else:
                    turn_ids = header_ids + content_ids + end_ids
                    ids.extend(turn_ids)
                    is_assistant_target.extend([False] * len(turn_ids))

            # Bir sonraki token tahmini için max_seq_len + 1 kadar kırp
            ids = ids[: max_seq_len + 1]
            is_assistant_target = is_assistant_target[: max_seq_len + 1]

            if len(ids) < 2:
                continue

            x_ids = ids[:-1]
            y_ids = [
                tok_id if is_tgt else -100
                for tok_id, is_tgt in zip(ids[1:], is_assistant_target[1:])
            ]

            # Hedef tokenı hiç kalmayan örnekleri atla (NaN kaybını önler)
            if not any(t != -100 for t in y_ids):
                continue

            pad_len = max_seq_len - len(x_ids)
            if pad_len > 0:
                x_ids = x_ids + [PAD_ID] * pad_len
                y_ids = y_ids + [-100] * pad_len

            samples.append((x_ids, y_ids))

        return cls(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x_ids, y_ids = self.samples[idx]
        return (
            torch.tensor(x_ids, dtype=torch.long),
            torch.tensor(y_ids, dtype=torch.long),
        )
