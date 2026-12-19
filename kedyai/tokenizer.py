"""Sıfırdan yazılmış Byte-Level BPE (Byte Pair Encoding) Tokenizer.

Türkçe karakterler (ç, ğ, ı, İ, ö, ş, ü) dahil tüm Unicode metinleri
ham UTF-8 baytları (6..261) üzerinden kayıpsız işler; bu yüzden <unk>
(bilinmeyen token) hatası hiç oluşmaz.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Sabit özel tokenlar (0..5)
SPECIAL_TOKENS: list[str] = [
    "<|pad|>",       # 0: Dolgu (padding) tokenı
    "<|bos|>",       # 1: Metin başlangıcı (beginning of sequence)
    "<|eos|>",       # 2: Metin / cevap sonu (end of sequence)
    "<|system|>",    # 3: Sistem rolü başlangıcı
    "<|user|>",      # 4: Kullanıcı rolü başlangıcı
    "<|assistant|>", # 5: Asistan rolü başlangıcı
]

SPECIAL_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
PAD_ID: int = SPECIAL_TO_ID["<|pad|>"]
BOS_ID: int = SPECIAL_TO_ID["<|bos|>"]
EOS_ID: int = SPECIAL_TO_ID["<|eos|>"]
SYSTEM_ID: int = SPECIAL_TO_ID["<|system|>"]
USER_ID: int = SPECIAL_TO_ID["<|user|>"]
ASSISTANT_ID: int = SPECIAL_TO_ID["<|assistant|>"]

BYTE_OFFSET: int = len(SPECIAL_TOKENS)  # 6
NUM_BYTES: int = 256
MERGE_START_ID: int = BYTE_OFFSET + NUM_BYTES  # 262

# Özel tokenları atomik olarak ayırmak için regex
_SPECIAL_PATTERN = re.compile(
    "(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")"
)

# Temiz birleştirmeler için ön-parçalama regex'i:
# boşluk+harf, rakamlar, noktalama işaretleri ve satır sonlarını ayırır.
_PRETOKEN_PATTERN = re.compile(
    r" ?[a-zA-ZçğıİöşüÇĞÖŞÜ]+| ?\d+| ?[^\sa-zA-ZçğıİöşüÇĞÖŞÜ\d]+|\s+"
)


def _merge_pair_in_seq(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Bir token dizisi içinde verilen bitişik çifti yeni token ID'si ile birleştirir."""
    a, b = pair
    n = len(seq)
    if n < 2:
        return seq
    out: list[int] = []
    i = 0
    while i < n:
        if i < n - 1 and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer:
    """Sıfırdan eğitim, kodlama, çözme ve kaydetme destekli Byte-Level BPE."""

    def __init__(self) -> None:
        self.special_tokens: list[str] = list(SPECIAL_TOKENS)
        self.special_to_id: dict[str, int] = dict(SPECIAL_TO_ID)
        # merges: (token_a, token_b) -> yeni_token_id
        self.merges: dict[tuple[int, int], int] = {}
        # Hızlı çözümleme için ID -> ham bayt dizisi tablosu
        self._id_to_bytes: dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(NUM_BYTES)
        }

    @property
    def vocab_size(self) -> int:
        """Toplam sözlük boyutu (özel tokenlar + 256 bayt + öğrenilen birleştirmeler)."""
        return MERGE_START_ID + len(self.merges)

    def _rebuild_id_to_bytes(self) -> None:
        """Birleştirme kurallarından ID -> bytes tablosunu yeniden oluşturur."""
        id_to_bytes: dict[int, bytes] = {
            BYTE_OFFSET + b: bytes([b]) for b in range(NUM_BYTES)
        }
        for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            id_to_bytes[new_id] = id_to_bytes[a] + id_to_bytes[b]
        self._id_to_bytes = id_to_bytes

    def train(
        self,
        texts: list[str],
        vocab_size: int = 1024,
        min_frequency: int = 2,
    ) -> None:
        """Verilen metin listesi üzerinde Byte-Level BPE birleştirme kurallarını eğitir."""
        if vocab_size < MERGE_START_ID:
            raise ValueError(
                f"vocab_size en az {MERGE_START_ID} olmalıdır (6 özel token + 256 bayt)."
            )

        # Ön-parçalanmış benzersiz parçaların sıklığını saymak eğitimi ciddi hızlandırır.
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            if not text:
                continue
            for span in _SPECIAL_PATTERN.split(text):
                if not span or span in self.special_to_id:
                    continue
                for chunk in _PRETOKEN_PATTERN.findall(span):
                    byte_ids = tuple(BYTE_OFFSET + b for b in chunk.encode("utf-8"))
                    if byte_ids:
                        chunk_counts[byte_ids] += 1

        self.merges = {}
        num_merges = vocab_size - MERGE_START_ID

        for i in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for seq, freq in chunk_counts.items():
                if len(seq) < 2:
                    continue
                for j in range(len(seq) - 1):
                    pair_counts[(seq[j], seq[j + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_frequency:
                break

            new_id = MERGE_START_ID + i
            self.merges[best_pair] = new_id

            # Yeni birleştirmeyi tüm benzersiz parça tablosuna uygula
            new_chunk_counts: Counter[tuple[int, ...]] = Counter()
            for seq, freq in chunk_counts.items():
                merged = _merge_pair_in_seq(seq, best_pair, new_id)
                new_chunk_counts[merged] += freq
            chunk_counts = new_chunk_counts

        self._rebuild_id_to_bytes()

    def _encode_bytes_span(self, text: str) -> list[int]:
        """Özel token içermeyen düz metni BPE kurallarıyla token ID'lerine çevirir."""
        if not text:
            return []
        ids: list[int] = []
        for chunk in _PRETOKEN_PATTERN.findall(text):
            seq = [BYTE_OFFSET + b for b in chunk.encode("utf-8")]
            # Öncelik sırasına göre (en düşük birleştirme ID'si önce) uygula
            while len(seq) >= 2:
                best_pair: tuple[int, int] | None = None
                best_id: int | None = None
                for j in range(len(seq) - 1):
                    pair = (seq[j], seq[j + 1])
                    merged_id = self.merges.get(pair)
                    if merged_id is not None and (best_id is None or merged_id < best_id):
                        best_pair = pair
                        best_id = merged_id
                if best_pair is None or best_id is None:
                    break
                seq = list(_merge_pair_in_seq(tuple(seq), best_pair, best_id))
            ids.extend(seq)
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Metni token ID listesine dönüştürür."""
        if not text:
            return []
        if not allow_special:
            return self._encode_bytes_span(text)

        ids: list[int] = []
        for part in _SPECIAL_PATTERN.split(text):
            if not part:
                continue
            special_id = self.special_to_id.get(part)
            if special_id is not None:
                ids.append(special_id)
            else:
                ids.extend(self._encode_bytes_span(part))
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        """Token ID listesini tekrar UTF-8 metne dönüştürür."""
        if not ids:
            return ""
        chunks: list[bytes] = []
        out_parts: list[str] = []

        def _flush_bytes() -> None:
            if chunks:
                out_parts.append(b"".join(chunks).decode("utf-8", errors="replace"))
                chunks.clear()

        for tok_id in ids:
            if 0 <= tok_id < BYTE_OFFSET:
                if not skip_special:
                    _flush_bytes()
                    out_parts.append(self.special_tokens[tok_id])
            else:
                raw = self._id_to_bytes.get(tok_id)
                if raw is not None:
                    chunks.append(raw)

        _flush_bytes()
        return "".join(out_parts)

    def save(self, path: str | Path) -> None:
        """Tokenizer'ı UTF-8 JSON dosyası olarak kaydeder."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "kedyai_byte_bpe",
            "version": 1,
            "special_tokens": self.special_tokens,
            "merges": [
                [a, b, new_id]
                for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1])
            ],
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        """UTF-8 JSON dosyasından eğitilmiş tokenizer'ı yükler."""
        with open(Path(path), "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls()
        if payload.get("special_tokens") != SPECIAL_TOKENS:
            raise ValueError("Özel token tanımları beklenen KedyAI formatıyla uyuşmuyor.")
        tok.merges = {
            (int(a), int(b)): int(new_id) for a, b, new_id in payload.get("merges", [])
        }
        tok._rebuild_id_to_bytes()
        return tok
