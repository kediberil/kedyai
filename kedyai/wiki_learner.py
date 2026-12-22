"""KedyAI Sürekli Türkçe Vikipedi Öğrenme Motoru.

Canlı Türkçe Vikipedi API'sinden (`tr.wikipedia.org`) her turda daha önce
öğrenilmemiş yeni makaleler çeker, metni temizler, deneyim tekrarı (replay)
ile ön-eğitim yapar ve makale özetlerinden otomatik Türkçe soru-cevap (SFT)
örnekleri üreterek KedyAI'ya sürekli yeni bilgiler öğretir.

Örnek kullanım:
    python -m kedyai.wiki_learner --test-fetch --topics "yapay zeka,uzay,kediler"
    python -m kedyai.wiki_learner --size micro --rounds 10 --articles-per-round 15
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from kedyai.chat import DEFAULT_SYSTEM
from kedyai.code_stream import StarCoderStream, build_code_qa_records, format_code_for_pretrain
from kedyai.dataset import ChatSFTDataset, PretrainDataset, format_chat_prompt
from kedyai.model import KedyConfig, KedyLLM
from kedyai.tokenizer import ByteBPETokenizer, EOS_ID, PretrainedGPT2Tokenizer, load_tokenizer
from kedyai.train import (
    build_optimizer,
    evaluate,
    get_lr,
    infinite_batches,
    save_checkpoint,
    set_seed,
    split_dataset,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WIKI_API_URL = "https://tr.wikipedia.org/w/api.php"
WIKI_USER_AGENT = "KedyAI-WikiLearner/1.0 (https://github.com/kediberil/kedyai)"

# Makale sonundaki gürültülü bölümleri kesmek için başlıklar
_CUTOFF_HEADINGS = (
    "ayrıca bakınız",
    "kaynakça",
    "dış bağlantılar",
    "notlar",
    "dipnotlar",
    "kaynaklar",
    "ileri okuma",
)

_DISAMBIG_MARKERS = (
    "anlam ayrımı",
    "şu anlamlara gelebilir",
    "aşağıdaki anlamlara gelebilir",
)

# Türkçe Vikipedi'deki çok tekrarlı, düşük bilgi yoğunluklu köy/mahalle/taslak kalıpları
_LOW_VALUE_TITLE_MARKERS = (
    "listesi",
    "(mahalle)",
    "(köy)",
    "(ilçe)",
    "(anlam ayrımı)",
)

_LOW_VALUE_TEXT_MARKERS = (
    "ilçesine bağlı mahalle",
    "ilçesine bağlı bir mahalle",
    "ilçesine bağlı köy",
    "ilçesine bağlı bir köy",
    "ilçesine bağlı belde",
    "ilinin merkez ilçesine",
    "deniz seviyesinden ortalama yüksekliği",
    "ili merkez ilçesine bağlı",
)


def is_low_value_wiki_entry(title: str, text: str) -> bool:
    """Köy/mahalle taslakları, anlam ayrımı veya liste sayfaları gibi tekrarlı maddeleri eler."""
    t_low = (title or "").lower()
    if any(m in t_low for m in _DISAMBIG_MARKERS) or any(m in t_low for m in _LOW_VALUE_TITLE_MARKERS):
        return True
    head_low = (text or "")[:360].lower()
    if any(m in head_low for m in _DISAMBIG_MARKERS) or any(m in head_low for m in _LOW_VALUE_TEXT_MARKERS):
        return True
    return False


def clean_wiki_text(raw: str) -> str:
    """Ham Vikipedi düz metninden bölüm başlıklarını ve sonundaki kaynakça kısmını temizler."""
    if not raw:
        return ""

    kept_lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        # == Başlık == formatındaki satırları kontrol et
        heading_match = re.match(r"^=+\s*(.*?)\s*=+$", stripped)
        if heading_match:
            heading_name = heading_match.group(1).strip().lower()
            if any(cut in heading_name for cut in _CUTOFF_HEADINGS):
                break
            continue
        if stripped:
            kept_lines.append(stripped)
        elif kept_lines and kept_lines[-1] != "":
            kept_lines.append("")

    text = "\n".join(kept_lines).strip()
    # Paragrafları çift satır sonuyla düzenle, fazla boşlukları sadeleştir
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_summary(cleaned_text: str, max_chars: int = 380) -> str:
    """Temizlenmiş Vikipedi makalesinden soru-cevap için ilk 2-3 cümlelik özeti çıkarır."""
    if not cleaned_text:
        return ""
    first_para = cleaned_text.split("\n\n", 1)[0].replace("\n", " ").strip()
    if len(first_para) <= max_chars:
        return first_para

    # Cümle sınırlarına göre kes
    sentences = re.split(r"(?<=[.!?])\s+", first_para)
    chosen: list[str] = []
    total = 0
    for sent in sentences:
        if not sent:
            continue
        extra = len(sent) + (1 if chosen else 0)
        if chosen and total + extra > max_chars:
            break
        chosen.append(sent)
        total += extra
        if len(chosen) >= 3:
            break

    summary = " ".join(chosen).strip()
    if len(summary) > max_chars:
        cut = summary[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        summary = cut + "."
    return summary


def _wiki_api_get(params: dict[str, str | int], retries: int = 3) -> dict:
    """Türkçe Vikipedi MediaWiki API'sine güvenli GET isteği atar (geçici hatalarda tekrar dener)."""
    query = urllib.parse.urlencode(params)
    url = f"{WIKI_API_URL}?{query}"
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": WIKI_USER_AGENT,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Vikipedi API isteği başarısız oldu: {last_err}")


def _pages_to_articles(
    pages: dict,
    exclude_titles: set[str],
    min_chars: int,
    max_article_chars: int = 4500,
) -> list[dict]:
    articles: list[dict] = []
    for page in pages.values():
        if not isinstance(page, dict) or "missing" in page:
            continue
        title = str(page.get("title", "")).strip()
        if not title or title in exclude_titles:
            continue

        raw_extract = str(page.get("extract", ""))
        if not raw_extract or is_low_value_wiki_entry(title, raw_extract):
            continue

        cleaned = clean_wiki_text(raw_extract)
        if len(cleaned) < min_chars:
            continue
        if len(cleaned) > max_article_chars:
            cleaned = cleaned[:max_article_chars].rsplit("\n", 1)[0].strip()

        summary = extract_summary(cleaned)
        if len(summary) < 40:
            continue

        articles.append(
            {
                "pageid": int(page.get("pageid", 0)),
                "title": title,
                "text": cleaned,
                "summary": summary,
            }
        )
        exclude_titles.add(title)
    return articles


def fetch_random_articles(
    count: int,
    exclude_titles: set[str] | None = None,
    min_chars: int = 420,
    max_attempts: int = 12,
) -> list[dict]:
    """Türkçe Vikipedi'den rastgele, daha önce öğrenilmemiş temiz makaleler çeker."""
    seen = set(exclude_titles) if exclude_titles is not None else set()
    collected: list[dict] = []

    for _ in range(max_attempts):
        if len(collected) >= count:
            break
        batch_limit = min(20, max(10, (count - len(collected)) * 2))
        data = _wiki_api_get(
            {
                "action": "query",
                "generator": "random",
                "grnnamespace": 0,
                "grnlimit": batch_limit,
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": batch_limit,
                "format": "json",
            }
        )
        pages = data.get("query", {}).get("pages", {})
        fresh = _pages_to_articles(pages, seen, min_chars=min_chars)
        collected.extend(fresh)

    return collected[:count]


def fetch_topic_articles(
    topics: list[str],
    count: int,
    exclude_titles: set[str] | None = None,
    min_chars: int = 420,
    rng: random.Random | None = None,
) -> list[dict]:
    """Verilen konularda Türkçe Vikipedi araması yapar; eksik kalırsa rastgele makale ekler."""
    seen = set(exclude_titles) if exclude_titles is not None else set()
    clean_topics = [t.strip() for t in topics if t.strip()]
    if not clean_topics:
        return fetch_random_articles(count=count, exclude_titles=seen, min_chars=min_chars)

    rand = rng if rng is not None else random.Random()
    shuffled = list(clean_topics)
    rand.shuffle(shuffled)

    candidate_pageids: list[int] = []
    per_topic = max(6, min(20, (count * 2) // max(1, len(shuffled)) + 3))
    target_candidates = max(count * 3, count + 20)

    for pass_idx in range(2):
        if len(candidate_pageids) >= target_candidates:
            break
        for topic in shuffled:
            if len(candidate_pageids) >= target_candidates:
                break
            offset = rand.choice([0, 5, 10, 20, 35, 50]) if pass_idx == 0 else rand.choice([15, 30, 60, 90])
            search_data = _wiki_api_get(
                {
                    "action": "query",
                    "list": "search",
                    "srnamespace": 0,
                    "srsearch": topic,
                    "srlimit": per_topic,
                    "sroffset": offset,
                    "format": "json",
                }
            )
            hits = search_data.get("query", {}).get("search", [])
            for hit in hits:
                title = str(hit.get("title", "")).strip()
                pid = hit.get("pageid")
                if title and pid and title not in seen and int(pid) not in candidate_pageids:
                    candidate_pageids.append(int(pid))

    collected: list[dict] = []
    # MediaWiki extracts tek seferde en fazla 20 sayfa döndürür
    for i in range(0, len(candidate_pageids), 20):
        if len(collected) >= count:
            break
        chunk = candidate_pageids[i : i + 20]
        data = _wiki_api_get(
            {
                "action": "query",
                "pageids": "|".join(str(pid) for pid in chunk),
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": len(chunk),
                "format": "json",
            }
        )
        pages = data.get("query", {}).get("pages", {})
        fresh = _pages_to_articles(pages, seen, min_chars=min_chars)
        collected.extend(fresh)

    # Konu aramasından yeterli yeni makale çıkmadıysa rastgele makalelerle tamamla
    if len(collected) < count:
        needed = count - len(collected)
        collected.extend(fetch_random_articles(count=needed, exclude_titles=seen, min_chars=min_chars))

    return collected[:count]


def build_wiki_qa_records(
    articles: list[dict],
    system_prompt: str = DEFAULT_SYSTEM,
) -> list[dict]:
    """Çekilen Vikipedi makalelerinden otomatik Türkçe sohbet (SFT) soru-cevap çiftleri üretir."""
    records: list[dict] = []
    for art in articles:
        title = art["title"].strip()
        summary = art["summary"].strip()
        if not title or not summary:
            continue
        prompts = [
            f"{title} nedir?",
            f"{title} hakkında bilgi verir misin?",
        ]
        for q in prompts:
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": summary},
                    ]
                }
            )
    return records


def _load_learned_titles(log_path: Path) -> set[str]:
    titles: set[str] = set()
    if not log_path.exists():
        return titles
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                item = json.loads(raw)
                title = item.get("title")
                if title:
                    titles.add(str(title))
            except json.JSONDecodeError:
                continue
    return titles


def _load_jsonl_messages(path: Path) -> list[list[dict[str, str]]]:
    if not path.exists():
        return []
    conversations: list[list[dict[str, str]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            item = json.loads(raw)
            msgs = item.get("messages")
            if isinstance(msgs, list) and msgs:
                conversations.append(msgs)
    return conversations


def _train_phase(
    model: KedyLLM,
    dataset,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    seed: int,
    grad_accum: int = 1,
) -> tuple[float, float]:
    """Tek bir ön-eğitim veya SFT turunu (gradyan biriktirme destekli) çalıştırır."""
    if steps <= 0 or len(dataset) == 0:
        return 0.0, 0.0

    grad_accum = max(1, int(grad_accum))
    train_ds, val_ds = split_dataset(dataset, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=device.type == "cuda")
    train_iter = infinite_batches(train_loader)

    warmup_steps = max(1, min(20, steps // 10))
    optimizer = build_optimizer(model, lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    from kedyai.train import restore_optimizer, training_state
    key = "pretrain" if isinstance(dataset, PretrainDataset) else "sft"
    if not hasattr(model, "phase_states"):
        model.phase_states = {}
    restore_optimizer(optimizer, scaler, model.phase_states.pop(key, None))
    model.train()
    last_loss = 0.0
    for step in range(1, steps + 1):
        cur_lr = get_lr(step - 1, steps, lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            x, y = next(train_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / grad_accum

            step_loss += loss.detach() / grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        last_loss = step_loss
        if use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    val_loss = evaluate(model, val_loader, device, use_amp, amp_dtype, max_batches=10)
    state = training_state(optimizer, scaler)
    for params in state["optimizer"]["state"].values():
        for name, value in params.items():
            if torch.is_tensor(value):
                params[name] = value.cpu()
    model.phase_states[key] = state
    return float(last_loss), val_loss


@torch.no_grad()
def _preview_prompt_answer(
    model: KedyLLM,
    tokenizer: ByteBPETokenizer,
    user_prompt: str,
    device: torch.device,
) -> str:
    prompt = format_chat_prompt(
        [
            {"role": "system", "content": DEFAULT_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(prompt, allow_special=True)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=48,
        temperature=0.45,
        top_k=30,
        top_p=0.9,
        repetition_penalty=1.1,
        eos_id=EOS_ID,
    )
    gen_ids = out[0, len(prompt_ids) :].tolist()
    if EOS_ID in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(EOS_ID)]
    return tokenizer.decode(gen_ids, skip_special=True).strip().replace("\n", " ")


def run_continuous_learning(
    out_dir: str | Path = "checkpoints/wiki",
    size: str = "micro",
    vocab_size: int = 4096,
    hf_tokenizer: str | None = None,
    rounds: int = 50,
    articles_per_round: int = 30,
    seed_articles: int = 60,
    topics: list[str] | None = None,
    code_langs: list[str] | None = None,
    code_snippets_per_round: int = 25,
    code_dataset: str = "bigcode/starcoderdata",
    pretrain_steps: int = 120,
    sft_steps: int = 100,
    batch_size: int = 8,
    grad_accum: int = 2,
    base_chat_repeat: int = 2,
    lr: float = 3e-4,
    sft_lr: float = 1.5e-4,
    base_pretrain: str | Path = "data/sample_pretrain.txt",
    base_chat: str | Path = "data/sample_chat.jsonl",
    extra_chat: str | Path | None = None,
    seed: int = 42,
    sleep_sec: float = 1.0,
    article_fetcher=None,
    code_streamer=None,
) -> dict:
    """Sürekli Türkçe Vikipedi + isteğe bağlı StarCoderData kod akışı öğrenme döngüsü.

    - Tamamen %100 sıfırdan KedyAI ağırlıklarını eğitir (hiçbir hazır AI modeli kullanmaz).
    - `rounds == 0` verilirse kullanıcı durdurana (`KeyboardInterrupt`) kadar sürer.
    - `code_langs` (ör. `['python', 'javascript', 'html', 'css', 'sql']`) verilirse her turda
      `bigcode/starcoderdata` üzerinden `streaming=True` (0 GB disk!) ile gerçek kod parçaları da
      ekleyip Türkçe Vikipedi + kodlama + sohbet birlikte eğitir.
    """
    set_seed(seed)
    rng = random.Random(seed)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "checkpoint.pt"
    tok_path = out_path / "tokenizer.json"
    corpus_path = out_path / "wiki_corpus.txt"
    wiki_sft_path = out_path / "wiki_sft.jsonl"
    log_path = out_path / "learned_articles.jsonl"

    base_pretrain_path = Path(base_pretrain)
    base_chat_path = Path(base_chat)
    base_pretrain_text = (
        base_pretrain_path.read_text(encoding="utf-8") if base_pretrain_path.exists() else ""
    )
    base_chat_convs = _load_jsonl_messages(base_chat_path)
    extra_chat_convs = (
        _load_jsonl_messages(Path(extra_chat)) if extra_chat and Path(extra_chat).exists() else []
    )

    clean_code_langs = [l.strip().lower() for l in (code_langs or []) if l.strip()]
    active_code_streamer = code_streamer
    if active_code_streamer is None and clean_code_langs and code_snippets_per_round > 0:
        active_code_streamer = StarCoderStream(
            languages=clean_code_langs,
            dataset_name=code_dataset,
            seed=seed,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    learned_titles = _load_learned_titles(log_path)
    topic_list = [t.strip() for t in (topics or []) if t.strip()]

    def _fetch(n: int) -> list[dict]:
        if article_fetcher is not None:
            return article_fetcher(n, set(learned_titles), topic_list)
        if topic_list:
            return fetch_topic_articles(topic_list, count=n, exclude_titles=set(learned_titles), rng=rng)
        return fetch_random_articles(count=n, exclude_titles=set(learned_titles))

    def _append_articles_to_disk(arts: list[dict], round_no: int) -> tuple[str, list[dict]]:
        chunk_text = "\n\n".join(f"{a['title']}\n{a['text']}" for a in arts)
        with open(corpus_path, "a", encoding="utf-8") as f:
            f.write(chunk_text + "\n\n")

        qa_recs = build_wiki_qa_records(arts, system_prompt=DEFAULT_SYSTEM)
        with open(wiki_sft_path, "a", encoding="utf-8") as f:
            for rec in qa_recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(log_path, "a", encoding="utf-8") as f:
            for art in arts:
                entry = {
                    "round": round_no,
                    "timestamp": now_iso,
                    "pageid": art.get("pageid", 0),
                    "title": art["title"],
                    "chars": len(art["text"]),
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return chunk_text, qa_recs

    print(
        f"KedyAI Sürekli Öğrenme (%100 Sıfırdan) | Cihaz: {device} | "
        f"Önceki makale: {len(learned_titles)} | "
        f"Konu: {len(topic_list) if topic_list else 'Rastgele'} | "
        f"Kod akışı: {clean_code_langs if active_code_streamer is not None else 'Kapalı'}",
        flush=True,
    )

    tokenizer: ByteBPETokenizer | None = None
    model: KedyLLM | None = None
    config: KedyConfig | None = None
    total_steps = 0
    best_val_loss = float("inf")

    if ckpt_path.is_file() and not tok_path.is_file():
        raise FileNotFoundError("Checkpoint bulundu ancak tokenizer.json eksik")
    if ckpt_path.exists() and tok_path.exists():
        tokenizer = load_tokenizer(tok_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        config = KedyConfig(**ckpt["config"])
        if config.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                f"Mevcut checkpoint ({config.vocab_size}) ile tokenizer ({tokenizer.vocab_size}) uyuşmuyor!"
            )
        model = KedyLLM(config).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        from kedyai.train import verify_tokenizer
        verify_tokenizer(ckpt, tokenizer)
        model.phase_states = ckpt.get("training", {}).get("phases", {})
        if "titles" in ckpt.get("progress", {}):
            learned_titles = set(ckpt["progress"]["titles"])
        total_steps = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(
            f"Kaldığı yerden devam ediliyor: {ckpt_path} "
            f"(parametre={model.num_parameters():,}, vocab={tokenizer.vocab_size}, önceki adım={total_steps})",
            flush=True,
        )

    completed_rounds = 0
    total_new_articles = 0
    total_code_snippets = 0
    round_idx = 0

    try:
        while rounds == 0 or round_idx < rounds:
            round_idx += 1
            t_round = time.perf_counter()
            print(f"\n========== TUR {round_idx}{f'/{rounds}' if rounds > 0 else ''} ==========", flush=True)

            # İlk kez sıfırdan başlıyorsak zengin tokenizer için daha geniş başlangıç paketi çek
            is_cold_start = tokenizer is None or model is None or config is None
            fetch_count = max(articles_per_round, seed_articles) if is_cold_start else articles_per_round

            try:
                raw_articles = _fetch(fetch_count)
            except Exception as exc:
                print(f"[Uyarı] Vikipedi bağlantısı geçici hata verdi: {exc}", flush=True)
                time.sleep(max(2.0, sleep_sec))
                continue

            # Çift kayıtları ayıkla (özel fetcher dönse bile garanti altına al)
            articles: list[dict] = []
            for art in raw_articles:
                title = str(art.get("title", "")).strip()
                if title and title not in learned_titles:
                    learned_titles.add(title)
                    articles.append(art)

            if not articles:
                print("[Uyarı] Bu turda yeni benzersiz makale bulunamadı, sonraki tura geçiliyor.", flush=True)
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
                continue

            titles = [a["title"] for a in articles]
            total_new_articles += len(articles)
            print(f"Vikipedi'den {len(articles)} yeni makale çekildi:", flush=True)
            print("  " + ", ".join(titles[:8]) + (" ..." if len(titles) > 8 else ""), flush=True)

            new_corpus_chunk = "\n\n".join(f"{a['title']}\n{a['text']}" for a in articles)
            new_qa_records = build_wiki_qa_records(articles, system_prompt=DEFAULT_SYSTEM)

            # İsteğe bağlı canlı açık kaynak kod akışı (StarCoderData, 0 GB disk!)
            code_snippets: list[dict] = []
            code_pretrain_chunk = ""
            code_qa_convs: list[list[dict[str, str]]] = []
            if active_code_streamer is not None and code_snippets_per_round > 0:
                code_snippets = active_code_streamer.next_snippets(code_snippets_per_round)
                if code_snippets:
                    total_code_snippets += len(code_snippets)
                    code_pretrain_chunk = format_code_for_pretrain(code_snippets)
                    code_qa_recs = build_code_qa_records(code_snippets, system_prompt=DEFAULT_SYSTEM)
                    code_qa_convs = [r["messages"] for r in code_qa_recs]
                    lang_counts: dict[str, int] = {}
                    for sn in code_snippets:
                        lang_counts[sn["language"]] = lang_counts.get(sn["language"], 0) + 1
                    print(
                        f"Kod akışından {len(code_snippets)} dosya çekildi ({lang_counts})",
                        flush=True,
                    )

            # İlk turda model henüz yoksa sabit tokenizer ve modeli oluştur
            if is_cold_start:
                if hf_tokenizer:
                    print(f"İlk tur: Hazır HuggingFace tokenizer yükleniyor: {hf_tokenizer} ...", flush=True)
                    tokenizer = PretrainedGPT2Tokenizer.from_huggingface(hf_tokenizer)
                else:
                    init_texts = [base_pretrain_text, new_corpus_chunk]
                    if code_pretrain_chunk:
                        init_texts.append(code_pretrain_chunk)
                    for conv in base_chat_convs + extra_chat_convs:
                        for msg in conv:
                            if msg.get("content"):
                                init_texts.append(msg["content"])
                    print(
                        f"İlk tur: {len(articles)} Vikipedi makalesi + {len(code_snippets)} kod dosyasıyla "
                        f"Byte-Level BPE tokenizer eğitiliyor (hedef={vocab_size})...",
                        flush=True,
                    )
                    tokenizer = ByteBPETokenizer()
                    tokenizer.train(init_texts, vocab_size=vocab_size, min_frequency=2)
                tokenizer.save(tok_path)
                config = KedyConfig.from_preset(size, vocab_size=tokenizer.vocab_size)
                model = KedyLLM(config).to(device)
                print(
                    f"Yeni model hazır: size={size} | vocab={tokenizer.vocab_size} | "
                    f"parametre={model.num_parameters():,}",
                    flush=True,
                )

            assert tokenizer is not None and model is not None and config is not None

            # 1) Deneyim Tekrarlı (Replay) Ön-Eğitim: yeni Vikipedi + yeni kod akışı + önceki birikim + temel metin
            replay_parts = [new_corpus_chunk]
            if code_pretrain_chunk:
                replay_parts.append(code_pretrain_chunk)
            if base_pretrain_text:
                replay_parts.append(base_pretrain_text)
            if corpus_path.exists():
                all_wiki = corpus_path.read_text(encoding="utf-8")
                wiki_blocks = [b.strip() for b in all_wiki.split("\n\n") if b.strip()]
                if len(wiki_blocks) > 10:
                    sample_blocks = rng.sample(wiki_blocks, k=min(40, len(wiki_blocks)))
                    replay_parts.append("\n\n".join(sample_blocks))

            round_pretrain_text = "\n\n".join(p for p in replay_parts if p)
            pt_tokens = PretrainDataset.encode_corpus(round_pretrain_text, tokenizer)
            stride = max(1, config.max_seq_len // 2)
            pt_dataset = PretrainDataset(pt_tokens, seq_len=config.max_seq_len, stride=stride)

            pt_train_loss, pt_val_loss = _train_phase(
                model=model,
                dataset=pt_dataset,
                steps=pretrain_steps,
                batch_size=batch_size,
                lr=lr,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                use_scaler=use_scaler,
                seed=seed + round_idx * 17,
                grad_accum=grad_accum,
            )
            total_steps += pretrain_steps

            # 2) Dengeli Sohbet + Türkçe Kodlama + Vikipedi Soru-Cevap SFT
            all_wiki_convs = _load_jsonl_messages(wiki_sft_path) + [r["messages"] for r in new_qa_records]
            recent_wiki_convs = all_wiki_convs[-max(40, len(new_qa_records)) :]
            if len(all_wiki_convs) > len(recent_wiki_convs):
                older_pool = all_wiki_convs[: -len(recent_wiki_convs)]
                replay_wiki_convs = rng.sample(older_pool, k=min(40, len(older_pool)))
            else:
                replay_wiki_convs = []

            rep = max(1, int(base_chat_repeat))
            repeated_base_chat = (list(base_chat_convs) + list(extra_chat_convs)) * rep
            sft_convs = repeated_base_chat + recent_wiki_convs + replay_wiki_convs + code_qa_convs
            sft_dataset = ChatSFTDataset.from_messages(sft_convs, tokenizer, config.max_seq_len)

            sft_train_loss, sft_val_loss = _train_phase(
                model=model,
                dataset=sft_dataset,
                steps=sft_steps,
                batch_size=batch_size,
                lr=sft_lr,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                use_scaler=use_scaler,
                seed=seed + round_idx * 31,
                grad_accum=grad_accum,
            )
            total_steps += sft_steps

            # Her tur sonunda atomik olarak kaydet (GitHubAutoSync anında yakalar!)
            best_val_loss = min(best_val_loss, sft_val_loss if sft_steps > 0 else pt_val_loss)
            save_checkpoint(ckpt_path, model, config, mode="wiki_continuous", step=total_steps,
                            best_val_loss=best_val_loss, tokenizer=tokenizer,
                            training={"phases": getattr(model, "phase_states", {})},
                            progress={"titles": sorted(learned_titles)})
            _append_articles_to_disk(articles, round_idx)

            sample_title = titles[0]
            greet_preview = _preview_prompt_answer(model, tokenizer, "Merhaba!", device)
            topic_preview = _preview_prompt_answer(model, tokenizer, f"{sample_title} nedir?", device)
            elapsed = time.perf_counter() - t_round
            completed_rounds += 1

            print(
                f"Tur {round_idx} tamamlandı ({elapsed:.1f} sn) | "
                f"pretrain_loss: {pt_train_loss:.4f} (val {pt_val_loss:.4f}) | "
                f"sft_loss: {sft_train_loss:.4f} (val {sft_val_loss:.4f}) | "
                f"makale: {len(learned_titles)} | kod dosyası: {total_code_snippets}",
                flush=True,
            )
            print(f"  Canlı Test (Sohbet) -> 'Merhaba!': {greet_preview}", flush=True)
            print(f"  Canlı Test (Wiki)   -> '{sample_title} nedir?': {topic_preview}", flush=True)
            if active_code_streamer is not None or extra_chat_convs:
                code_preview = _preview_prompt_answer(
                    model,
                    tokenizer,
                    "Python'da bir listenin içindeki çift sayıları nasıl filtrelerim?",
                    device,
                )
                print(f"  Canlı Test (Kod)    -> Python çift filtre: {code_preview}", flush=True)
            print(f"  -> Checkpoint kaydedildi: {ckpt_path}", flush=True)

            if sleep_sec > 0 and (rounds == 0 or round_idx < rounds):
                time.sleep(sleep_sec)

    except KeyboardInterrupt:
        print("Durduruldu. Son tamamlanan turun kaydı korundu.")

    return {
        "completed_rounds": completed_rounds,
        "total_new_articles": total_new_articles,
        "total_learned_titles": len(learned_titles),
        "total_code_snippets": total_code_snippets,
        "total_steps": total_steps,
        "checkpoint": str(ckpt_path),
        "tokenizer": str(tok_path),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KedyAI sürekli Türkçe Vikipedi + açık kod öğrenme aracı")
    parser.add_argument("--size", choices=["nano", "micro", "small"], default="micro", help="Model boyutu")
    parser.add_argument("--vocab-size", type=int, default=4096, help="İlk tur tokenizer sözlük boyutu")
    parser.add_argument(
        "--hf-tokenizer",
        default=None,
        help="Hazır HuggingFace GPT-2 BPE tokenizer reposu (örn: ytu-ce-cosmos/turkish-gpt2)",
    )
    parser.add_argument("--rounds", type=int, default=50, help="Kaç tur öğrensin (0 = durdurulana kadar sürekli)")
    parser.add_argument("--articles-per-round", type=int, default=30, help="Her turda çekilecek yeni Vikipedi makalesi")
    parser.add_argument(
        "--seed-articles",
        type=int,
        default=60,
        help="İlk kez sıfırdan başlarken zengin sözlük için çekilecek başlangıç makale sayısı",
    )
    parser.add_argument(
        "--topics",
        default="",
        help="Virgülle ayrılmış öğrenme konuları (boş bırakılırsa rastgele Türkçe Vikipedi)",
    )
    parser.add_argument(
        "--code-langs",
        default="",
        help="StarCoderData akışı için virgülle ayrılmış diller (ör. 'python,javascript,html,css,sql')",
    )
    parser.add_argument(
        "--code-snippets-per-round",
        type=int,
        default=25,
        help="Her turda StarCoderData akışından çekilecek temiz kod dosyası sayısı",
    )
    parser.add_argument(
        "--code-dataset",
        default="bigcode/starcoderdata",
        help="Canlı kod akışı için HuggingFace veri seti adı",
    )
    parser.add_argument("--pretrain-steps", type=int, default=120, help="Her turdaki ön-eğitim adım sayısı")
    parser.add_argument("--sft-steps", type=int, default=100, help="Her turdaki sohbet/SFT tazeleme adım sayısı")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch boyutu")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradyan biriktirme adımı")
    parser.add_argument(
        "--base-chat-repeat",
        type=int,
        default=2,
        help="Temel sohbet ve kodlama verisinin SFT içindeki ağırlık çarpanı",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Ön-eğitim öğrenme hızı")
    parser.add_argument("--sft-lr", type=float, default=1.5e-4, help="SFT öğrenme hızı")
    parser.add_argument("--base-pretrain", default="data/sample_pretrain.txt", help="Temel Türkçe metin yolu")
    parser.add_argument("--base-chat", default="data/sample_chat.jsonl", help="Temel sohbet verisi yolu")
    parser.add_argument(
        "--extra-chat",
        default="",
        help="Ek sohbet/kodlama JSONL yolu (isteğe bağlı, boş bırakılırsa yalnızca temel Türkçe sohbet kullanılır)",
    )
    parser.add_argument("--out-dir", default="checkpoints/wiki", help="Checkpoint ve günlük klasörü")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    parser.add_argument("--sleep-sec", type=float, default=1.0, help="Turlar arası kısa bekleme (sn)")
    parser.add_argument(
        "--test-fetch",
        action="store_true",
        help="Eğitim yapmadan canlı Türkçe Vikipedi bağlantısını test eder ve 3 örnek başlık gösterir",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    code_langs = [l.strip() for l in args.code_langs.split(",") if l.strip()]

    if args.test_fetch:
        print("Türkçe Vikipedi bağlantısı test ediliyor...", flush=True)
        arts = (
            fetch_topic_articles(topics, count=3)
            if topics
            else fetch_random_articles(count=3)
        )
        print(f"Başarılı! {len(arts)} örnek makale çekildi:", flush=True)
        for art in arts:
            print(f"  - {art['title']} ({len(art['text'])} karakter): {art['summary'][:120]}...", flush=True)

        if code_langs:
            print(f"\nKod akışı test ediliyor ({args.code_dataset}: {code_langs})...", flush=True)
            streamer = StarCoderStream(languages=code_langs, dataset_name=args.code_dataset)
            snippets = streamer.next_snippets(2)
            print(f"Başarılı! {len(snippets)} kod dosyası çekildi:", flush=True)
            for sn in snippets:
                first_line = sn["content"].splitlines()[0][:90]
                print(f"  - [{sn['language']}] ({sn['chars']} karakter): {first_line}", flush=True)
        return

    summary = run_continuous_learning(
        out_dir=args.out_dir,
        size=args.size,
        vocab_size=args.vocab_size,
        hf_tokenizer=args.hf_tokenizer,
        rounds=args.rounds,
        articles_per_round=args.articles_per_round,
        seed_articles=args.seed_articles,
        topics=topics,
        code_langs=code_langs,
        code_snippets_per_round=args.code_snippets_per_round,
        code_dataset=args.code_dataset,
        pretrain_steps=args.pretrain_steps,
        sft_steps=args.sft_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        base_chat_repeat=args.base_chat_repeat,
        lr=args.lr,
        sft_lr=args.sft_lr,
        base_pretrain=args.base_pretrain,
        base_chat=args.base_chat,
        extra_chat=args.extra_chat or None,
        seed=args.seed,
        sleep_sec=args.sleep_sec,
    )
    print("\n=== Sürekli Öğrenme Özeti ===", flush=True)
    for k, v in summary.items():
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
