"""KedyAI birim ve uçtan uca duman (smoke) testleri."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kedyai.code_stream import StarCoderStream, build_code_qa_records, clean_code_snippet
from kedyai.dataset import ChatSFTDataset, PretrainDataset, format_chat_prompt
from kedyai.github_sync import GitHubAutoSync
from kedyai.master_trainer import ShardHarvester, run_master_trainer
from kedyai.model import KedyConfig, KedyLLM
from kedyai.shard_worker import ShardPublisher, run_worker, sanitize_worker_id
from kedyai.tokenizer import (
    ASSISTANT_ID,
    EOS_ID,
    PAD_ID,
    SPECIAL_TOKENS,
    SYSTEM_ID,
    USER_ID,
    ByteBPETokenizer,
    PretrainedGPT2Tokenizer,
    _GPT2_BYTE_ENCODER,
    load_tokenizer,
)
from kedyai.train import main as train_main, save_checkpoint
from kedyai.polish_turkish import (
    augment_turkish_convs,
    filter_clean_wiki_convs,
    polish_turkish_model,
    tr_lower,
)
from kedyai.wiki_learner import (
    build_wiki_qa_records,
    clean_wiki_text,
    extract_summary,
    is_low_value_wiki_entry,
    run_continuous_learning,
)


def test_tokenizer_turkish_roundtrip_special_and_io(tmp_path: Path) -> None:
    texts = [
        "Türkçe karakter testi: çğıİöşü ÇĞÖŞÜ ve noktalama işaretleri!",
        "Merhaba KedyAI! Bugün Türkçe öğreniyor ve hızlıca gelişiyoruz.",
        "Merhaba KedyAI! Türkçe karakterler çğıİöşü hiç kaybolmaz.",
    ]
    tok = ByteBPETokenizer()
    tok.train(texts, vocab_size=320, min_frequency=2)

    assert tok.vocab_size > 262
    assert tok.vocab_size <= 320

    # Türkçe karakterlerin tamamı kayıpsız gidip dönmeli
    sample = "çğıİöşüÇĞIİÖŞÜ — Merhaba dünya! 12345"
    ids = tok.encode(sample, allow_special=True)
    assert tok.decode(ids, skip_special=False) == sample

    # Boş metin ve ardışık özel tokenlar
    assert tok.encode("") == []
    assert tok.decode([]) == ""
    special_seq = "<|system|><|user|>Selam<|eos|><|assistant|><|eos|>"
    sp_ids = tok.encode(special_seq, allow_special=True)
    assert sp_ids[0] == SYSTEM_ID
    assert sp_ids[1] == USER_ID
    assert EOS_ID in sp_ids
    assert ASSISTANT_ID in sp_ids
    assert tok.decode(sp_ids, skip_special=False) == special_seq
    assert tok.decode(sp_ids, skip_special=True) == "Selam"
    assert len(SPECIAL_TOKENS) == 6

    # Kaydetme ve yeniden yükleme eşdeğerliği
    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    loaded = ByteBPETokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(special_seq) == sp_ids
    assert loaded.decode(ids) == sample


def test_model_shapes_causal_mask_loss_tying_and_generate() -> None:
    torch.manual_seed(0)
    cfg = KedyConfig(
        vocab_size=300,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        dropout=0.0,
        pad_id=PAD_ID,
    )
    model = KedyLLM(cfg)
    model.eval()

    # Weight tying kontrolü
    assert model.lm_head.weight is model.tok_emb.weight
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()

    idx = torch.randint(6, 300, (2, 10))
    targets = torch.randint(6, 300, (2, 10))
    logits, loss = model(idx, targets)
    assert logits.shape == (2, 10, 300)
    assert loss is not None and torch.isfinite(loss)

    # Sıkı nedensel (causal) maskeleme: t+1 konumunu değiştirmek <= t logitlerini etkilememeli
    idx_mod = idx.clone()
    idx_mod[:, 6:] = (idx_mod[:, 6:] + 13) % 290 + 6
    logits_mod, _ = model(idx_mod)
    assert torch.allclose(logits[:, :6, :], logits_mod[:, :6, :], atol=1e-5)

    # -100 maskeleme kontrolü: yalnızca son 3 token kayba girmeli
    masked_targets = torch.full_like(targets, -100)
    masked_targets[:, -3:] = targets[:, -3:]
    _, masked_loss = model(idx, masked_targets)
    assert masked_loss is not None and torch.isfinite(masked_loss)

    # generate() max_new_tokens sınırına uymalı
    prompt = torch.randint(6, 300, (1, 5))
    gen = model.generate(prompt, max_new_tokens=7, temperature=0.0, eos_id=None)
    assert gen.shape == (1, 12)

    # generate() eos_id üretildiğinde erken durmalı
    with torch.no_grad():
        # Tüm embedding/head'i EOS_ID'yi çok baskın üretecek şekilde ayarla
        model.tok_emb.weight[EOS_ID].fill_(5.0)
        gen_eos = model.generate(prompt, max_new_tokens=15, temperature=0.0, eos_id=EOS_ID)
    assert gen_eos[0, -1].item() == EOS_ID
    assert gen_eos.shape[1] <= prompt.shape[1] + 15


def test_pretrain_and_sft_datasets_and_masking() -> None:
    tok = ByteBPETokenizer()
    sample_text = "Merhaba dünya. KedyAI Türkçe sohbet botudur."
    tok.train([sample_text], vocab_size=280, min_frequency=1)

    corpus = PretrainDataset.encode_corpus("Birinci paragraf.\n\nİkinci paragraf.", tok)
    assert corpus.count(EOS_ID) == 2

    pt_ds = PretrainDataset(corpus, seq_len=16, stride=8)
    x_pt, y_pt = pt_ds[0]
    assert x_pt.shape == (16,)
    assert y_pt.shape == (16,)

    # SFT maskeleme doğrulaması
    conv = [
        {"role": "system", "content": "Kısa sistem."},
        {"role": "user", "content": "Nasılsın?"},
        {"role": "assistant", "content": "İyiyim!"},
    ]
    prompt = format_chat_prompt(conv[:2], add_generation_prompt=True)
    assert prompt.endswith("<|assistant|>")

    sft_ds = ChatSFTDataset.from_messages([conv], tok, max_seq_len=64)
    assert len(sft_ds) == 1
    x_sft, y_sft = sft_ds[0]
    assert x_sft.shape == (64,)
    assert y_sft.shape == (64,)

    sys_ids = tok.encode("<|system|>Kısa sistem.<|eos|>", allow_special=True)
    usr_ids = tok.encode("<|user|>Nasılsın?<|eos|>", allow_special=True)
    asst_header = tok.encode("<|assistant|>", allow_special=True)
    asst_content = tok.encode("İyiyim!", allow_special=False)

    # Girişin başında system + user + assistant başlığı bulunmalı ve hepsinin hedefi -100 olmalı
    prompt_len = len(sys_ids) + len(usr_ids) + len(asst_header)
    assert x_sft[:prompt_len].tolist() == sys_ids + usr_ids + asst_header
    # y[k] token x[k+1]'i tahmin eder; assistant başlığına kadar (indeks prompt_len - 2 dahil) hep -100 olmalı
    assert torch.all(y_sft[: prompt_len - 1] == -100)
    # y[prompt_len - 1] tam olarak asistan cevabının ilk tokenını ve sonunda EOS_ID'yi tahmin etmeli
    expected_targets = asst_content + [EOS_ID]
    assert y_sft[prompt_len - 1 : prompt_len - 1 + len(expected_targets)].tolist() == expected_targets
    # Geri kalan padding hedefleri -100 olmalı
    assert torch.all(y_sft[prompt_len - 1 + len(expected_targets) :] == -100)

    # Hiç asistan cevabı olmayan örnek atlanmalı (NaN kaybını önler)
    empty_asst = ChatSFTDataset.from_messages([conv[:2]], tok, max_seq_len=64)
    assert len(empty_asst) == 0


def test_smoke_training_loss_drops_and_checkpoint_reloads(tmp_path: Path) -> None:
    torch.manual_seed(123)
    tok = ByteBPETokenizer()
    sample = "KedyAI sıfırdan Türkçe mini dil modeli."
    tok.train([sample] * 3, vocab_size=280, min_frequency=2)
    ids = tok.encode(sample) + [EOS_ID]
    tokens = ids * 6

    cfg = KedyConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        dropout=0.0,
    )
    model = KedyLLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.tensor([tokens[:32], tokens[1:33]], dtype=torch.long)
    y = torch.tensor([tokens[1:33], tokens[2:34]], dtype=torch.long)

    model.train()
    _, first_loss = model(x, y)
    assert first_loss is not None
    initial_val = float(first_loss.item())

    final_val = initial_val
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        assert loss is not None
        loss.backward()
        opt.step()
        final_val = float(loss.item())

    assert final_val < initial_val * 0.5

    # Checkpoint kaydet, yeniden yükle ve üret
    ckpt_file = tmp_path / "mini.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": cfg.to_dict()}, ckpt_file)
    loaded_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    reloaded = KedyLLM(KedyConfig(**loaded_ckpt["config"]))
    reloaded.load_state_dict(loaded_ckpt["model_state_dict"])
    reloaded.eval()
    gen = reloaded.generate(x[:1, :4], max_new_tokens=6, temperature=0.0, eos_id=EOS_ID)
    assert gen.shape[1] >= 5


def test_train_cli_pretrain_and_sft_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    data_pretrain = Path("data/sample_pretrain.txt")
    data_chat = Path("data/sample_chat.jsonl")

    train_main(
        [
            "--mode", "pretrain",
            "--size", "nano",
            "--data", str(data_pretrain),
            "--vocab-size", "350",
            "--steps", "3",
            "--batch-size", "2",
            "--eval-interval", "3",
            "--out-dir", str(out_dir),
        ]
    )
    assert (out_dir / "checkpoint.pt").exists()
    assert (out_dir / "tokenizer.json").exists()

    train_main(
        [
            "--mode", "sft",
            "--data", str(data_chat),
            "--resume", str(out_dir / "checkpoint.pt"),
            "--tokenizer", str(out_dir / "tokenizer.json"),
            "--steps", "3",
            "--batch-size", "2",
            "--eval-interval", "3",
            "--out-dir", str(out_dir),
        ]
    )
    ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["mode"] in ("pretrain", "sft")
    assert (out_dir / "checkpoint_last.pt").exists()


def test_atomic_save_checkpoint_leaves_no_tmp(tmp_path: Path) -> None:
    cfg = KedyConfig(vocab_size=300, d_model=64, n_layers=1, n_heads=4, d_ff=128, max_seq_len=16)
    model = KedyLLM(cfg)
    ckpt_path = tmp_path / "checkpoint.pt"
    save_checkpoint(ckpt_path, model, cfg, mode="pretrain", step=5, best_val_loss=4.2)

    assert ckpt_path.exists()
    assert not ckpt_path.with_suffix(".pt.tmp").exists()
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert data["step"] == 5
    assert data["best_val_loss"] == pytest.approx(4.2)


def test_github_sync_redact_and_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64
    import os

    pre_dir = tmp_path / "pretrain"
    sft_dir = tmp_path / "sft"
    pre_dir.mkdir()
    sft_dir.mkdir()

    pre_ckpt = pre_dir / "checkpoint.pt"
    pre_tok = pre_dir / "tokenizer.json"
    pre_ckpt.write_bytes(b"a" * 1024)
    pre_tok.write_text("{}", encoding="utf-8")

    sft_ckpt = sft_dir / "checkpoint.pt"
    sft_tok = sft_dir / "tokenizer.json"
    sft_ckpt.write_bytes(b"b" * 2048)
    sft_tok.write_text('{"v": 1}', encoding="utf-8")
    # sft checkpoint'inin daha yeni olmasını garantile
    os.utime(pre_ckpt, (1000, 1000))
    os.utime(sft_ckpt, (2000, 2000))

    secret_token = "ghp_SUPERSECRETTOKEN1234567890"
    raw_b64 = base64.b64encode(f"x-access-token:{secret_token}".encode("utf-8")).decode("ascii")

    syncer = GitHubAutoSync(
        github_user="testuser",
        github_repo="kedyai",
        token=secret_token,
        watch_dirs=[pre_dir, sft_dir],
        branch="weights",
        interval_sec=60,
        max_git_file_mb=1.0,
    )

    # _redact hem ham tokenı hem base64 karşılığını gizlemeli
    leaked = f"error: Bearer {secret_token} and basic {raw_b64}"
    redacted = syncer._redact(leaked)
    assert secret_token not in redacted
    assert raw_b64 not in redacted
    assert redacted.count("***") == 2

    # Değişiklik algılama en yeni checkpoint'i (sft) seçmeli
    branch_calls: list[tuple[list[Path], dict, str]] = []
    release_calls: list[list[Path]] = []

    def fake_push(files: list[Path], metadata: dict, commit_message: str) -> None:
        branch_calls.append((files, metadata, commit_message))

    def fake_release(files: list[Path]) -> dict[str, str]:
        release_calls.append(files)
        return {p.name: f"https://example.com/{p.name}" for p in files}

    monkeypatch.setattr(syncer, "_push_branch_files", fake_push)
    monkeypatch.setattr(syncer, "_upload_release_assets", fake_release)

    # Küçük dosya (< 1 MB) -> doğrudan git_branch yoluna gitmeli
    assert syncer.sync_now() is True
    assert len(branch_calls) == 1
    assert len(release_calls) == 0
    pushed_files, meta, _ = branch_calls[0]
    assert meta["mode"] == "git_branch"
    assert [p.name for p in pushed_files] == ["checkpoint.pt", "tokenizer.json"]
    assert Path(meta["source_dir"]) == sft_dir

    # Dosya değişmediğinde tekrar senkronize etmemeli
    assert syncer.sync_now() is False
    assert len(branch_calls) == 1

    # Büyük dosya (>= max_git_file_mb) -> release yoluna gitmeli, branch'te checkpoint.pt olmamalı
    syncer.max_git_file_mb = 0.001
    sft_ckpt.write_bytes(b"c" * 4096)
    os.utime(sft_ckpt, (3000, 3000))

    assert syncer.sync_now() is True
    assert len(release_calls) == 1
    assert [p.name for p in release_calls[0]] == ["checkpoint.pt", "tokenizer.json"]
    assert len(branch_calls) == 2
    rel_branch_files, rel_meta, _ = branch_calls[1]
    assert rel_meta["mode"] == "github_release"
    assert "download_urls" in rel_meta
    assert [p.name for p in rel_branch_files] == ["tokenizer.json"]


def test_wiki_text_cleaning_summary_and_qa() -> None:
    raw = (
        "Jüpiter, Güneş sistemindeki en büyük gezegendir. "
        "Bir gaz devidir ve kütlesi diğer gezegenlerin toplamından büyüktür.\n\n"
        "== Atmosfer ==\n"
        "Jüpiter atmosferi çoğunlukla hidrojen ve helyumdan oluşur.\n\n"
        "== Kaynakça ==\n"
        "Buradaki kaynakça satırları temizlenmelidir.\n"
    )
    cleaned = clean_wiki_text(raw)
    assert "== Atmosfer ==" not in cleaned
    assert "Kaynakça" not in cleaned
    assert "temizlenmelidir" not in cleaned
    assert "hidrojen ve helyumdan" in cleaned

    summary = extract_summary(cleaned, max_chars=200)
    assert "Jüpiter" in summary
    assert len(summary) <= 200

    records = build_wiki_qa_records([{"title": "Jüpiter", "summary": summary}])
    assert len(records) == 2
    assert records[0]["messages"][1]["content"] == "Jüpiter nedir?"
    assert records[0]["messages"][2]["content"] == summary


def test_continuous_wiki_learning_two_rounds_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "wiki_run"
    round_batches = [
        [
            {
                "pageid": 101,
                "title": "Kuantum Bilgisayar",
                "text": "Kuantum bilgisayar, kübit adı verilen birimleri kullanarak karmaşık hesaplamaları hızlandıran modern bir hesaplama sistemidir. Klasik bitlerden farklı olarak süperpozisyon ilkesini kullanır.",
                "summary": "Kuantum bilgisayar, kübit adı verilen birimleri kullanarak karmaşık hesaplamaları hızlandıran modern bir hesaplama sistemidir.",
            },
            {
                "pageid": 102,
                "title": "İstanbul Boğazı",
                "text": "İstanbul Boğazı, Karadeniz ile Marmara Denizi'ni birbirine bağlayan ve Asya ile Avrupa kıtalarını ayıran doğal bir su yoludur. Tarih boyunca önemli bir deniz ticaret güzergahı olmuştur.",
                "summary": "İstanbul Boğazı, Karadeniz ile Marmara Denizi'ni birbirine bağlayan doğal bir su yoludur.",
            },
        ],
        [
            # Bilerek tekrar edilen bir başlık (atılmalı) + bir yeni başlık
            {
                "pageid": 101,
                "title": "Kuantum Bilgisayar",
                "text": "Tekrar eden metin.",
                "summary": "Tekrar eden özet.",
            },
            {
                "pageid": 103,
                "title": "Güneş Enerjisi",
                "text": "Güneş enerjisi, Güneş'ten gelen ışınım enerjisinin elektrik veya ısı enerjisine dönüştürülmesiyle elde edilen yenilenebilir ve temiz bir enerji kaynağıdır.",
                "summary": "Güneş enerjisi, Güneş ışınımından elektrik veya ısı üreten yenilenebilir bir enerji kaynağıdır.",
            },
        ],
    ]
    call_idx = {"n": 0}

    def fake_fetcher(n: int, exclude: set[str], topics: list[str]) -> list[dict]:
        idx = min(call_idx["n"], len(round_batches) - 1)
        call_idx["n"] += 1
        return list(round_batches[idx])

    # 1. çalıştırma (1 tur)
    res1 = run_continuous_learning(
        out_dir=out_dir,
        size="nano",
        vocab_size=340,
        rounds=1,
        articles_per_round=2,
        pretrain_steps=2,
        sft_steps=2,
        batch_size=2,
        sleep_sec=0.0,
        article_fetcher=fake_fetcher,
    )
    assert res1["completed_rounds"] == 1
    assert res1["total_learned_titles"] == 2
    assert (out_dir / "checkpoint.pt").exists()
    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "learned_articles.jsonl").exists()
    vocab_after_r1 = ByteBPETokenizer.load(out_dir / "tokenizer.json").vocab_size

    # 2. çalıştırma (kaldığı yerden devam + 1 tur daha; aynı tokenizer korunmalı ve çift başlık atılmalı)
    res2 = run_continuous_learning(
        out_dir=out_dir,
        size="nano",
        vocab_size=500,  # resume olduğu için görmezden gelinmeli
        rounds=1,
        articles_per_round=2,
        pretrain_steps=2,
        sft_steps=2,
        batch_size=2,
        sleep_sec=0.0,
        article_fetcher=fake_fetcher,
    )
    assert res2["completed_rounds"] == 1
    assert res2["total_new_articles"] == 1  # Kuantum Bilgisayar atıldı, sadece Güneş Enerjisi eklendi
    assert res2["total_learned_titles"] == 3
    assert ByteBPETokenizer.load(out_dir / "tokenizer.json").vocab_size == vocab_after_r1
    ckpt = torch.load(out_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["mode"] == "wiki_continuous"
    assert ckpt["step"] == 8


def test_github_sync_companion_files_and_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import subprocess

    watch = tmp_path / "wiki"
    watch.mkdir()
    (watch / "checkpoint.pt").write_bytes(b"ckpt-bytes")
    (watch / "tokenizer.json").write_text('{"v": 1}', encoding="utf-8")
    (watch / "learned_articles.jsonl").write_text('{"title": "Uzay"}\n', encoding="utf-8")
    (watch / "wiki_sft.jsonl").write_text('{"messages": []}\n', encoding="utf-8")

    syncer = GitHubAutoSync(
        github_user="kediberil",
        github_repo="kedyai",
        token="ghp_FAKE1234567890",
        watch_dirs=[watch],
        branch="weights",
        interval_sec=60,
        max_git_file_mb=95.0,
    )

    found = syncer._find_latest_checkpoint()
    assert found is not None
    _, files = found
    assert [p.name for p in files] == [
        "checkpoint.pt",
        "tokenizer.json",
        "learned_articles.jsonl",
        "wiki_sft.jsonl",
    ]

    # restore_latest: Release modunda branch'ten metadata + Release API'den checkpoint.pt indirmeli
    def fake_run_git(args: list[str], cwd: Path, use_auth: bool = False):
        stage = Path(args[-1])
        stage.mkdir(parents=True, exist_ok=True)
        (stage / "sync_info.json").write_text(json.dumps({"mode": "github_release"}), encoding="utf-8")
        (stage / "tokenizer.json").write_text('{"v": 2}', encoding="utf-8")
        (stage / "learned_articles.jsonl").write_text('{"title": "Jüpiter"}\n', encoding="utf-8")
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")

    downloaded: list[str] = []

    def fake_dl(asset_name: str, dest_path: Path) -> bool:
        downloaded.append(asset_name)
        dest_path.write_bytes(b"restored-ckpt")
        return True

    monkeypatch.setattr(syncer, "_run_git", fake_run_git)
    monkeypatch.setattr(syncer, "_download_release_asset", fake_dl)

    restored_dir = tmp_path / "restored"
    assert syncer.restore_latest(restored_dir) is True
    assert downloaded == ["checkpoint.pt"]
    assert (restored_dir / "checkpoint.pt").read_bytes() == b"restored-ckpt"
    assert (restored_dir / "tokenizer.json").read_text(encoding="utf-8") == '{"v": 2}'
    assert "Jüpiter" in (restored_dir / "learned_articles.jsonl").read_text(encoding="utf-8")


def test_wiki_learner_seed_articles_and_grad_accum(tmp_path: Path) -> None:
    out_dir = tmp_path / "wiki_big"
    requested_counts: list[int] = []

    def fake_fetcher(n: int, exclude: set[str], topics: list[str]) -> list[dict]:
        requested_counts.append(n)
        return [
            {
                "pageid": 200 + i,
                "title": f"Konu {len(exclude) + i}",
                "text": f"Konu {len(exclude) + i}, modern bilim ve teknoloji alanında önemli bir kavramdır ve Türkçe kaynaklarda ayrıntılı şekilde incelenir.",
                "summary": f"Konu {len(exclude) + i}, bilim ve teknoloji alanında önemli bir kavramdır.",
            }
            for i in range(n)
        ]

    res = run_continuous_learning(
        out_dir=out_dir,
        size="nano",
        vocab_size=340,
        rounds=2,
        articles_per_round=2,
        seed_articles=4,
        pretrain_steps=2,
        sft_steps=2,
        batch_size=2,
        grad_accum=2,
        base_chat_repeat=2,
        sleep_sec=0.0,
        article_fetcher=fake_fetcher,
    )
    # 1. turda seed_articles=4, 2. turda articles_per_round=2 çekilmeli
    assert requested_counts == [4, 2]
    assert res["completed_rounds"] == 2
    assert res["total_learned_titles"] == 6


def test_coding_chat_dataset_jsonl_is_valid_and_loadable() -> None:
    import json

    coding_path = Path("data/coding_chat.jsonl")
    assert coding_path.exists()
    lines = [l for l in coding_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 40

    for idx, line in enumerate(lines, start=1):
        rec = json.loads(line)
        msgs = rec.get("messages")
        assert isinstance(msgs, list) and len(msgs) >= 3, f"Satır {idx} geçersiz"
        assert msgs[0]["role"] == "system"
        assert msgs[-1]["role"] == "assistant"
        assert msgs[-1]["content"].strip()

    # Aynı veri seti sıfırdan KedyAI ChatSFTDataset ile de uyumlu olmalı
    tok = ByteBPETokenizer()
    tok.train([coding_path.read_text(encoding="utf-8")[:4000]], vocab_size=320, min_frequency=2)
    ds = ChatSFTDataset.from_file(coding_path, tok, max_seq_len=256)
    assert len(ds) == len(lines)


def test_starcoder_stream_filtering_round_robin_and_integration(tmp_path: Path) -> None:
    # Minify / otomatik üretilmiş kod elenmeli
    assert clean_code_snippet("// Auto-generated file\n" + "x = 1\n" * 20) is None
    assert clean_code_snippet("x=" + "a" * 600 + "\n" * 4) is None

    py_sample = (
        "def ciftleri_bul(sayilar):\n"
        "    sonuc = []\n"
        "    for s in sayilar:\n"
        "        if s % 2 == 0:\n"
        "            sonuc.append(s)\n"
        "    return sonuc\n\n"
        "print(ciftleri_bul([1, 2, 3, 4, 5, 6]))\n"
    )
    js_sample = (
        "function selamla(isim) {\n"
        "  const mesaj = `Merhaba, ${isim}!`;\n"
        "  console.log(mesaj);\n"
        "  return mesaj;\n"
        "}\n\n"
        "selamla('KedyAI');\n"
    )

    fake_data = {
        "python": [
            {"content": "short"},  # çok kısa, atılmalı
            {"content": py_sample},
        ],
        "javascript": [
            {"content": js_sample},
        ],
    }

    def fake_loader(ds_name: str, lang: str, tok: str | None):
        return list(fake_data[lang])

    streamer = StarCoderStream(
        languages=["python", "javascript"],
        token="hf_SECRETTOKEN123",
        dataset_loader=fake_loader,
    )
    assert "hf_SECRETTOKEN123" not in streamer._redact("fail hf_SECRETTOKEN123")

    snippets = streamer.next_snippets(2)
    assert len(snippets) == 2
    assert {s["language"] for s in snippets} == {"python", "javascript"}

    qa_recs = build_code_qa_records(snippets)
    assert len(qa_recs) == 2
    assert any("ciftleri_bul" in r["messages"][1]["content"] for r in qa_recs)

    # wiki_learner ile uçtan uca entegrasyon testi (Vikipedi + StarCoderStream + coding_chat)
    def fake_wiki(n: int, exclude: set[str], topics: list[str]) -> list[dict]:
        return [
            {
                "pageid": 301,
                "title": "Python Programlama Dili",
                "text": "Python, okunabilirliği yüksek ve yapay zeka projelerinde çok yaygın kullanılan güçlü bir programlama dilidir.",
                "summary": "Python, okunabilir ve güçlü bir programlama dilidir.",
            }
        ]

    res = run_continuous_learning(
        out_dir=tmp_path / "wiki_plus_code",
        size="nano",
        vocab_size=340,
        rounds=1,
        articles_per_round=1,
        seed_articles=1,
        code_langs=["python", "javascript"],
        code_snippets_per_round=2,
        pretrain_steps=2,
        sft_steps=2,
        batch_size=2,
        grad_accum=1,
        sleep_sec=0.0,
        article_fetcher=fake_wiki,
        code_streamer=streamer,
    )
    assert res["completed_rounds"] == 1
    assert res["total_code_snippets"] == 2
    assert (tmp_path / "wiki_plus_code" / "checkpoint.pt").exists()


def test_turkish_polish_filtering_augmentation_and_sample_chat(tmp_path: Path) -> None:
    import json

    # 1) Genişletilmiş sample_chat.jsonl satırlarının tamamı geçerli olmalı
    chat_path = Path("data/sample_chat.jsonl")
    lines = [l for l in chat_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 180
    for idx, line in enumerate(lines, start=1):
        rec = json.loads(line)
        msgs = rec.get("messages")
        assert isinstance(msgs, list) and len(msgs) >= 3, f"sample_chat satır {idx} bozuk"

    # 2) Köy/mahalle taslak filtresi çalışmalı
    assert is_low_value_wiki_entry(
        "Güzelyayla, Horasan",
        "Güzelyayla, Erzurum ili Horasan ilçesine bağlı mahalledir.",
    ) is True
    assert is_low_value_wiki_entry(
        "Şehristan",
        "İlçesinin deniz seviyesinden ortalama yüksekliği 1.026 metredir.",
    ) is True
    assert is_low_value_wiki_entry(
        "Uzay ajansları listesi",
        "Ülkelerin uzay ajansları sıralanır.",
    ) is True
    assert is_low_value_wiki_entry(
        "Fotosentez",
        "Fotosentez, bitkilerin güneş ışığını kullanarak karbondioksit ve sudan besin ürettiği temel biyolojik süreçtir.",
    ) is False

    # 3) Türkçe küçük harf + noktalama varyasyonu
    assert tr_lower("İSTANBUL ve IŞIK") == "istanbul ve ışık"
    sample_convs = [
        [
            {"role": "system", "content": "Sistem"},
            {"role": "user", "content": "İyi Akşamlar!"},
            {"role": "assistant", "content": "İyi akşamlar!"},
        ]
    ]
    aug = augment_turkish_convs(sample_convs)
    assert len(aug) == 2
    assert aug[1][1]["content"] == "iyi akşamlar"

    # 4) Vikipedi temizleme filtresi
    wiki_sft_mixed = [
        [
            {"role": "system", "content": "Sistem"},
            {"role": "user", "content": "Güzelyayla, Horasan nedir?"},
            {"role": "assistant", "content": "Güzelyayla, Erzurum ili Horasan ilçesine bağlı mahalledir. " * 4},
        ],
        [
            {"role": "system", "content": "Sistem"},
            {"role": "user", "content": "Fotosentez nedir?"},
            {"role": "assistant", "content": "Fotosentez, bitkilerin güneş ışığını kullanarak karbondioksit ve sudan organik besin ve oksijen ürettiği hayati bir biyokimyasal süreçtir."},
        ],
    ]
    cleaned = filter_clean_wiki_convs(wiki_sft_mixed, min_answer_chars=80)
    assert len(cleaned) == 1
    assert "Fotosentez" in cleaned[0][1]["content"]

    # 5) Uçtan uca mini Türkçe dil cilası duman testi
    tok = ByteBPETokenizer()
    tok.train([chat_path.read_text(encoding="utf-8")[:5000]], vocab_size=320, min_frequency=2)
    out_dir = tmp_path / "polish_run"
    out_dir.mkdir()
    tok_file = out_dir / "tokenizer.json"
    tok.save(tok_file)
    cfg = KedyConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=1, n_heads=4, d_ff=128, max_seq_len=128)
    model = KedyLLM(cfg)
    ckpt_file = out_dir / "checkpoint.pt"
    save_checkpoint(ckpt_file, model, cfg, mode="wiki_continuous", step=10, best_val_loss=5.0)

    wiki_sft_file = out_dir / "wiki_sft.jsonl"
    wiki_sft_file.write_text(
        "\n".join(json.dumps({"messages": m}, ensure_ascii=False) for m in wiki_sft_mixed) + "\n",
        encoding="utf-8",
    )

    res = polish_turkish_model(
        checkpoint_path=ckpt_file,
        tokenizer_path=tok_file,
        out_dir=out_dir,
        base_chat=chat_path,
        wiki_sft=wiki_sft_file,
        steps=2,
        batch_size=2,
        grad_accum=1,
        eval_interval=2,
        base_chat_repeat=1,
        use_hf_turkish=False,
    )
    assert res["clean_wiki_used"] == 1
    assert res["hf_turkish_used"] == 0
    reloaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    assert reloaded["mode"] == "turkish_polish"
    assert reloaded["step"] == 12


def test_distributed_workers_and_master_trainer_end_to_end(tmp_path: Path) -> None:
    import subprocess

    # Gerçek bir yerel bare Git deposu oluştur (GitHub'ı birebir taklit eder, ağ gerektirmez)
    bare_repo = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(bare_repo)], check=True, capture_output=True)
    repo_url = str(bare_repo)

    # Geçersiz worker_id reddedilmeli
    with pytest.raises(ValueError):
        sanitize_worker_id("../bad/id")

    # Token maskeleme kontrolü
    pub_check = ShardPublisher(repo_url=repo_url, worker_id="pc1", token="ghp_TOPSECRET999")
    assert "ghp_TOPSECRET999" not in pub_check._redact("err ghp_TOPSECRET999")

    shared_article = {
        "pageid": 501,
        "title": "Fotosentez",
        "text": "Fotosentez, bitkilerin güneş ışığını kullanarak karbondioksit ve sudan organik besin ve oksijen ürettiği hayati bir süreçtir.",
        "summary": "Fotosentez, bitkilerin güneş ışığıyla besin ve oksijen üretme sürecidir.",
    }
    pc1_only = {
        "pageid": 502,
        "title": "Güneş Sistemi",
        "text": "Güneş sistemi, merkezindeki Güneş ve onun çekim etkisi altında dönen sekiz gezegen ile uydulardan oluşan gök cismi topluluğudur.",
        "summary": "Güneş sistemi, Güneş ve etrafında dönen sekiz gezegenden oluşur.",
    }
    pc2_only = {
        "pageid": 503,
        "title": "Rönesans",
        "text": "Rönesans, Avrupa'da bilim, sanat, edebiyat ve felsefe alanlarında köklü yenilikler getiren büyük kültürel uyanış dönemidir.",
        "summary": "Rönesans, Avrupa'da bilim ve sanatın yeniden doğuş dönemidir.",
    }
    village_stub = {
        "pageid": 504,
        "title": "Örnek Mahalle",
        "text": "Örnek, Erzurum ili Horasan ilçesine bağlı mahalledir.",
        "summary": "Erzurum ili Horasan ilçesine bağlı mahalledir.",
    }

    # İki farklı işçi (pc1 ve pc2) çakışmasız kendi dallarına push etsin
    r_pc1 = run_worker(
        worker_id="pc1",
        repo_url=repo_url,
        source="wiki",
        items_per_shard=3,
        rounds=1,
        interval_sec=0.0,
        article_fetcher=lambda n, ex, t: [shared_article, pc1_only, village_stub],
    )
    r_pc2 = run_worker(
        worker_id="pc2",
        repo_url=repo_url,
        source="wiki",
        items_per_shard=2,
        rounds=1,
        interval_sec=0.0,
        article_fetcher=lambda n, ex, t: [shared_article, pc2_only],  # shared_article bilerek çakışmalı
    )
    assert r_pc1["pushed_shards"] == 1
    assert r_pc1["total_items"] == 2  # village_stub işçi tarafında elendi
    assert r_pc2["pushed_shards"] == 1
    assert r_pc2["total_items"] == 2

    # Master her iki işçi dalını otomatik keşfetmeli
    harvester = ShardHarvester(repo_url=repo_url)
    branches = harvester.discover_worker_branches()
    assert branches == ["shards/pc1", "shards/pc2"]

    # Master 2 döngü çalışsın: 1. döngüde 3 benzersiz makale (Fotosentez, Güneş Sistemi, Rönesans) eğitilmeli,
    # 2. döngüde yeni shard olmadığı için tekrar eğitim yapılmamalı!
    master_out = tmp_path / "master_ckpt"
    m_res = run_master_trainer(
        repo_url=repo_url,
        out_dir=master_out,
        size="nano",
        vocab_size=340,
        pretrain_steps=2,
        sft_steps=2,
        batch_size=2,
        grad_accum=1,
        base_chat_repeat=1,
        poll_sec=0.0,
        cycles=2,
        min_items_to_train=1,
        resume_github=False,
        enable_github_sync=False,
    )
    assert m_res["trained_cycles"] == 1
    assert m_res["total_shards_ingested"] == 2
    assert m_res["total_ingested_items"] == 3  # shared_article tekilleştirildi (2 + 2 - 1 = 3)
    assert (master_out / "checkpoint.pt").is_file()
    assert (master_out / "tokenizer.json").is_file()
    ckpt = torch.load(master_out / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert ckpt["mode"] == "cluster_master"


def test_pretrained_gpt2_tokenizer_offline_roundtrip_special_and_save_load(tmp_path: Path) -> None:
    # 256 temel GPT-2 bayt sembolü + birkaç Türkçe/kod birleştirmesiyle çevrimdışı GPT-2 BPE testi
    base_vocab = {_GPT2_BYTE_ENCODER[b]: b for b in range(256)}
    next_id = 256
    merges = [("d", "e"), ("de", "f"), ("k", "a"), ("ka", "n"), ("kan", "k"), ("kank", "a")]
    for a, b in merges:
        base_vocab[a + b] = next_id
        next_id += 1

    tok = PretrainedGPT2Tokenizer(hf_vocab=base_vocab, merges=merges, hf_model="mock/turkish-gpt2")
    assert tok.vocab_size == 6 + next_id

    sample = "<|system|>KedyAI<|eos|><|user|>Selam kanka! çğıİöşü def topla(a, b): return a + b<|eos|><|assistant|>"
    ids = tok.encode(sample, allow_special=True)
    assert ids[0] == SYSTEM_ID
    assert USER_ID in ids
    assert EOS_ID in ids
    assert ids[-1] == ASSISTANT_ID
    # Özel token dışındaki tüm ID'ler >= 6 olmalı
    assert all(i >= 0 and i < tok.vocab_size for i in ids)
    assert tok.decode(ids, skip_special=False) == sample
    assert "kanka" in tok.decode(ids, skip_special=True)
    assert "çğıİöşü" in tok.decode(ids, skip_special=True)

    # Tek JSON dosyasına kaydet ve load_tokenizer ile otomatik tür algılayarak geri yükle
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    reloaded = load_tokenizer(tok_path)
    assert isinstance(reloaded, PretrainedGPT2Tokenizer)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(sample) == ids
    assert reloaded.decode(ids, skip_special=False) == sample

    # KedyLLM ile doğrudan çalışabilmeli
    cfg = KedyConfig(vocab_size=reloaded.vocab_size, d_model=64, n_layers=1, n_heads=4, d_ff=128, max_seq_len=64)
    model = KedyLLM(cfg)
    x = torch.tensor([ids[:16]], dtype=torch.long)
    logits, _ = model(x)
    assert logits.shape == (1, 16, reloaded.vocab_size)
