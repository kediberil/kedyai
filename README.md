# KedyAI — Sıfırdan Türkçe Mini-LLM

**KedyAI**, modern büyük dil modellerinin (Llama / Qwen / Gemma) temel yapı taşlarını kullanarak **tamamen sıfırdan** PyTorch ile yazılmış eğitici bir Türkçe Decoder-only Transformer sohbet modelidir.

Hazır bir model ağırlığı kullanılmaz; tokenizer'ı, sinir ağı katmanlarını, eğitim döngüsünü ve sohbet arayüzünü kendin çalıştırıp geliştirebilirsin.

---

## Mimari Genel Bakış

```text
Türkçe Metin
    │
    ▼
Byte-Level BPE Tokenizer  (kedyai/tokenizer.py)
  • 0..5 özel tokenlar: <|pad|>, <|bos|>, <|eos|>, <|system|>, <|user|>, <|assistant|>
  • 6..261 ham UTF-8 baytları (ç, ğ, ı, İ, ö, ş, ü için %100 kayıpsız, <unk> yok)
  • 262+ öğrenilen BPE birleştirmeleri
    │
    ▼
Token Embedding  (tok_emb)
    │
    ▼
N × Transformer Decoder Bloğu  (kedyai/model.py)
  ├─ Pre-RMSNorm → Causal Self-Attention (RoPE + SDPA) → Residual
  └─ Pre-RMSNorm → SwiGLU Feed-Forward Network        → Residual
    │
    ▼
Final RMSNorm → lm_head (tok_emb ile weight-tied) → Sonraki Token Olasılıkları
    │
    ├─ Aşama 1: Ön-eğitim (Pretrain)  → Ham Türkçe metinden dil öğrenme
    └─ Aşama 2: İnce Ayar (SFT)       → Sohbet şablonu (-100 maskeli) ile asistan olma
    │
    ▼
Terminal / Colab Sohbet Arayüzü  (kedyai/chat.py)
```

---

## Klasör Yapısı

```text
c:\kedyai\
├── kedyai\
│   ├── __init__.py       # Ana sınıf dışa aktarımları
│   ├── tokenizer.py      # Sıfırdan Byte-Level BPE tokenizer
│   ├── model.py          # KedyConfig, RMSNorm, RoPE, CausalSelfAttention, SwiGLU, KedyLLM
│   ├── dataset.py        # PretrainDataset, ChatSFTDataset, sohbet şablonu
│   ├── train.py          # Ön-eğitim ve SFT eğitim betiği (AMP + cosine LR destekli)
│   ├── chat.py           # Etkileşimli terminal sohbet arayüzü
│   ├── github_sync.py    # Güvenli arka plan GitHub checkpoint senkronizasyonu
│   ├── wiki_learner.py   # Canlı Türkçe Vikipedi + StarCoderData sürekli öğrenme motoru
│   ├── code_stream.py    # 0 GB disk harcayan bigcode/starcoderdata kod akışı (streaming=True)
│   ├── polish_turkish.py # Köy taslaklarını temizleyen + Türkçe sohbeti genişleten dil cilası
│   ├── shard_worker.py   # 5+ PC / CPU Colab için çakışmasız dağıtık veri toplayıcı işçi
│   ├── master_trainer.py # Tüm işçi dallarını (shards/*) toplayıp tek GPU'da eğiten ana eğitimci
│   ├── download_model.py # GitHub'daki son KedyAI ağırlığını bilgisayara indirir
│   └── coder_chat.py     # QLoRA KedyAI Coder yerel (çevrimdışı) sohbet arayüzü
├── data\
│   ├── sample_pretrain.txt   # Başlangıç Türkçe ön-eğitim metni
│   ├── sample_chat.jsonl     # Başlangıç Türkçe sohbet veri seti (190 diyalog)
│   └── coding_chat.jsonl     # Türkçe çoklu-dil kodlama soru-cevap veri seti
├── notebooks\
│   ├── kedyai_colab.ipynb            # Temel Google Colab GPU eğitim defteri
│   ├── kedyai_wiki_continuous.ipynb  # Ayrıntılı rehber + canlı Vikipedi sürekli öğrenme defteri
│   ├── kedyai_worker_colab.ipynb     # 5+ PC / ücretsiz CPU Colab veri toplayıcı işçi defteri
│   ├── kedyai_master_colab.ipynb     # 1 GPU ana eğitimci (tüm işçilerin verisini tek beyinde eğitir)
│   ├── kedyai_coder_lora.ipynb       # KedyAI Coder (Qwen2.5-Coder-3B + 4-bit QLoRA) defteri
│   └── kedyai_all_in_one.ipynb       # Tek defterde hem Sıfırdan Vikipedi AI hem 3B QLoRA Coder!
├── tests\
│   └── test_kedyai.py        # Birim ve duman (smoke) testleri
├── requirements.txt
└── README.md
```

---

## Hızlı Başlangıç (Windows / Yerel)

> **Not:** Bu bilgisayarda varsayılan `python` komutu Python 3.15 olabilir. PyTorch uyumluluğu için sanal ortamı **`py -3.13`** ile oluştur.

### 1. Sanal Ortam ve Kurulum

**CPU ile hızlı test (önerilen ilk kurulum):**
```powershell
cd c:\kedyai
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install pytest
```

**RTX 3050 (CUDA) ile yerel GPU hızlandırması:**
```powershell
cd c:\kedyai
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu124 torch
```
*(Sürücü sürümüne göre güncel PyTorch CUDA kurulum komutunu `pytorch.org` üzerinden kontrol edebilirsin.)*

### 2. Testleri Çalıştır
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Ön-Eğitim (Pretrain)
```powershell
.\.venv\Scripts\python.exe -m kedyai.train `
  --mode pretrain `
  --size nano `
  --data data\sample_pretrain.txt `
  --vocab-size 1024 `
  --steps 200 `
  --batch-size 8 `
  --eval-interval 25 `
  --out-dir checkpoints
```

### 4. Sohbet İnce Ayarı (SFT)
```powershell
.\.venv\Scripts\python.exe -m kedyai.train `
  --mode sft `
  --data data\sample_chat.jsonl `
  --resume checkpoints\checkpoint.pt `
  --tokenizer checkpoints\tokenizer.json `
  --steps 200 `
  --batch-size 8 `
  --eval-interval 25 `
  --out-dir checkpoints
```

### 5. KedyAI ile Sohbet Et!
```powershell
.\.venv\Scripts\python.exe -m kedyai.chat `
  --checkpoint checkpoints\checkpoint.pt `
  --tokenizer checkpoints\tokenizer.json
```
Sohbet sırasında kullanabileceğin komutlar:
- `/sifirla` — Konuşma geçmişini temizler
- `/yardim` — Komutları gösterir
- `/cikis` — Sohbetten çıkar

---

## Google Colab GPU ile Eğitim

Daha akıcı ve bilgili bir model eğitmek için [notebooks/kedyai_colab.ipynb](notebooks/kedyai_colab.ipynb) dosyasını Google Colab'a yükle:

1. Colab'da **Runtime → Change runtime type → T4 GPU** seç.
2. `.venv` ve `checkpoints` hariç `kedyai` klasörünü `.zip` yapıp yükle (veya GitHub'dan klonla).
3. İsteğe bağlı olarak HuggingFace `datasets` ile büyük Türkçe metin/sohbet verisi hazırla.
4. Ön-eğitim ve SFT hücrelerini çalıştır.
5. Çıkan `checkpoint.pt` ve `tokenizer.json` dosyalarını indirip yerelde `kedyai.chat` ile kullan!

---

## Sürekli Türkçe Vikipedi + StarCoderData Kod Akışı (%100 Sıfırdan KedyAI)

Hiçbir hazır AI modeli kullanmadan, **%100 sıfırdan KedyAI**'nın her turda canlı Türkçe Vikipedi (`tr.wikipedia.org`) + **0 GB disk harcayan `bigcode/starcoderdata` (`streaming=True`)** kod akışından (Python, JS, HTML, CSS, SQL) sürekli öğrenmesi ve her 60 sn'de GitHub'a yedeklemesi için [notebooks/kedyai_wiki_continuous.ipynb](notebooks/kedyai_wiki_continuous.ipynb) defterini kullanabilirsin. (`HF_TOKEN` Colab Secrets'ta tanımlı olmalıdır.)

Yerelde komut satırından denemek için:
```powershell
.\.venv\Scripts\python.exe -m kedyai.wiki_learner --test-fetch --topics "yapay zeka,kediler"
.\.venv\Scripts\python.exe -m kedyai.wiki_learner --size nano --vocab-size 1024 --seed-articles 10 --rounds 3 --articles-per-round 5 --pretrain-steps 20 --sft-steps 20 --grad-accum 1
```

- **Hazır Türkçe Tokenizer Desteği (`--hf-tokenizer`):** Sinir ağı ağırlıkları hâlâ **%100 sıfırdan** kalmak üzere, 100 GB Türkçe metinle eğitilmiş **`ytu-ce-cosmos/turkish-gpt2`** (50.257 GPT-2 BPE sözlük + 6 KedyAI özel tokenı = 50.263) veya başka bir açık GPT-2 BPE tokenizer'ını sıfır harici bağımlılıkla (`PretrainedGPT2Tokenizer`) takabilirsin:
```powershell
.\.venv\Scripts\python.exe -m kedyai.train --mode pretrain --size small --hf-tokenizer ytu-ce-cosmos/turkish-gpt2 --data data\sample_pretrain.txt --steps 200
```

- **Türkçe Dil Cilası (`kedyai.polish_turkish`):** Mevcut `checkpoints/wiki/checkpoint.pt` ağırlığı üstünde köy/mahalle taslaklarını eleyip 240+ günlük küçük/büyük harfli Türkçe sohbet + açık Türkçe soru-cevap verisiyle (`--use-hf-turkish`) akıcı Türkçe konuşma cilası yapar:
```powershell
.\.venv\Scripts\python.exe -m kedyai.polish_turkish --steps 1200 --use-hf-turkish
```

---

## Çoklu Cihaz / 2+ İşçi + 1 Ana GPU Dağıtık Mimari

İki işçi bilgisayara sıkıştırılmış maksimum verim düzeni (isteğe göre 3+ PC de eklenebilir, **sıfır Git çakışması**):
1. **İşçi cihazlar (ücretsiz CPU Colab yeterlidir — 0 GPU kredisi!):**
   [notebooks/kedyai_worker_colab.ipynb](notebooks/kedyai_worker_colab.ipynb) defterini aç:
   - **1. PC (`WORKER_ID = 'pc1'`):** Tüm 25+ konulu temiz Türkçe Vikipedi (`shards/pc1`, 50 makale/paket, köy/mahalle taslakları elenir).
   - **2. PC (`WORKER_ID = 'pc2'`):** Tüm açık doğal Türkçe sohbet & soru-cevap verisi (`shards/pc2`, 80 diyalog/paket).
   - *(İleride 3. PC eklersen `'pc3'` otomatik kodlama akışına hazırdır.)*
2. **1 Ana GPU Eğitimcisi (Master Trainer):**
   [notebooks/kedyai_master_colab.ipynb](notebooks/kedyai_master_colab.ipynb) defterini 1 GPU'lu Colab'da aç. Tüm `shards/*` dallarını otomatik keşfeder, SHA-256 hash ile tekilleştirir ve tek KedyAI beyninde eğitip `weights` / `latest-checkpoint` üzerine yedekler.

---

## KedyAI Coder — Büyük Proje Kodlama AI (QLoRA Fine-Tuning)

Gerçek büyük projeler yazabilen Türkçe kodlama asistanı için [notebooks/kedyai_coder_lora.ipynb](notebooks/kedyai_coder_lora.ipynb) defteri **`Qwen/Qwen2.5-Coder-3B-Instruct`** temel modelini Google Colab T4/L4 GPU üzerinde **4-bit QLoRA** ile [data/coding_chat.jsonl](data/coding_chat.jsonl) + açık Python kod verisi üzerinde ince ayarlar ve oluşan hafif (~50–70 MB) LoRA adaptörünü otomatik olarak GitHub **`coder-lora`** dalına yükler.

Adaptörü `checkpoints/kedyai_coder_lora` içine indirdikten sonra kendi bilgisayarında (RTX 3050 4GB veya CPU) çalıştırmak için:
```powershell
.\.venv\Scripts\python.exe -m pip install transformers peft accelerate bitsandbytes
.\.venv\Scripts\python.exe -m kedyai.coder_chat --adapter checkpoints\kedyai_coder_lora
```
*(Temel model bir kez önbelleğe indikten sonra `--offline` bayrağıyla %100 internetsiz çalışır.)*

---

## Tek Defterde Hepsi (`kedyai_all_in_one.ipynb`)

Hem **Sıfırdan KedyAI (34M + Canlı Vikipedi)** hem **KedyAI Coder (3B QLoRA: Kodlama + Sohbet + Vikipedi)** eğitimini tek bir Google Colab oturumunda ve tek GPU kredisiyle sırayla çalıştırmak için [notebooks/kedyai_all_in_one.ipynb](notebooks/kedyai_all_in_one.ipynb) defterini kullanabilirsin. Bölüm A bittiğinde GPU belleğini temizleyip topladığı Vikipedi soru-cevaplarını otomatik olarak Bölüm B'ye aktarır ve iki modeli de GitHub'a (`weights` / `latest-checkpoint` ve `coder-lora`) yedekler.

---

## GitHub'a İlk Yükleme ve Colab Otomatik Senkronizasyon

> **Güvenlik:** GitHub token'ını **asla** kod dosyalarına, README'ye veya git komutlarına açıkça yazma.

### 1. Projeyi GitHub'a İlk Kez Yükle (`c:\kedyai`)
GitHub'da boş bir `kedyai` reposu açtıktan sonra PowerShell'de çalıştır (`.gitignore` sayesinde `.venv/` ve `checkpoints/` hariç tutulur):
```powershell
cd c:\kedyai
git init -b main
git add .
git commit -m "KedyAI ilk sürüm"
git remote add origin https://github.com/KULLANICI_ADIN/kedyai.git
git push -u origin main
```

### 2. Token'ı Google Colab Secrets'a Ekle
1. Google Colab'da [notebooks/kedyai_colab.ipynb](notebooks/kedyai_colab.ipynb) dosyasını aç.
2. Sol menüdeki **🔑 (Secrets)** simgesine tıkla.
3. **Name:** `GITHUB_TOKEN`, **Value:** oluşturduğun Fine-grained token (`Contents: Read and write` yetkili) ekle.
4. **Notebook access** anahtarını aç.

### 3. Otomatik Senkronizasyon Nasıl Çalışır?
Colab defterindeki `GitHubAutoSync` ([kedyai/github_sync.py](kedyai/github_sync.py)) eğitim sürerken her **60 saniyede bir** `checkpoints/pretrain` ve `checkpoints/sft` klasörlerini kontrol eder:
- **`checkpoint.pt` < 95 MB** (`nano`, `micro`): Geçmişi şişirmeden tek commit'lik **`weights` dalına** (`checkpoint.pt`, `tokenizer.json`, `sync_info.json`) otomatik force-push yapar.
- **`checkpoint.pt` ≥ 95 MB** (`small` ~130 MB gibi büyük modeller): GitHub'ın 100 MB sınırına takılmamak için ağırlığı otomatik olarak **GitHub Releases → `latest-checkpoint`** etiketine yükler; `weights` dalına ise `tokenizer.json` ve indirme bağlantılı `sync_info.json` gönderir.
- Token hiçbir zaman `.git/config` dosyasına veya log çıktısına yazılmaz; yalnızca bellekten `http.extraheader` ile iletilir ve hata çıktılarında `***` ile maskelenir.

---

## Model Boyutları ve Gerçekçi Beklentiler

| Preset | Katman / Boyut (`d_model`) | Bağlam (`max_seq_len`) | Yaklaşık Parametre* | Önerilen Ortam | Gerçekçi Kullanım |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `nano` | 4 katman / 192 | 256 | ~2.0M (1,967,808) | CPU / RTX 3050 | Mimarinin öğrenilmesi, hızlı duman testleri |
| `micro` | 6 katman / 384 | 512 | ~11.0M (11,015,040) | RTX 3050 (4GB) / Colab T4 | Basit Türkçe kalıplar, dar konulu mini sohbet botu |
| `small` | 10 katman / 512 | 512 | ~32.6M (32,647,680) | Colab T4 / L4 / A100 | Geniş veriyle (50MB+ metin) daha akıcı Türkçe cümleler |

*\*Sözlük boyutuna (`vocab_size`) göre küçük farklılık gösterir; `tok_emb` ve `lm_head` ağırlıkları paylaşıldığı (weight-tied) için parametreler çift sayılmaz.*

> **İpucu:** Sıfırdan eğitilen küçük bir modelin ChatGPT gibi her şeyi bilmesi beklenmez. **Veri kalitesi + çeşitliliği + yeterli eğitim adımı** ne kadar artarsa KedyAI o kadar doğal Türkçe konuşur.
