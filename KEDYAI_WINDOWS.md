# KedyAI • Öğrenme sürümü

## İlk deneme

1. KedyAI.exe dosyasını aç. Üst menüden **KedyAI · Deneysel** seç. Sağ üstteki **Eğitim** düğmesi yeni sürümü ayırt eder.
2. Bir soru sor. Cevap yanlışsa **Yanlış** ile işaretle. Bu işlem o soru için varsa onayı geri çeker. Hatalı yanıt eğitime girmez.
3. **Beğen / Düzelt** ile yanıtı düzenle veya **Öğretmene sor** ile yerel bir taslak al. Yalnızca en son soru Ollama'ya gider. Öğretmen kurulu qwen2.5-coder:7b kullanır. Uygulama gerekirse yerel servisi başlatıp sorgu sonrasında kendi açtığı servisi kapatır. Modelin açılması zaman alabilir.
4. Öneriyi kontrol et. Kısa, doğrulanabilir ve bağlamdan bağımsız yanıtları **Onayla ve kaydet** ile sakla. Yanlış bilgileri düzelt. Kişisel bilgileri ve özel belge içeriğini onaylama. Orijinal sohbet değişmez.
5. Yeni sohbette aynı soruyu sor. Yerleşik KedyAI, onaylı yanıtı anında getirir. Yazımdaki noktalama işaretleri önemlidir. Bu, model ağırlıklarına öğrenme kazandırmaz.
6. **Eğitim** bölümünde kayıtları düzenle, kaldır veya JSONL olarak dışa aktar. **Test et** ile başlangıç ölçümü al. **Eğit ve karşılaştır** onaylı tüm yanıtlarla yeni bir aday eğitir. Bu aşama isteğe bağlıdır ve elle başlatılır. Aynı havuzla tekrar tekrar eğitim yapmak ezberlemeye yol açabilir.

## Nasıl değerlendiriliyor?

Yalnızca yerleşik KedyAI modelinin son Transformer bloğu, CPU üzerinde iki tur güncellenir. Seçili dış modeller ve Ollama değişmez. Üstteki ilerleme çubuğu adım sayısını ve kaybı gösterir. Uzun örnekleri kesmek yerine kısaltmanı ister.

Sekiz kısa Türkçe soru kullanılır. Aynı soruyla onaylanan örnekler testten çıkarılır. En az dört soru kalmalıdır. İlk 14 çıktı tokenında beklenen sözcük aranır. Anahtar sözcüğün geçmesi cevabın doğru olduğunu kanıtlamaz. Bu ölçüm genel zekâ veya doğruluk yüzdesi değildir.

Adayın onaylı örneklerde kaybı azalmalı, test kaybı %0,5'ten fazla yükselmemeli, daha önce eşleşen bir soru kaybedilmemelidir. Eşik geçilmezse mevcut sürüm zaten etkin kalır. Geçerse yeni dosya tekrar yüklenerek doğrulanır ve etkin sürüm işaretçisi değişir. **Önceki sürüm** bir basamak geri döner. **Durdur** isteği devam eden işlem basamağından sonra uygulanır.

## Gizlilik ve depolama

%LOCALAPPDATA%\KedyAI içinde kedyai.sqlite sohbet, not, geri bildirim ve son kontrol sonuçlarını içerir. versions klasöründeki her kabul edilen sürüm yaklaşık 131 MB yer kaplar. Veriler şifreli değildir. İlk model uygulama klasöründe korunur. Havuzdan kaldırmak veya sohbet silmek geçmiş model ağırlıklarını değiştirmez. Eski sürümler saklanır. Onaylı yanıtlar ve Hafızam notları tüm sohbetlere açıktır. Belge araması sohbet bazındadır.

Aşağıdaki genel kılavuzda kaynak kod, belge türleri ve CUDA eğitim komutları yer alır.

# KedyAI • Windows ve eğitim notları

## Masaüstü

Windows x64 paketini tam olarak açıp KedyAI.exe dosyasını çalıştır. _internal klasörü uygulamanın yanında kalmalı. Paket imzasızdır. Python veya ekran kartı gerektirmez.

- Üst menüde **KedyAI · Deneysel** kendi projenin yayımlanmış modelini CPU ile çalıştırır. Kısa sohbetleri tercih et. Bu eski modelde tokenizer kimliği yok. Sözlük boyutu ve örnek yanıt denetlendi. Model doğru bilgi garantisi vermez.
- **Yerel arama** eşleşen belge parçalarını ve hazır yanıtları getirir. Üretken model kullanmaz. Eklenen TXT, MD ve metin içeren PDF'ler yalnızca ilgili sohbette aranır. PDF taramalarında OCR yok. Dosya başına 12 MB, 200 sayfa ve 1,5 milyon karakter sınırı var. § işareti metin parçasının sırasını gösterir.
- **Hafızam** kısmına açıkça kaydettiğin notlar tüm sohbetlerde aranır. Örneğin “Sevdiğim renk mavi” notunu ekleyip yerel aramada “renk” yaz. Sohbeti silmek ortak notları silmez.
- FTS5 dizini kelime ve ön ek eşleşmelerini sıralar. KedyAI, kısa bağlamı nedeniyle ilk eşleşmenin başından en fazla 125 karakter alır. Sonuç altında ilgili bölüm ayrıca gösterilir. Uzun sorularda bağlam kesilebilir. Çok sayıda belge için sorgunda ayırt edici terimler kullan.
- **KedyAI .pt aç** ile yanında tokenizer.json bulunan güvenilir bir model seç. **Yerel Ollama modeli** isteğe bağlıdır. Kendi kurulu model adını gir. Bu seçenek son 7 mesajı ve en fazla 4 eşleşmeyi 127.0.0.1 üzerindeki Ollama servisine gönderir. Özel belgeler için yalnızca tamamen yerel modeller kullan.
- Enter gönderir, Shift+Enter yeni satır ekler. SQLite dosyası %LOCALAPPDATA%\KedyAI\kedyai.sqlite altında şifrelenmeden saklanır. Eklerin metin kopyaları ve sohbetler eğitim hattına aktarılmaz. Bir belgeyi silmek eski yanıtlardaki alıntıları kaldırmaz.
- Uygulamadaki ağırlıklar https://github.com/kediberil/kedyai/releases/tag/latest-checkpoint sürümünden, tokenizer ise weights dalından alınmıştır. Yeni eğitim bu dosyaların üzerine yazmaz.

## Geliştirici kurulumu

Kaynak paketi 9fc5eda temelindeki Python modüllerini, örnekleri, testleri ve değişiklikleri içerir. Model ağırlıkları Windows paketindedir. Kaynaktan çalıştırırken uygulamanın _internal/models klasörünü desktop.py yanına models adıyla kopyalayabilirsin.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt numpy pypdf
python -m pytest tests -q
python desktop.py
```

Python 3.12 ile denendi. Windows paketini yeniden oluşturmak için CPU PyTorch ve PyInstaller kullan.

```powershell
python -m pip install pyinstaller
python -m PyInstaller --windowed --onedir --name KedyAI --add-data "models;models" --add-data "data/sample_chat.jsonl;data" desktop.py
```

## Veri ve eğitim

```powershell
python -m kedyai.collect_tr --topics "Astronomi" "Bilgisayar bilimi" --count 10 --output tr.jsonl --corpus tr.txt
python -m kedyai.collect_tr --files data/sample_pretrain.txt --output tr.jsonl --corpus tr.txt
python -m kedyai.train --mode pretrain --data tr.txt --size nano --steps 20 --batch-size 2 --grad-accum 2 --out-dir checkpoints/deneme
python -m kedyai.train --mode pretrain --data tr.txt --resume checkpoints/deneme/checkpoint_last.pt --out-dir checkpoints/deneme --steps 10 --batch-size 2
python -m kedyai.benchmark_gpu --steps 20
```

JSONL dosyası kaynak bilgilerini tutar ve aynı metni ikinci kez eklemez. --corpus her çalışmada belirtilen TXT çıktısını yeniden yazar. Girdiyle aynı yolu kullanma. Türkçe sözcük, uzunluk, tekrar, e-posta ve telefon filtreleri sezgiseldir. Eğitim öncesinde lisansları, kişisel verileri, doğruluğu ve konu dağılımını denetle. Vikipedi kaynağını ve katkıcı geçmişini koru. Örnek veri kümesindeki dört Vikipedi kaydında kaynak URL'leri bulunur. Lisans bağlantısı https://creativecommons.org/licenses/by-sa/4.0/

GPU eğitimi için uyumlu NVIDIA sürücüsü ve CUDA etkin PyTorch gerekir. Masaüstü paketindeki CPU kitaplıkları bundan bağımsızdır. Karşılaştırma aynı nano modeli ve sentetik girdileri kullanır, ısınma sonrasında üç turun ortancasını verir.

## Kaydetme ve sınırlar

- Yeni kayıtlar tokenizer kimliğini ve eğitim durumunu içerir. Eski kayıtlar yalnızca boyut denetiminden geçer. Aynı modda --resume ile optimizer ve adım sayısı devam eder. --steps ek adım sayısıdır. Öğrenme hızı takvimi yeniden başlar. Örnek sırası ve rastgelelik birebir devam etmez. Farklı eğitim modlarında optimizer sıfırlanır.
- Master eğitiminde eşik altındaki dosyalar sonraki taramada yeniden okunur. Başarılı kayda kadar işçi dallarını koru. Eski sürümün daha önce işlenmiş saydığı veriler otomatik geri kazanılmaz. Yeni kayıtta dosya ve veri kimlikleri birlikte tutulur. Eğitim durumu model dosyalarını büyütür.
- Ön eğitimde token dizisi önce ayrılır, sonra pencereler oluşturulur. Aynı SFT girdileri bir grupta tutulur. Sürekli eğitimde önceki turlarda görülen benzer metinler bulunabilir. Nihai kalite için ayrı ve sabit test kümesi kullan.
- Yama için temiz depo kökünde önce git apply --check KedyAI.patch, ardından git apply KedyAI.patch çalıştır. Kaynak arşivi zaten günceldir. Test iş akışı GitHub'a gönderildiğinde etkinleşir.
