# Akıllı Teknik Destek Sistemi

Teknik destek taleplerini sınıflandırıp ekiplere yönlendiren, ilgili bilgi
kaynaklarını bulan ve çözüm sürecini izleyen yerel bir web uygulaması.
Riskli veya yeterli kaynakla doğrulanamayan işlemler insan incelemesine
yönlendirilir.

## Projenin çalışma şekli

1. Kullanıcı sorun başlığı, açıklaması, etki ve aciliyet bilgisini girer.
2. Üretimde TF-IDF ve lojistik regresyon modeli sınıflandırma yapar. Sözcük
   sınırı ve Türkçe eklerine duyarlı, sınırlı ağırlıklı anahtar kelime adayı da
   aynı test kümelerinde ölçülür; TF-IDF'ten iyi olduğu doğrulanana kadar
   üretimde etkinleştirilmez.
3. RAG bileşeni kategoriye uygun teknik kılavuzları ve uygun olduğunda
   çözümlenmiş kayıtları arar. Kaynak desteği zayıfsa ajan sorguyu bir kez
   yeniden yazarak tekrar arar. Yerel Ollama modeli yalnızca bulunan kaynaklara
   dayalı yanıt üretir.
4. Ajan, yalnızca modelin izinli aracı seçmesi halinde salt-okunur örnek ağ
   tanılamasını çağırır; bu sahte araç gerçek altyapıyı sorgulamaz. Kısa
   veya belirsiz talepler için takip sorusu üretir. Critic atıfları,
   kaynak tutarlılığını, riskli işlemleri ve prompt-injection işaretlerini denetler.
   Bağımsız Critic incelemesi alınamaz veya başarısız olursa yanıt geçerli
   sayılmaz ve kayıt insan incelemesine bırakılır.
5. İnsan onayı gereken kayıtlar onaylanmadan atanamaz veya çözülemez.
6. Atama, yorum, onay, SLA uyarısı, kullanıcı geri bildirimi ve denetim kaydı
   SQLite veritabanında saklanır. Bildirimler uygulama içi kuyruğa eklenir;
   e-posta gönderimi yapılandırılmamıştır.

Uygulama prototip ve ders projesi kapsamındadır; gerçek kurum verisi veya
üretim güvenliği için sertifikalandırılmış değildir. Değerlendirme metrikleri
otomatik ölçümdür; insan değerlendirmesi yerine geçmez.

## Gereksinimler

- Windows 10/11
- Python 3.11 veya üzeri
- Ollama ve `qwen2.5:3b` modeli (yerel LLM/RAG yanıtları ve kıyaslamaları için)

LLM çalışmıyor olsa bile uygulama açılır; kaynaklı yanıt üretilemeyen kayıtlar
insan incelemesine bırakılır. LLM kıyaslaması için Ollama ve modelin hazır
olması gerekir.

## Kurulum ve başlatma

Proje klasöründe PowerShell açın ve sanal ortamı oluşturup paketleri yükleyin:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Ollama'yı [resmî indirme sayfasından](https://ollama.com/download) yükleyip
çalıştırın. Ardından PowerShell'de modeli bir kez indirin:

```powershell
ollama pull qwen2.5:3b
```

Uygulamayı başlatın:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Tarayıcıda <http://127.0.0.1:8000> adresini açın. İlk açılışta yönetici hesabı
oluşturun; daha sonra **Kullanıcılar** ekranından çalışan, teknisyen ve
onaylayıcı hesapları ekleyin. Sunucuyu durdurmak için PowerShell'de `Ctrl+C`
tuşlayın. Paketler yüklendikten sonra `start.bat` dosyasıyla da başlatabilirsiniz.
Betik, eksik sanal ortamı ve paketleri otomatik hazırlar. Uygulama 8000 portunda
zaten çalışıyorsa ikinci bir sunucu başlatmadan tarayıcıyı açar.

### Windows Uygulama Denetimi `scikit-learn` DLL'ini engellerse

Uvicorn başlangıcında `sklearn.utils._random` için `ImportError` ve
“Uygulama Denetimi ilkesi bu dosyayı engelledi” iletisi görülüyorsa uygulama
henüz açılmamıştır; Python ortamındaki yerel uzantı Windows ilkesi tarafından
engellenmiştir. Güvenlik ilkesini kapatmayın ve DLL/PYD dosyalarını güvenilmeyen
kaynaktan indirmeyin. Kurumunuzun Windows güvenlik yöneticisinden sanal
ortamdaki `sklearn\utils\_random*.pyd` dosyasını ve kurulu Python/scikit-learn
sürümlerini incelemesini, gerekiyorsa kurum politikasından onaylamasını isteyin.
Alternatif olarak, kurum tarafından onaylanmış bir Python ortamında projeyi
kurup çalıştırın. Onay veya izinli ortam sağlandıktan sonra başlatma ve test
komutlarını yeniden deneyin.

Uygulamanın App Control kapatıldıktan sonra açılması, yalnızca engelin bu
politikadan kaynaklandığını gösterir; güvenli veya teslim için uygun bir
çözüm değildir. App Control'ü yeniden etkinleştirin ve uygulamayı koruma
açıkken kullanmadan önce doğrulanmış paket için yetkili onay alın.

Ollama varsayılan olarak `http://127.0.0.1:11434` ve `qwen2.5:3b` kullanır.
Farklı bir Ollama adresi veya model seçmek için sunucuyu başlatmadan önce
`OLLAMA_HOST` ve `OLLAMA_MODEL` ortam değişkenlerini ayarlayın.

Uygulama veritabanını (`app.db`) ilk başlatmada oluşturur. Yerel test ve
değerlendirme sonuçları `data/evaluation_results.json` içine kaydedilir; bu
dosya ilk değerlendirme çalıştırılana kadar bulunmayabilir.

## Roller

- **Çalışan:** Kendi taleplerini açar, takip eder ve çözülen talebe puan verir.
- **Teknisyen:** Kayıtları inceler, kendi ekibine atama yapar ve atandığı
  kayıtları çözer.
- **Onaylayıcı:** İnsan onayı bekleyen işlemleri onaylar veya reddeder.
- **Yönetici:** Kullanıcıları yönetir; teknisyen ve onaylayıcı yetkilerine de
  sahiptir.

## Veri ve değerlendirme

Sınıflandırma verisi, Leonardo Santiago Benitez Pereira'nın
[Classification of IT Support Tickets](https://doi.org/10.5281/zenodo.7648117)
çalışmasından alınmıştır (Zenodo, 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Kaynağın test bölümü eğitim dışında tutulur. Etiketler uygulamanın altı
kategorisine eşlenir. Zenodo verisinin çok dilli olması, Türkçe kurumsal
performansı tek başına kanıtlamaz. Bunun için `data/turkish_test_tickets.json`
içinde altı kategorinin her birinden 17 kayıt içeren, eğitim cümlelerinden ayrı
hazırlanmış 102 kayıtlık dengeli sentetik test kümesi bulunur. Test etiketleri
ve beklenen kaynak kimlikleri proje ekibince tanımlanmıştır; bağımsız ikinci
bir değerlendirici tarafından henüz doğrulanmamıştır.

Bilgi tabanında altı kategorinin her biri için yedi (toplam 42) Türkçe belge
bulunur. Belgeler proje ekibi tarafından yazılmıştır; harici kaynaktan
uyarlanmamıştır. Türkçe RAG isabeti, her talep için önceden belirtilmiş belge
kimlikleriyle getirilen belge kimliklerini karşılaştırır; kategori eşleşmesini
belge isabeti olarak saymaz. Çok dilli Zenodo talepleriyle yalnızca Türkçe
bilgi tabanını eşleştirmek dil bakımından sınırlıdır; RAG kalitesinin esas
belge düzeyi ölçümü Türkçe taleplerde yapılır.

Değerlendirme ekranı ve komut satırı beş yaklaşımı iki ayrı kümede karşılaştırır:
çok dilli Zenodo ve Türkçe sentetik küme. Varsayılan ortak örnek büyüklüğü
100'dür; geçerli kıyaslama için en az 100 kayıt kullanılır (Türkçe kümede en
çok 102 kayıt). `--dataset both` ve arayüzdeki ortak karşılaştırma için üst
sınır 102'dir; yalnızca `--dataset multilingual` seçildiğinde 657'ye kadar
örnek istenebilir. Sınıflandırma, belge düzeyinde
getirim, atıf, Critic başarısızlık nedenleri, çekimserlik, takip sorusu, araç ve
yeniden arama adımları; gecikme ve token ölçümleri raporlanır. Oranlara Wilson
%95 güven aralıkları eklenir. Kıyaslamayı arayüzden başlatabilir veya proje
klasöründeyken şu komutu çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe -m app.run_evaluation --dataset both --sample-size 100 --seed 42
```

Örnek sayısını artırmak ölçümü uzatır. Yerel modelin yanıtları, kullanılan
model ve donanım koşullarına bağlıdır; sonuçlar raporlanırken örnek sayısı,
tohum ve model adı belirtilmelidir. Yerel LLM çağrılarının API maliyeti sıfır
olarak kaydedilir.

Depodaki eski `evaluation_results.json`, önceki sınıflandırıcı ve beş kısa
kılavuzla alınmış 30 kayıtlık tarihsel sonuçtur; yeni sürüm bunu güncel sonuç
olarak kabul etmez. Yeni çok dilli ve Türkçe kıyaslama çıktıları sırasıyla
`data/evaluation_results.json` ve `data/turkish_evaluation_results.json` içine
yazılır. Ollama/model erişilemiyorsa LLM sonuçları ölçülmüş gibi sunulmaz.
Otomatik metrikler insan değerlendirmesinin yerini tutmaz; sentetik Türkçe
küme gerçek kurum performansı veya bağımsız insan etiketlemesi kanıtı değildir.
Tekrarlanan arıza başlıkları ile son yedi günün SLA/çözüm özeti teknisyen
panosunda gösterilir. Çözüm tarihi yeni kayıtlarda ayrıca saklanır; bu alan
eklenmeden önce çözülmüş tarihsel kayıtlar için çözüm zamanı tahmin edilmez.

## Testler

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Testler geçici SQLite veritabanı ve LLM'siz test analiz akışı kullanır; böylece
test çalıştırmak Ollama modeline istek göndermez.
