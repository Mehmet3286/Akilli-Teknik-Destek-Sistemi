# Akıllı Teknik Destek Sistemi

Teknik destek taleplerini sınıflandırıp ekiplere yönlendiren, ilgili bilgi
kaynaklarını bulan ve çözüm sürecini izleyen yerel bir web uygulaması.
Riskli veya yeterli kaynakla doğrulanamayan işlemler insan incelemesine
yönlendirilir.

## Projenin çalışma şekli

1. Kullanıcı sorun başlığı, açıklaması, etki ve aciliyet bilgisini girer.
2. TF-IDF ve lojistik regresyon modeli talebi sınıflandırır; Türkçe anahtar
   kelime kuralları yerel talepler için ek sinyal sağlar.
3. RAG bileşeni seçilen kategoriye ait teknik kılavuzları ve uygun olduğunda
   daha önce çözülen kayıtları arar. Yerel Ollama modeli yalnızca bulunan
   kaynaklara dayalı yanıt üretir.
4. Critic, kaynak atıflarını, yanıtın kaynakla tutarlılığını, riskli işlemleri
   ve prompt-injection işaretlerini denetler. İnsan onayı gereken kayıtlar,
   onaylanmadan atanamaz veya çözülemez.
5. Atama, yorum, onay, SLA uyarısı, kullanıcı geri bildirimi ve denetim kaydı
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
kategorisine eşlenir; Türkçe yerel örnekler eğitim verisine eklenmiştir.
Kaynak verinin çok dilli olması, Türkçe kurumsal performansı tek başına
kanıtlamaz.

Değerlendirme ekranı, test verisinden sabit tohumla seçilen ortak alt kümede
kural tabanlı sınıflandırma, TF-IDF + lojistik regresyon, yalnızca LLM, klasik
RAG ve Agentic RAG yöntemlerini karşılaştırır. Örnek sayısı arayüzden seçilebilir;
varsayılan değer 30'dur. RAG için kaynak bulma, atıf, Critic, çekimserlik,
gecikme ve token ölçümleri de gösterilir. Kıyaslamayı arayüzden başlatabilir
veya proje klasöründeyken şu komutu çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe -m app.run_evaluation --sample-size 30 --seed 42
```

Örnek sayısını artırmak ölçümü uzatır. Yerel modelin yanıtları, kullanılan
model ve donanım koşullarına bağlıdır; sonuçlar raporlanırken örnek sayısı,
tohum ve model adı belirtilmelidir. Yerel LLM çağrılarının API maliyeti sıfır
olarak kaydedilir.

Depoda bulunan ölçüm `qwen2.5:3b`, tohum `42` ve 30 ortak test kaydıyla
alınmıştır. Bu örnekte TF-IDF + lojistik regresyon sınıflandırma doğruluğu
`0.90`, yalnızca LLM `0.20`, klasik RAG `0.30` ve Agentic RAG sınıflandırması
`0.8667` ölçülmüştür. Bunlar yalnızca **kategori tahmin** oranlarıdır; uçtan
uca görev başarısı aynı ölçümde sırasıyla LLM-only `0.20`, klasik RAG `0.0333`
ve Agentic RAG `0.20` olmuştur. Agentic RAG yanıtlarının `0.13`'ünde atıf
denetimi geçmiş, Critic geçiş oranı `0` çıkmıştır; bu nedenle sistem
denetlenemeyen önerileri otomatik çözüm olarak sunmaz ve insan incelemesine
yönlendirir. Küçük ve çok dilli test alt kümesi genel performans iddiası için
yeterli değildir.

## Testler

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Testler geçici SQLite veritabanı ve LLM'siz test analiz akışı kullanır; böylece
test çalıştırmak Ollama modeline istek göndermez.
