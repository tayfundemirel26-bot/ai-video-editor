# AI Video Kurgu Asistanı

Referans videolardan Gemini ile kurgu stili öğrenir, ham videolar için JSON kesim planı oluşturur ve doğrulanmış planı FFmpeg ile MP4 olarak işler.

## Kurulum

Python 3.10+ ve PATH üzerinde FFmpeg ile FFprobe gerekir. Streamlit Community Cloud, mevcut `packages.txt` dosyası üzerinden FFmpeg kurabilir.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Gemini API anahtarını uygulamanın parola alanından girin veya kendi güvenli sunucu ortamınızda `GEMINI_API_KEY` tanımlayın. Anahtarı GitHub'a yüklemeyin. Model bilgisi kontrolü üretim kotasının veya gerçek video analizinin çalıştığını garanti etmez.

## Kullanım

1. Referans videoları yükleyip stil çıkarın. Profili daha sonra kullanmak için JSON olarak indirin.
2. Ham videoyu yükleyip komutunuzu girin.
3. **Planla ve kurgula** ile iki aşamayı çalıştırın veya **Yalnızca plan oluştur** ile planı inceleyin.
4. Render hatasından sonra **Mevcut planı render et** düğmesiyle Gemini kotasını yeniden kullanmadan tekrar deneyin.
5. Sonuç MP4 dosyasını indirin. Plan ve sonuç, kaynak dosya aynı kaldıkça oturumda korunur.

## Veriler ve sınırlamalar

- Referans ve ham videolar analiz sırasında Gemini API'ye aktarılır. İşlem bitince uzaktaki geçici dosyalar silinmeye çalışılır; silme başarısızsa uyarı görünür.
- Varsayılan olarak stil profili yalnızca ilgili Streamlit oturumunda tutulur. JSON profilini indirip sonraki oturumda içe aktarabilirsiniz. **Sadece özel, tek kullanıcılı yerel kurulumlarda** `AI_VIDEO_LOCAL_PROFILE=1` ile eski `learned_style_profile.json` dosya davranışı etkinleştirilebilir. Paylaşılan sunucuda bu seçeneği açmayın.
- FFmpeg kaynak ses akışını korumaya çalışır; ses hatalarında sessiz kopya üretmek yerine işlemi durdurur. Tek videonun ilk gerçek video akışı ve ilk ses akışı kullanılır.
- MP4 H.264/AAC çıktısı sabit tuval ve kare hızına normalize edilir; uzun kenar en fazla 1920 pikseldir, kare hızı 15–60 fps aralığına alınır. 4K/HDR ve çoklu ses kanalı koruma bu fazın kapsamı dışındadır.
- Streamlit yükleme sınırları ve sunucu belleği geçerlidir; referanslar en fazla 10 dosya ve toplam 500 MB olabilir. Gemini dosya hazırlama döngüsü ve FFmpeg işlemleri zaman aşımına tabidir. Uzun çıktı ve çok büyük kaynaklar için ayrı arka plan işleme gelecekte geliştirilmelidir.
- Canlı Gemini API erişimi, kota ve model desteği kendi API anahtarınızla doğrulanmalıdır. Stil öğrenme model eğitimi değil, tekrar kullanılabilir bir yapılandırılmış stil profili çıkarmadır.

## Test

```bash
python -m unittest discover -s tests -v
```

Testler gerçek sentetik FFmpeg videoları ve sahte Gemini yanıtları kullanır. Streamlit bağımlılıkları kurulu olduğunda arayüz başlangıç testi de çalışır. API anahtarı gerekmez.

## Faz 2.1 — Dikey röportaj (9:16)

- Referansı yeniden analiz ederek görsel düzeni stil profiline kaydedin; eski JSON profilleri kullanılabilir. Otomatik Kurgu sekmesinde gerekirse **9:16 – İki konuşmacı üst üste** seçin.
- Gönderilen TYT örneğindeki yan yana, mavi çerçeveli iki kamera görünümü algılandığında iki panelin içi kırpılır ve 720×1280 tuvale üst üste yerleştirilir. Sağdaki konuşmacının üstte olması değiştirilebilir. Bu algılayıcı bütün televizyon düzenleri için genel bir yüz algılayıcısı değildir.
- Tek kamera/genel plan veya tanınmayan görsel düzenler yanlış kırpılmamak için tam görüntü olarak siyah boşlukla dikey tuvale yerleştirilir. Bu sahnelerde TV yazıları korunabilir. Portre kaynaklarda yeniden kırpma yapılmaz.
- Orta altyazı seçeneği, Gemini'den bir ek konuşma dökümü isteği yapar; geçerli kaynak zamanları çıktı zamanına dönüştürülür. Altyazılar kısa ifade düzeyindedir, zamanlar model tahminidir; mutlaka kontrol edin. API/kota hatası halinde altyazısız kurgu oluşturulabilir. Sözcük düzeyinde hareketli vurgu ve referans kapanış kartını kopyalama henüz uygulanmaz.
- Dikey biçimde konuşma hızında otomatik değişiklik ve ek zoom uygulanmaz. Sunucu yükü nedeniyle uzun videolarda ikinci render süresi artabilir.
