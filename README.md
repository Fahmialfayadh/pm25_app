# Fp_app — Prediksi PM2.5 `t+1`

API prediksi rata-rata PM2.5 harian satu hari ke depan memakai model dari
**experiment 6 arm `dedup`** (studi ablasi fitur terbaik), dijalankan bersama
baseline **persistence** agar hasil tiap model bisa dibandingkan langsung.

model pipeline : [https://github.com/Fahmialfayadh/fp-machine](https://github.com/Fahmialfayadh/final-project-machine_learning)

## Isi

| File | Fungsi |
| --- | --- |
| `features.py` | Feature engineering 32 fitur `dedup` dari 15 hari riwayat harian |
| `predictor.py` | Load model `dedup_*.pkl`, jalankan semua model + `avg`, hitung persistence |
| `api.py` | FastAPI: `GET /health`, `POST /predict` |
| `openmeteo.py` | Ambil data hourly Open-Meteo lalu agregasi harian (`days` hari, default 15) |
| `database.py` | Simpan/ambil riwayat harian dan riwayat prediksi di `data/air_quality.sqlite` |
| `app.py` | Entrypoint dashboard Streamlit (dua tab); implementasi di paket `dashboard/` |
| `dashboard/` | Modul UI: `constants.py` (konstanta/CSS), `data.py` (cache & agregasi nasional), `charts.py`, `scoring.py`, `components.py`, `sidebar.py`, `city_tab.py`, `indonesia_tab.py` |

## Menyiapkan model

Salin model hasil notebook `experiments/experiment6` ke `models/`:

```
models/dedup_ridge.pkl
models/dedup_rf.pkl
models/dedup_xgb.pkl
models/dedup_xrfm.pkl
```

Boleh sebagian. `/health` menampilkan model yang berhasil dimuat, dan `avg`
adalah rata-rata model yang tersedia.

## Menjalankan

```bash
pip install -r requirements.txt
# xrfm butuh torch CPU:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install xrfm

streamlit run app.py     # dashboard
uvicorn api:app --port 8000   # API
```

## Penyimpanan prediksi

Setiap prediksi (dari dashboard maupun API) disimpan ke tabel `predictions`
di `data/air_quality.sqlite`, satu baris per model dan tanggal target:

| Kolom | Isi |
| --- | --- |
| `location`, `latitude`, `longitude` | lokasi yang diminta |
| `matched_city` | kota latih yang dipakai untuk `city_scale` |
| `origin_date`, `target_date` | hari `t` dan hari yang diprediksi `t+1` |
| `model` | `ridge`, `rf`, `xgb`, `xrfm`, atau `avg` |
| `prediction`, `persistence` | hasil model dan baseline (µg/m³) |
| `computed_at` | waktu hitung terakhir |

Kunci utama `(latitude, longitude, target_date, model)` membuat penyimpanan
ulang menimpa baris lama, bukan menduplikasi.

Dashboard mengisi sendiri prediksi yang belum ada: untuk setiap 15 hari
riwayat yang tersimpan, prediksi `t+1` dihitung lalu disimpan. Dengan begitu
bagian **Kinerja live** langsung punya deret prediksi per model, bukan hanya
prediksi terakhir.

## Data harian dan pembaruan otomatis

Saat dibuka, dashboard mengecek tanggal terakhir yang tersimpan. Kalau masih di
belum kemarin, aplikasi mengambil kekurangan harinya dari Open-Meteo lalu
menyimpannya. Isi awal (atau lokasi lama berisi 15 hari) dilengkapi sampai 92 hari terakhir —
batas `past_days` Open-Meteo — supaya ada deret prediksi untuk digambar dan
dinilai. Tombol **Perbarui sekarang** memaksa ambil ulang 92 hari terakhir
(misalnya untuk menarik revisi nilai dari penyedia data).

Zona waktu tiap kota disimpan di `city_centers[*].timezone` pada
`data/e6_dedup_meta.json`, diambil dari offset lokal dataset. Ini menentukan
batas hari saat agregasi hourly ke harian; memakai zona yang salah membuat
nilai harian berbeda dari dataset (Banjarmasin dan Ternate adalah pengecualian
yang tidak mengikuti batas longitude).

## Halaman

Dua tab: **Kota** (utama) untuk detail lokasi, dan **Indonesia** (sekunder)
untuk ringkasan 31 kota. Sidebar pemilihan lokasi berlaku untuk tab Kota.

**Tab Kota**
1. **Angka sekarang dan besok** — dua blok sejajar dengan ukuran sama: PM2.5
   terukur pada hari terakhir data, dan prediksi `t+1`. Masing-masing disertai
   kategori kualitas udara (Baik/Sedang/Tidak sehat/Sangat tidak sehat/
   Berbahaya) memakai ambang ISPU Permen LHK 14/2020.
2. **Riwayat & prediksi** — satu grafik garis: PM2.5 terukur dan prediksi model
   yang dipilih. Multiselect model (semua terpilih saat dibuka) dan pilihan
   rentang 7/14/30 hari atau semua.
3. **Performa model** — tabel MAE, RMSE, dan skill terhadap persistence pada
   rentang yang dipilih (judul menampilkan rentang aktif), plus kolom prediksi
   tanggal target. Rata-rata di baris pertama, persistence di baris terakhir.
   Dua grafik mendampingi tabel: batang MAE/RMSE per model dan garis error harian
   (`prediksi − aktual`) per model. Hover menampilkan tanggal dan nilai; garis
   persistence digambar putus-putus. Unduhan CSV riwayat prediksi.
4. **Data harian** — grafik rata-rata dan maksimum, tabel ringkas, dan unduhan
   CSV.

**Tab Indonesia**
1. **Angka sekarang dan besok** — rata-rata terukur 31 kota pada tanggal data
   terakhir dan rata-rata prediksi `t+1` dari 31 prediksi kota.
2. **Riwayat & prediksi** — grafik garis rata-rata 31 kota: aktual dan prediksi
   per model, batas garis putus-putus di tanggal aktual terakhir.
3. **Performa model 31 kota** — tabel dan grafik yang sama dengan tab Kota,
   dihitung dari semua pasangan kota-hari pada rentang yang dipilih.
4. **Data harian** — grafik rata-rata dan maksimum harian 31 kota, plus tabel.
5. **Peringkat kota** — bar horizontal: batang nilai terukur terakhir, titik
   prediksi `t+1`. Kolom **Cari kota** memfilter peringkat tanpa menghapus
   pilihan kota di tab Kota. Cakupan ditampilkan sebagai `n/31 kota`.

Rata-rata Indonesia adalah rata-rata sederhana 31 kota latih, bukan rata-rata
tertimbang populasi. Prediksi Indonesia adalah rata-rata 31 prediksi kota, bukan
model terpisah. Metrik 31 kota dihitung dari semua pasangan kota-hari pada
rentang yang dipilih, bukan rata-rata skor per kota. Tab Indonesia membaca data
31 kota yang sudah tersimpan; prediksi kota yang belum ada dihitung saat tab
dibuka lalu di-cache. Pembaruan otomatis di sidebar tetap berlaku untuk kota
yang dipilih di tab Kota.

Tanggal target adalah `t+1` dari hari terakhir data. Karena data harian berakhir
kemarin, target prediksi yang tampil adalah **hari ini**, bukan besok; label di
dashboard mengikuti tanggal sebenarnya.

## Grafik riwayat & prediksi

Semua seri digambar sebagai garis: garis tebal untuk PM2.5 terukur dan garis
tipis untuk tiap model. Garis model hanya berisi prediksi satu hari untuk
tanggal tersebut, bukan perkiraan berhari-hari. Garis putus-putus vertikal
menandai tanggal terakhir yang punya nilai aktual; di kanannya belum ada
pembanding.

Sumbu x memakai domain eksplisit dari tanggal target pertama sampai terakhir
yang tersimpan, jadi grafik tidak melebar ke hari di luar rentang data. Hover
menampilkan tanggal target, nama seri, dan nilainya. Zoom/pan bebas dimatikan
agar domain tidak berubah.

Angka live memakai periode setelah dataset berakhir, jadi tidak sama dengan skor
test experiment 6.

## API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"location": "Surabaya", "latitude": -7.2575, "longitude": 112.7521}'
```

Respons memuat `persistence` (nilai PM2.5 hari origin `t`), `predictions`
(`ridge`, `rf`, `xgb`, `xrfm`, `avg`), dan `delta_vs_persistence` per model.
Satuan µg/m³.

## Catatan

- Artifact `dedup_xrfm.pkl` dilatih di GPU, jadi `predictor.py` memuatnya dengan
  `map_location="cpu"` lalu memanggil `xRFM.to("cpu")`; tanpa itu unpickle gagal
  di mesin CPU (`Attempting to deserialize object on a CUDA device`).
- `InconsistentVersionWarning` dari scikit-learn (model disimpan 1.6.1, dimuat
  1.9.1) hanya peringatan; prediksi tetap sama dengan catatan experiment 6.
- `data/e6_dedup_meta.json` menyimpan urutan 32 fitur, `target_mean`/`target_std`
  latih, `city_scale`, dan `city_centers` (koordinat + zona waktu) per kota.
  Nilai ini diturunkan dari split latih experiment 6; hitung ulang kalau model
  dilatih dengan data/split berbeda.
- `city_scale` untuk lokasi baru diambil dari kota latih terdekat
  (`matched_city` pada respons).
- Fitur kalender memakai tanggal target `t+1`; seluruh fitur lain hanya memakai
  data sampai `t`.
