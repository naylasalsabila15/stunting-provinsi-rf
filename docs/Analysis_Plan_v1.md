# Analysis Plan (Versi 1.0)
**Judul Proyek:** Klasifikasi Status Prevalensi Stunting Tingkat Provinsi di Indonesia Menggunakan Random Forest Berdasarkan Indikator Makro Multisektoral  

---

## 1. Tujuan Analisis
1. Mengevaluasi performa klasifikasi status prevalensi stunting tingkat provinsi (38 provinsi di Indonesia) menggunakan algoritma *Random Forest* dibandingkan dengan model pembanding (*baseline*).
2. Mengidentifikasi indikator makro multisektoral yang paling berkontribusi terhadap status stunting kronis secara transparan menggunakan *Feature Importance* dan *SHAP Value*.

## 2. Dataset & Variabel
- **Unit Analisis:** 38 Provinsi di Indonesia (data tahun 2024 dari SSGI Kemenkes, BPS, dan Badan Pangan Nasional).
- **Variabel Target (`actual`):** Klasifikasi biner berdasarkan prevalensi stunting balita:
  - Kelas `1` (Kronis): Prevalensi $\ge 20\%$
  - Kelas `0` (Tidak Kronis): Prevalensi $< 20\%$
- **Variabel Prediktor (10 Indikator Makro):**
  1. `anc_k4` — Cakupan ANC K4 (%)
  2. `ibu_usia_muda` — Persentase Ibu Hamil <21 Tahun (%)
  3. `tablet_tambah_darah` — TTD Diminum $\ge 90$ Tablet (%)
  4. `akses_air_minum` — Akses Air Minum Layak Dasar (%)
  5. `akses_sanitasi` — Akses Sanitasi Layak Sendiri (%)
  6. `bantuan_beras` — Penerima Program Bantuan Beras (%)
  7. `persen_miskin` — Persentase Penduduk Miskin (P0)
  8. `pengeluaran_per_kapita` — Pengeluaran per Kapita
  9. `rata_lama_sekolah` — Rata-Rata Lama Sekolah Penduduk Umur 15+ Tahun
  10. `prevalensi_pou` — Prevalensi Ketidakcukupan Konsumsi Pangan (PoU)

## 3. Desain Prapemrosesan & Kontrol Kebocoran Data (*Leakage Control*)
- Seluruh tahapan prapemrosesan (termasuk imputasi nilai kosong dan penskalaan bila diperlukan) dilakukan **di dalam setiap *training fold***, bukan pada keseluruhan dataset sebelum pemisahan data.
- Desain ini memastikan tidak ada informasi dari provinsi uji (*held-out province*) yang bocor ke proses pelatihan model.

## 4. Strategi Pemodelan & Validasi (*Nested Cross-Validation*)
- **Outer CV:** *Leave-One-Out Cross-Validation* (LOOCV, 38 *fold*) untuk mendapatkan estimasi performa objektif pada sampel berukuran kecil.
- **Inner CV:** 5-*fold Cross-Validation* di dalam setiap *training fold* untuk pemilihan *hyperparameter* terbaik.
- **Model yang Dibandingkan:**
  - *Random Forest* (model utama)
  - *Logistic Regression* (pembanding linear)
  - *Decision Tree* (pembanding pohon tunggal)
  - *Dummy Classifier* (pembanding mayoritas/*baseline*)

## 5. Metrik Evaluasi & Uji Perbandingan
- **Metrik Utama:** *Accuracy*, *Balanced Accuracy*, *Chronic Precision*, *Chronic Recall*, *Chronic F1-Score*, *AUC-ROC*, serta matriks konfusi (`TN`, `FP`, `FN`, `TP`).
- **Ketidakpastian Estimasi:** Interval kepercayaan Wilson 95% (*Wilson 95% CI*) untuk *accuracy* dan *chronic recall*.
- **Perbandingan Berpasangan:** Uji signifikansi berpasangan (*p-value*) antara *Random Forest* dan masing-masing model pembanding berdasarkan prediksi *outer* LOOCV.

## 6. Rencana Interpretasi Model
- Model *Random Forest* final dilatih pada keseluruhan 38 data **khusus untuk keperluan interpretasi** (bukan untuk melaporkan performa komparatif).
- Interpretasi dilakukan melalui:
  1. Peringkat **Feature Importance** global.
  2. Nilai **SHAP (*SHapley Additive exPlanations*)** untuk kelas kronis (`1`) per provinsi guna memetakan pola pemicu spesifik di tiap wilayah.
- **Batasan Interpretasi:** Kontribusi fitur dan nilai SHAP bersifat asosiatif/prediktif, bukan hubungan sebab-akibat (*causal effect*).

## 7. Kontrol Mutu & Pencatatan Versi (*Version Control*)
- **Reproduksibilitas:** Seluruh kode dijalankan melalui `Code Program.ipynb` dan modul `tools/nested_model_evaluation.py` dengan daftar pustaka terkunci di `requirements.txt`.
- **Verifikasi Output:** Hasil eksekusi disimpan dalam format terstruktur di folder `analysis_outputs/` (`analysis_summary.json`, `model_comparison.csv`, `nested_cv_predictions.csv`, `selected_parameters_by_fold.csv`, `feature_importance.csv`, dan `shap_values.csv`).
- **Versioning:** Perubahan kode dan dokumentasi dicatat melalui riwayat *commit* pada repositori GitHub `stunting-provinsi-rf`.
