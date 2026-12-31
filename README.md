# Friday

Asisten suara untuk desktop: **tepuk tangan dua kali**, dengarkan sapaannya, lalu ucapkan perintah.

Kalau sekitar tiga rekaman berturut-turut tidak berisi ucapan, Friday kembali menunggu tepuk tangan.

## Perintah

Kata "open" bisa diganti dengan "launch", "start", "buka", atau "jalankan". Untuk perintah berbahasa Indonesia, atur `FRIDAY_LANGUAGE=id` (lihat Pengaturan).

| Perintah | Fungsi |
| -------- | ------ |
| open chrome / youtube / github / chatgpt | Membuka browser atau situs |
| open spotify / discord / roblox | Membuka aplikasi desktop (Spotify beralih ke versi web jika aplikasinya tidak ada) |
| open visual studio code / vs code | Membuka VS Code (beralih ke Cursor jika tidak ada) |
| open code editor / zed | Membuka Zed |
| mute / unmute | Mematikan atau menyalakan suara Windows |
| close friday | Menutup Friday |

## Instalasi

Buka terminal di folder `friday-main` (folder yang berisi `friday.py`), lalu jalankan:

```bash
python -m pip install -r requirements.txt
```

## Menjalankan

```bash
python friday.py
```

Izinkan akses mikrofon jika Windows memintanya. Tekan **Ctrl+C** untuk berhenti.

## Pengaturan

Pengenalan ucapan dan suara berjalan di komputermu sendiri, tanpa API key dan tanpa layanan berbayar. Saat pertama dijalankan, model ucapan diunduh sehingga perlu internet.

Semua pengaturan bersifat opsional. Tulis di file `.env` di folder yang sama dengan `friday.py`.

| Variabel | Kegunaan |
| -------- | -------- |
| `FRIDAY_WHISPER_MODEL` | Model faster-whisper (bawaan: `base`). `tiny` lebih cepat, `small` lebih akurat tetapi lebih lambat. |
| `FRIDAY_LANGUAGE` | Bahasa yang diucapkan (bawaan: `en`). Gunakan `id` untuk bahasa Indonesia, misalnya "buka YouTube". |
| `FRIDAY_VOICE` | Sebagian nama suara Windows yang terpasang (bawaan: `Zira`). |
| `FRIDAY_INPUT_DEVICE` | Nomor mikrofon atau sebagian namanya. Lihat daftarnya dengan `python -c "import sounddevice as sd; print(sd.query_devices())"`. |

## Penyetelan

Ubah konstanta di bagian atas `friday.py`:

| Konstanta | Pengaruh |
| --------- | -------- |
| `SPIKE_RATIO` | Naikkan jika sering terpicu sendiri, turunkan jika tepukan tidak terdeteksi. |
| `COOLDOWN_S` | Jeda minimum antara dua deteksi tepuk ganda. |
| `BLOCK_MS` | Nilai lebih besar sedikit menghemat CPU, tetapi waktunya kurang presisi. |
| `MIN_RMS` | Batas terendah kekerasan suara yang dianggap tepukan (berguna di ruangan sangat sunyi). |
| `SAMPLE_RATE` | Coba `48000` jika perangkatmu tidak mendukung `44100`. |

## Mengatasi Masalah

- **Mikrofon salah atau terlalu pelan:** saat mulai, Friday memeriksa mikrofon bawaan Windows. Jika senyap, Friday memilih mikrofon lain yang paling keras. Untuk memilih sendiri, atur `FRIDAY_INPUT_DEVICE` di `.env`.
- **Error PortAudio atau audio:** perbarui driver audio atau coba nilai `SAMPLE_RATE` lain.
- **Tidak bereaksi pada tepukan:** turunkan sedikit `SPIKE_RATIO` atau tepuk lebih dekat ke mikrofon.
- **Sering terpicu sendiri:** naikkan `SPIKE_RATIO` atau `COOLDOWN_S`.
- **Friday tidak bersuara:** periksa perangkat output Windows dan pastikan ada suara (voice) yang terpasang.

## Lisensi

MIT, lihat [LICENSE](LICENSE).
