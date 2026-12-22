# Hands-on UAT: server and Cloudflare tunnel on Windows

Participants use the system on their own devices while it runs on the developer's laptop. A Cloudflare quick tunnel gives the laptop a temporary public `https://...trycloudflare.com` address, and a shared session password keeps strangers out. Nothing is deployed, and the address stops working when the tunnel is closed.

## Ringkasan langkah (Bahasa Melayu)

1. **Sekali sahaja:** pasang cloudflared dalam PowerShell: `winget install --id Cloudflare.cloudflared`, kemudian tutup dan buka semula PowerShell.
2. Dalam fail `.env` (folder repo), tambah `ACCESS_PASSWORD=` dengan kata laluan baharu sekurang-kurangnya 8 aksara, contohnya tiga perkataan Melayu dan satu nombor. Jangan guna kata laluan peribadi. Untuk UAT tanpa pemerhati, tambah juga `UAT_LOG=true`, dan beri setiap peserta satu kod (P1 hingga P6) untuk ditaip pada halaman kata laluan.
3. **PowerShell 1** (folder repo): `$env:STORAGE_DIR="data\storage_uat_handson"` kemudian `python run_server.py --tunnel`. Pastikan tertulis `Password gate: ON`.
4. **PowerShell 2:** `cloudflared tunnel --url http://127.0.0.1:8000`. Salin alamat `https://....trycloudflare.com` yang dipaparkan.
   **PowerShell 3:** `$env:STORAGE_DIR="data\storage_uat_handson"` kemudian `python scripts/preflight.py --public-url <alamat>`. Betulkan setiap `FAIL` sebelum memberi alamat kepada peserta.
5. Uji dengan telefon sendiri menggunakan **data mudah alih** (bukan Wi-Fi rumah): buka alamat itu, masukkan kata laluan, muat naik `1950_07_003.pdf`, tunggu hingga status akhir, muat turun fail Word, tekan "Log keluar".
6. Beri alamat kepada peserta dalam chat, dan kata laluan secara berasingan (sebut atau tulis pada kad).
7. Semasa sesi: jangan tutup kedua-dua tetingkap PowerShell, jangan sunting fail repo, pastikan pengecas disambung dan komputer tidak tidur. `--tunnel` meminta Windows supaya tidak tidur selagi tetingkap 1 berjalan (tertulis `Keep awake: ON`), tetapi menutup penutup komputer riba masih boleh menidurkannya: tetapkan "When I close the lid: Do nothing" (Control Panel > Power Options) untuk "Plugged in".
8. Jika tetingkap 1 dimulakan semula, alamat tunnel **tidak** berubah (hanya tetingkap 2 yang menentukan alamat). Dokumen yang sedang diproses akan ditanda "Gagal"; peserta perlu memuat naik semula.
9. Selepas sesi: tekan `Ctrl+C` dalam kedua-dua tetingkap, kemudian tukar atau padam `ACCESS_PASSWORD` dalam `.env`.

Alamat tunnel berubah setiap kali cloudflared dimulakan semula. Jika ia terhenti, mulakan semula langkah 4 dan beri alamat baharu kepada peserta; mereka perlu log masuk semula hanya jika kata laluan ditukar.

## Steps in English

### Once, before the rehearsal

1. Install cloudflared (PowerShell): `winget install --id Cloudflare.cloudflared`. Close and reopen PowerShell, then check with `cloudflared --version`. No Cloudflare account is needed for a quick tunnel.
2. Add the session password to `.env` in the repository folder:

   ```text
   ACCESS_PASSWORD=choose-a-new-password-8-or-more-characters
   ```

   It is shared by everyone in the session, so never reuse a personal password. Change it after the session. For the unsupervised session also add `UAT_LOG=true`, and give each participant a code (P1 to P6) with the address: they type it above the password (login is refused without it while the log is on), it becomes their reviewer name, and the server logs their task steps under it (no name or IP address).

### Before participants join

3. **PowerShell window 1**, in the repository folder, with a fresh storage folder so "Dokumen terdahulu" shows only this session:

   ```powershell
   $env:STORAGE_DIR="data\storage_uat_handson"
   python run_server.py --tunnel
   ```

   It must print `Password gate: ON` and `Reload on file change: no | live events: false | listening on 127.0.0.1:8000`. `--tunnel` refuses to start without a password of at least 8 characters.
4. **PowerShell window 2**:

   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```

   Copy the `https://<random words>.trycloudflare.com` address from the box it prints.
   Then, in **PowerShell window 3** (repository folder, same storage folder), run the morning check:

   ```powershell
   $env:STORAGE_DIR="data\storage_uat_handson"
   python scripts/preflight.py --public-url https://<random words>.trycloudflare.com
   ```

   It checks the password, storage and free disk, the page limit, the evaluated OCR weights and the GPU, both romanisation methods, the OpenRouter key and one tiny live call (no manuscript text; a `402` means no credit), the Supabase copy, the running server and the public address. Fix every `FAIL` before giving out the address; read every `WARN`. It takes about a minute because it loads the models. Close window 3 afterwards.
5. Test it from your own phone on **mobile data**, not the laptop's Wi-Fi: the Malay password page appears, a wrong password is refused, the right one opens the system, an upload of `1950_07_003.pdf` shows each stage ticking, the Word file downloads, and "Log keluar" goes back to the password page. This is QATD UX-11.
6. Run `1950_07_003.pdf` once yourself, and time it. With `JOB_WORKERS=1` (the default) uploads are processed one at a time, so if one run takes 2 minutes, the sixth participant to press "Jalankan" waits about 10 minutes. Plan the session around the time you measure (see the run sheet).

   **Rehearsal (21 to 23 Dec), not on the UAT day:** with the server on a rehearsal folder (`$env:STORAGE_DIR="data\storage_rehearsal"`), simulate the six participants through the tunnel:

   ```powershell
   python scripts/load_rehearsal.py --url https://<random words>.trycloudflare.com --users 6 --file data\uat\1950_07_003.pdf --out data\rehearsal\load_6users.csv
   ```

   Every user is one real run (GPU OCR and three OpenRouter calls). It prints each user's place in the queue, queue wait, processing time and total wait, and saves one CSV row per user: this is the performance evidence for the report. Pass mark for the rehearsal: all 6 runs finish (completed or needs review), no connection error, and the last user's total wait is what you tell participants to expect. Then try `JOB_WORKERS=2` once: keep it only if all 6 still finish and the total time drops (watch for a CUDA out-of-memory error in window 1).
7. Give participants the address in the chat and the password separately (say it, or write it on the task card). They also need `1950_07_003.pdf` on their device before the session.

### During the session

- Keep both PowerShell windows open. Closing window 2 ends the address; closing window 1 stops the system and fails any run in progress.
- Do not edit any repository file. `--tunnel` turns reload off, but a restart still fails running jobs.
- Keep the charger plugged in. `--tunnel` asks Windows not to sleep while window 1 runs (it prints `Keep awake: ON`), but closing the lid can still sleep the laptop: set "When I close the lid" to "Do nothing" for "Plugged in" (Control Panel > Power Options > Choose what closing the lid does). As a second guard, `powercfg /change standby-timeout-ac 0`. Pause Windows Update for the day.
- Restarting window 1 does **not** change the address; only restarting window 2 (cloudflared) does. So if the server needs a restart, restart only window 1. Runs in progress are then marked failed and their owners must upload again.
- Uploads queue one at a time. Each waiting participant sees their place and an estimated wait. Once `MAX_QUEUED_RUNS` (default 10) are waiting, a new upload is refused with a Malay "Sistem sedang sibuk" message. Set `MAX_UPLOAD_PAGES=3` in `.env` so one long PDF cannot hold the queue.
- `http://127.0.0.1:8000/api/health` on the laptop shows `queue.unfinished`, the number of runs waiting or running.
- Window 1 shows every request. A `401` line is someone without the password; many of them in a row means the address has leaked, so stop the tunnel and start a new one (new address).

### After the session

- Press `Ctrl+C` in both windows. The address stops working at once.
- Change or remove `ACCESS_PASSWORD` in `.env`.
- The login page calls the participant code "ID pengguna" (User ID) and asks for it above the password; the task card uses the same words.
- Run `python scripts/uat_log_report.py --storage data\storage_uat_handson --out data\uat_evidence.csv`: one row per participant code with the server-side evidence for UAT-01, UAT-04, UAT-05 and UAT-06 and the minutes from first login to each step (QATD amendment of 17 Dec 2026). Set it beside each participant's Form answers.
- Keep `data\storage_uat_handson` for the report: it holds every run and every review record with the participant codes (evidence for UAT-01 and UAT-05).

## What `--tunnel` changes, and why

| Setting | Why |
| --- | --- |
| No reload | An edited file would restart the server and fail the job that is running. |
| Listens on `127.0.0.1` only | cloudflared runs on the same laptop, so the tunnel is the only way in. Other devices on the same Wi-Fi cannot reach the server directly. |
| `LIVE_EVENTS=false` | Cloudflare quick tunnels do not carry Server-Sent Events, which the page normally uses to show each stage. The page polls `GET /api/runs/{run_id}/events/poll` instead and shows the same progress. The "Tampal teks Jawi" mode only streams, so it is hidden. |
| Needs `ACCESS_PASSWORD` | Anyone who learns the address could otherwise upload files, spend OpenRouter credit and read the session's results. |

## Limits of a quick tunnel

Source: Cloudflare, [Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).

- No uptime guarantee: it is meant for testing, so have the screen-share demonstration ready as a fallback.
- At most 200 requests in flight; more get `429`. Six participants polling once every few seconds stay far below this.
- No Server-Sent Events (handled by `--tunnel`, above).
- A new random address every time it starts.

Optional extra layer: cloudflared 2026.9.2 or later can also ask visitors for a one-time code sent to an allowed email address (`--allowed-mail`). It needs every participant's email address, so it is not used by default.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| `--tunnel needs ACCESS_PASSWORD` | Add `ACCESS_PASSWORD=...` to `.env` (8 characters or more) and start again. |
| The address shows a Cloudflare error page (`502` or `1033`) | Window 1 is not running, or it uses another port. Start it, or point cloudflared at the port it prints. |
| cloudflared stops with an error about a configuration file | A named-tunnel `config.yml` in `%USERPROFILE%\.cloudflared` can get in the way of a quick tunnel. Rename it for the session. |
| "Kata laluan salah" with the right password | Check for spaces or quotes around the value in `.env`, and restart window 1 after changing it. |
| "Terlalu banyak cubaan" | 10 wrong passwords from that device in 10 minutes. Wait 10 minutes, or restart window 1 to clear it. |
| Progress stops moving | The page shows "Sambungan terputus. Menyambung semula…" and retries for about 3 minutes, also through Cloudflare error pages. If it then shows an error, the run carries on in the server: reloading the page picks the run up again in that browser, or open it from "Dokumen terdahulu". |
| A participant waits a long time after "Jalankan" | Uploads are queued one at a time and the page shows their place and an estimated wait. Check `queue.unfinished` at `/api/health`; the run starts when the ones before it end. |
| The review card says the AI credit has run out ("kredit perkhidmatan AI telah habis") | OpenRouter answered `402`. Every new run will get OCR and Rumi but no translation, summary or entities until credit is added at openrouter.ai. Top up, then run `python scripts/preflight.py --quick` to confirm; no restart is needed. |
| "Sistem sedang sibuk" | `MAX_QUEUED_RUNS` runs are waiting. Ask participants to try again in 5 to 10 minutes, or raise the limit in `.env` and restart window 1 (the address stays the same). |
