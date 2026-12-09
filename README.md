## Roadmap

1. **Done — local desktop app.** Rival-rt default, reference image,
   lip-sync guard + any-mic audio input, quantisation flags, virtual cam +
   MJPEG, no accounts.
2. **Done — latency calculator.** Camera/audio input + end-to-end, live
   panel, CSV reports.
3. **Done — licensing.** Owner-signed time-limited keys, one-device
   binding, heartbeat trail + ledger observation, revocation, rollback
   shield.
4. **Persona memory.** Per-look LoRAs for consistent characters across sessions.
5. **Lower-VRAM Lucy.** Deeper GGUF integration + multi-frame playback smoothing.
6. **Cloud GPU mode go-live.** Everything is built (Docker, MJPEG in/out,
   publish script) — flip it on when you say so.
7. **Hosted no-GPU version.** Reserved `lucy-api` slot + Lucy 2.0 API key;
   heartbeat endpoint upgrade for live concurrent-use enforcement.
8. **Self-serve checkout (built, deploy when ready).** `issuer/server/` — a
   small license server: Paystack (cards / bank / USSD / mobile money) and
   crypto via NOWPayments (BTC, ETH, USDT…) confirm payment through signed
   webhooks and mint MC1 keys automatically; `/heartbeats` intake returns
   the live revocation list. Setup guide: `issuer/server/README.md`.
