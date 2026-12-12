# Original model paired evaluation
100 paired turns across 68 dialogues, 20 per producer. Duration strata with deliberate enrichment for numbers and Latin tokens. Not a random corpus estimate. Offline uses one session. Streaming uses five paced WebSocket clients with independent state and serialized inference, 20 ms frames, 500 ms chunks. Client timing includes queueing and transport. First partial and stable-word times exclude missing emissions. Final timing starts at scheduled audio end for streaming, at submission for offline. Normalization preserves digit vs spoken-word differences.

|Rate / codec / chunk seconds|WER|CER|First partial P50 ms|Stable first word P50 ms|Final P50/P95/P99 ms|
|---|---|---|---|---|---|
| 24000-pcm-0 | 27.25% | 15.39% | — | — | [97.9, 181.1, 199.6] |
| 24000-pcm-0.5 | 27.61% | 15.19% | 579.5 | 1064.2 | [45.5, 108.6, 138.1] |
| 8000-alaw-0.5 | 29.65% | 15.87% | 580.3 | 1107.0 | [52.6, 144.7, 305.4] |
| 8000-pcm-0 | 28.45% | 15.80% | — | — | [93.1, 175.5, 192.2] |
| 8000-pcm-0.5 | 28.69% | 15.48% | 582.1 | 1103.3 | [53.8, 183.7, 333.7] |
| 8000-ulaw-0.5 | 29.77% | 15.98% | 579.9 | 1102.9 | [50.6, 133.0, 267.4] |
