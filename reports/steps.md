# STT checkpoint comparison

100 paired turns across 68 dialogues. Same references and durations checked in each condition. One offline client or five concurrent paced streams at 20 ms frames, 500 ms decode interval. Earlier original and 5025 runs used different GPU reservations and server loads. Final latency is measured from end of input for streaming and from submission for offline. Numbers written in digits and words are distinct under the baseline normalization.

|Hz / codec / chunk seconds|Model|WER|CER|Exact /100|Latin /6|Numbers /11|First partial P50 ms|Final P50/P95/P99 ms|
|---|---|---|---|---|---|---|---|---|
|24000-pcm-0.5|Original|27.61%|15.19%|24|4|11|579.5|[45.5, 108.6, 138.1]|
|24000-pcm-0.5|5021|63.15%|54.52%|48|1|6|616.3|[75.0, 4369.2, 7424.4]|
|24000-pcm-0.5|5025|61.82%|53.91%|51|1|6|604.8|[74.0, 4389.6, 7515.1]|
|24000-pcm-0|Original|27.25%|15.39%|27|4|10|—|[97.9, 181.1, 199.6]|
|24000-pcm-0|5021|9.36%|3.34%|67|0|10|—|[107.6, 201.0, 214.9]|
|24000-pcm-0|5025|8.28%|2.93%|67|1|11|—|[106.5, 201.9, 214.4]|
|8000-alaw-0.5|Original|29.65%|15.87%|21|3|11|580.3|[52.6, 144.7, 305.4]|
|8000-alaw-0.5|5021|18.13%|9.89%|49|0|8|594.6|[70.4, 5458.4, 6294.2]|
|8000-alaw-0.5|5025|18.13%|10.21%|48|0|8|587.9|[65.7, 1904.4, 4829.1]|
|8000-pcm-0.5|Original|28.69%|15.48%|22|3|11|582.1|[53.8, 183.7, 333.7]|
|8000-pcm-0.5|5021|18.49%|10.80%|51|0|9|587.1|[53.9, 1175.4, 2125.4]|
|8000-pcm-0.5|5025|17.89%|10.23%|49|1|8|587.7|[61.4, 1889.3, 4934.5]|
|8000-pcm-0|Original|28.45%|15.80%|22|5|10|—|[93.1, 175.5, 192.2]|
|8000-pcm-0|5021|8.04%|2.84%|67|2|11|—|[104.7, 199.1, 233.9]|
|8000-pcm-0|5025|8.16%|2.89%|67|2|10|—|[103.8, 203.6, 223.3]|
|8000-ulaw-0.5|Original|29.77%|15.98%|21|3|11|579.9|[50.6, 133.0, 267.4]|
|8000-ulaw-0.5|5021|60.98%|52.21%|51|0|8|588.8|[60.4, 3078.0, 5413.4]|
|8000-ulaw-0.5|5025|18.61%|10.53%|51|1|8|588.1|[67.5, 2264.6, 5129.3]|

Latin and numeric checks use exact sequences under a limited lexicon. The JSON includes paired 95% bootstrap intervals for WER reduction in percentage points using 5021 instead of 5025, grouped by dialogue. Positive favors 5021. A previously examined panel cannot provide independent confirmation of a new selection.
