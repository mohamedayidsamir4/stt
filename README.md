# QwenCleo telephone ASR
Egyptian Arabic paired 8 kHz and 24 kHz ASR evaluation, local microphone playground and LoRA fine-tuning. The default browser input is 8 kHz. See [training](TRAINING.md) and [original model results](reports/expanded.md).

Use Python 3.12 with uv venv --python 3.12 and uv pip install --python .venv/bin/python -r configs/requirements.txt. Run bash scripts/download.sh then sha256sum -c configs/original.sha256. Keep models/original read-only. Source weights, credentials, data inventories, raw transcripts and manifests are intentionally excluded.

## Restore the trained STT model

Use a fresh Linux clone with Python 3.12, uv, curl, jq and a compatible NVIDIA GPU. Check GPU and wheel compatibility first. The default 5025 adapter had the lowest full validation loss. 5021 had the lowest 16-turn probe loss. See the [paired comparison](reports/steps.md).

```bash
uv venv --python 3.12 .train
uv pip install --python .train/bin/python -r configs/train-lock.txt
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r configs/requirements.txt
bash scripts/restore-stt.sh 5025
.venv/bin/python engine5025.py
```

Open the fine-tuned playground through an SSH forward to 127.0.0.1:18081. The original model selector requires a separate original engine. For an offline comparison restore 5021 with the same script and step argument. No private data is needed for inference. The two PEFT adapters require the exact QwenCleo base in configs/model.json. Full merged weights are regenerated locally. The optimizer states are for trusted training restores only. Never load arbitrary pickle files.

For authorized local datasets create reports/dataset_inventory.json mapping 8k and 24k to arrays of Drive ID, filename and byte count. Run scripts/fetch.py, scripts/pairs.py, scripts/audit.py, scripts/verify.py, scripts/orphans.py, scripts/stats.py and scripts/candidates.py in order. Create local output folders matching the scripts before running. Never regenerate splits over frozen files.

For a fresh local server start with no engine running, from project root run echo serve.py >job then tmux new-session -d -s qwencleo-playground 'bash start.sh'. Only trusted local operators may write job scripts. Forward localhost port 8080 to remote loopback 18080. Run expanded.py against the local server, then scripts/check_baseline.py and scripts/expanded_scores.py. Choose separate result directories for different models to avoid reusing completed IDs.
