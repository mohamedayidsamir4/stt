# QwenCleo telephone ASR
Egyptian Arabic paired 8 kHz and 24 kHz ASR evaluation, local microphone playground and LoRA fine-tuning. The default browser input is 8 kHz. See [training](TRAINING.md) and [original model results](reports/expanded.md).

Use Python 3.12 with uv venv --python 3.12 and uv pip install --python .venv/bin/python -r configs/requirements.txt. Run bash scripts/download.sh then sha256sum -c configs/original.sha256. Keep models/original read-only. Source weights, credentials, data inventories, raw transcripts, manifests and adapters are intentionally excluded.

For authorized local datasets create reports/dataset_inventory.json mapping 8k and 24k to arrays of Drive ID, filename and byte count. Run scripts/fetch.py, scripts/pairs.py, scripts/audit.py, scripts/verify.py, scripts/orphans.py, scripts/stats.py and scripts/candidates.py in order. Create local output folders matching the scripts before running. Never regenerate splits over frozen files.

For a fresh local server start with no engine running, from project root run echo serve.py >job then tmux new-session -d -s qwencleo-playground 'bash start.sh'. Only trusted local operators may write job scripts. Forward localhost port 8080 to remote loopback 18080. Run expanded.py against the local server, then scripts/check_baseline.py and scripts/expanded_scores.py. Choose separate result directories for different models to avoid reusing completed IDs.
