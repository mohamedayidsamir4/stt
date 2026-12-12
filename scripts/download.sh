set -e
rev=$(jq -r .sha configs/model.json)
for file in $(jq -r '.siblings[].rfilename' configs/model.json | grep -E 'json$|txt$|wav$|safetensors$'|sort -r); do
curl --create-dirs -fsSL --retry 4 -C - "https://huggingface.co/mohammedaly22/QwenCleo-ASR/resolve/$rev/$file" -o models/original/$file
done
