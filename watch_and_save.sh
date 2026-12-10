#!/bin/bash
# Runs on the GPU pod beside training: uploads checkpoints to the Hub every 10 min,
# then does a final upload and stops the pod when training has ended.
# Needs HF_TOKEN (write access) exported in the shell that starts it.
source /workspace/venv/bin/activate
REPO="Sadrev25/smolvla_so101_duplo_ckpts"
CK=/workspace/outputs/train/smolvla_so101_duplo/checkpoints
up() { hf upload $REPO $CK checkpoints --repo-type model --private --exclude "last/**" || echo "upload failed, will retry"; }
while pgrep -f lerobot-train > /dev/null; do
  sleep 600
  [ -d "$CK" ] && up
done
up
echo "final upload done, stopping pod"
runpodctl stop pod $RUNPOD_POD_ID
