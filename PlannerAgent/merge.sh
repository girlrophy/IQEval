# 合并LoRA适配器到基础模型
swift export \
    --model /root/autodl-tmp/ms-swift/examples/train/tuners/lora/Qwen3-1.7B \
    --adapters /root/autodl-tmp/ms-swift/examples/train/tuners/lora/output/qwen3-1.7b-model/v0-20251201-143601/checkpoint-13 \
    --merge_lora true \
    --output_dir /root/autodl-tmp/ms-swift/examples/train/tuners/lora/Qwen3-1.7B-lora-merged