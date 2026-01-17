# 17.2GiB
CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --model /root/autodl-tmp/ms-swift/examples/train/tuners/lora/Qwen3-1.7B \
    --train_type lora \
    --dataset /root/autodl-tmp/ms-swift/examples/train/tuners/lora/lora-train-example.jsonl \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --gradient_accumulation_steps 16 \
    --output_dir /root/autodl-tmp/ms-swift/examples/train/tuners/lora/output/qwen3-dpo-1.7b-model \
    --eval_steps 100 \
    --save_steps 100 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --model_author swift \
    --model_name swift-robot
