export WANDB_API_KEY=xxxxxxxxx
export WANDB_PROJECT=xxxxxxxx

CUDA_VISIBLE_DEVICES=0 \
swift rlhf \
  --rlhf_type dpo \
  --model /root/autodl-tmp/ms-swift/examples/train/rlhf/dpo/Qwen3-1.7B-lora-merged \
  --train_type lora \
  --dataset /root/autodl-tmp/ms-swift/examples/train/tuners/lora/dpo-train-example.jsonl \
  --val_dataset /root/autodl-tmp/ms-swift/examples/train/tuners/lora/dpo-test-example.jsonl \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --learning_rate 1e-4 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_accumulation_steps 8 \
  --eval_steps 50 \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 5 \
  --max_length 8192 \
  --output_dir /root/autodl-tmp/ms-swift/examples/train/rlhf/dpo/output/Qwen3-1.7B-1120 \
  --warmup_ratio 0.05 \
  --dataloader_num_workers 4 \
  --dataset_num_proc 4 \
  --logging_dir /root/autodl-tmp/ms-swift-logs \
  --report_to tensorboard wandb \
  --do_train