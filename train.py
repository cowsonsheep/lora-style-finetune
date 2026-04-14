"""
=============================================================
 LoRA 微调训练脚本 — 风格化写作模型
 基座模型: Qwen2.5-1.5B-Instruct
 数据集:  BeyondDialogue (中文角色扮演对话数据集)
 硬件需求: 12GB 显存 (RTX 5070) — 使用 4-bit QLoRA
=============================================================

数据集说明:
  BeyondDialogue 是一个高质量的中文/英文角色扮演对话数据集,
  包含多种虚构角色的多轮对话, 每个角色有独特的性格和说话风格。
  训练后模型会学习如何以不同角色的风格进行对话。

  HuggingFace 地址: yuyouyu/BeyondDialogue

用法:
  1. pip install -r requirements.txt
  2. python train.py                     # 使用默认参数训练
  3. python train.py --epochs 5          # 自定义 epoch
  4. python inference.py                 # 训练完成后测试推理
"""

import os
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA 风格微调训练")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="基座模型名称或路径")
    parser.add_argument("--dataset_name", type=str, default="yuyouyu/BeyondDialogue",
                        help="HuggingFace 数据集名称")
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=3,
                        help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="每个设备的 batch size")
    parser.add_argument("--grad_accum", type=int, default=8,
                        help="梯度累积步数 (等效 batch = batch_size * grad_accum)")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="学习率")
    parser.add_argument("--max_seq_len", type=int, default=1024,
                        help="最大序列长度")
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="最大训练样本数 (None 表示全部使用)")
    parser.add_argument("--use_custom_data", action="store_true",
                        help="使用自定义数据集 (data/custom_data.json)")
    return parser.parse_args()


def load_and_prepare_dataset(args, tokenizer):
    """加载并预处理数据集"""

    if args.use_custom_data:
        # ---------- 使用自定义数据集 ----------
        print("📂 加载自定义数据集: data/custom_data.json")
        dataset = load_dataset("json", data_files="data/custom_data.json", split="train")
    else:
        # ---------- 使用 BeyondDialogue 数据集 ----------
        print(f"📂 从 HuggingFace 加载数据集: {args.dataset_name}")
        dataset = load_dataset(args.dataset_name, split="train")

    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))

    print(f"✅ 数据集大小: {len(dataset)} 条")
    print(f"📋 数据集字段: {dataset.column_names}")
    print(f"📋 样本示例: {dataset[0]}")

    return dataset


def format_conversation(example, tokenizer):
    """
    将数据集中的对话转换为模型训练格式。
    BeyondDialogue 数据集包含 'conversations' 字段, 每条是多轮对话列表。
    自定义数据集应包含 'instruction' 和 'output' 字段。

    如果你的数据集格式不同, 修改这个函数即可。
    """
    # ---- 情况1: BeyondDialogue 格式 (conversations 字段) ----
    if "conversations" in example and example["conversations"]:
        messages = []
        convs = example["conversations"]

        # 如果有 character/role 信息, 加入 system prompt
        if "character" in example and example["character"]:
            messages.append({
                "role": "system",
                "content": f"请你扮演以下角色进行对话: {example['character']}"
            })

        for conv in convs:
            role = conv.get("role", conv.get("from", ""))
            content = conv.get("content", conv.get("value", ""))

            if role in ["user", "human"]:
                messages.append({"role": "user", "content": content})
            elif role in ["assistant", "gpt", "bot"]:
                messages.append({"role": "assistant", "content": content})
            elif role == "system":
                messages.insert(0, {"role": "system", "content": content})

        if not messages:
            return {"text": ""}

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    # ---- 情况2: instruction/output 格式 (自定义数据集) ----
    elif "instruction" in example:
        messages = []
        if example.get("system"):
            messages.append({"role": "system", "content": example["system"]})
        messages.append({"role": "user", "content": example["instruction"]})
        messages.append({"role": "assistant", "content": example["output"]})

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    # ---- 情况3: 已经有 text 字段 ----
    elif "text" in example:
        return {"text": example["text"]}

    # ---- 情况4: messages 字段 ----
    elif "messages" in example:
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    else:
        print(f"⚠️ 无法识别的数据格式, 字段: {list(example.keys())}")
        return {"text": ""}


def create_model_and_tokenizer(args):
    """加载量化模型和 tokenizer"""

    print(f"🔧 加载模型: {args.model_name}")

    # 4-bit 量化配置 (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        padding_side="right",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 准备模型用于 k-bit 训练
    model = prepare_model_for_kbit_training(model)

    print(f"✅ 模型加载完成, 参数量: {model.num_parameters() / 1e6:.1f}M")
    return model, tokenizer


def apply_lora(model, args):
    """配置并应用 LoRA"""

    lora_config = LoraConfig(
        r=args.lora_r,                    # LoRA 秩
        lora_alpha=args.lora_alpha,       # 缩放因子
        lora_dropout=args.lora_dropout,   # Dropout 比例
        bias="none",
        task_type="CAUSAL_LM",
        # 将 LoRA 应用到所有线性层 (效果最好)
        target_modules="all-linear",
    )

    model = get_peft_model(model, lora_config)

    # 打印可训练参数信息
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🎯 LoRA 配置:")
    print(f"   rank = {args.lora_r}, alpha = {args.lora_alpha}")
    print(f"   可训练参数: {trainable_params / 1e6:.2f}M / {total_params / 1e6:.1f}M "
          f"({100 * trainable_params / total_params:.2f}%)")

    return model


def train(args):
    """主训练流程"""

    print("=" * 60)
    print("  LoRA 微调训练 — 风格化写作模型")
    print("=" * 60)

    # Step 1: 加载模型和 tokenizer
    model, tokenizer = create_model_and_tokenizer(args)

    # Step 2: 应用 LoRA
    model = apply_lora(model, args)

    # Step 3: 加载数据集
    dataset = load_and_prepare_dataset(args, tokenizer)

    # Step 4: 格式化数据集
    print("🔄 格式化数据集...")
    dataset = dataset.map(
        lambda x: format_conversation(x, tokenizer),
        remove_columns=dataset.column_names,
    )
    # 过滤空文本
    dataset = dataset.filter(lambda x: len(x["text"]) > 10)
    print(f"✅ 格式化完成, 有效样本: {len(dataset)} 条")

    if len(dataset) == 0:
        print("❌ 没有有效的训练样本! 请检查数据集格式。")
        return

    # 打印一个格式化后的样本
    print("\n📖 格式化后的样本示例 (前500字):")
    print("-" * 40)
    print(dataset[0]["text"][:500])
    print("-" * 40)

    # Step 5: 配置训练参数
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,                          # 使用 bf16 混合精度
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,                 # 只保留最近 2 个 checkpoint
        max_seq_length=args.max_seq_len,
        dataset_text_field="text",
        packing=False,                      # 不打包短序列 (初学建议关闭)
        report_to="none",                   # 不上报到 wandb 等
        gradient_checkpointing=True,        # 节省显存
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",           # 8-bit 优化器, 进一步节省显存
    )

    # Step 6: 创建训练器
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    # Step 7: 开始训练
    print("\n🚀 开始训练...\n")
    trainer.train()

    # Step 8: 保存模型
    final_dir = os.path.join(args.output_dir, "final_adapter")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"\n✅ 训练完成! 模型已保存到: {final_dir}")
    print(f"   运行 python inference.py 来测试效果")


if __name__ == "__main__":
    args = parse_args()
    train(args)
