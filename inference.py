"""
=============================================================
 推理脚本 — 加载训练好的 LoRA adapter 进行对话
=============================================================
用法:
  python inference.py                              # 交互式对话
  python inference.py --prompt "你好,请介绍你自己"   # 单次推理
  python inference.py --merge --save_path ./merged  # 合并权重并保存
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA 推理")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="基座模型名称")
    parser.add_argument("--adapter_path", type=str, default="./output/final_adapter",
                        help="LoRA adapter 路径")
    parser.add_argument("--prompt", type=str, default=None,
                        help="单次推理的 prompt (不填则进入交互模式)")
    parser.add_argument("--system_prompt", type=str,
                        default="你是一个有趣的角色扮演助手,擅长以各种风格进行对话。",
                        help="系统提示词")
    parser.add_argument("--max_new_tokens", type=int, default=512,
                        help="最大生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="采样温度")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Top-p 采样")
    parser.add_argument("--merge", action="store_true",
                        help="合并 LoRA 权重到基座模型")
    parser.add_argument("--save_path", type=str, default="./output/merged_model",
                        help="合并后模型保存路径")
    parser.add_argument("--no_adapter", action="store_true",
                        help="不加载 adapter, 直接使用基座模型 (用于对比效果)")
    return parser.parse_args()


def load_model(args):
    """加载基座模型 + LoRA adapter"""

    print(f"🔧 加载基座模型: {args.base_model}")

    # 量化配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )

    if not args.no_adapter:
        print(f"🔗 加载 LoRA adapter: {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)
        print("✅ Adapter 加载成功")
    else:
        print("⚠️ 未加载 adapter, 使用原始基座模型")

    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, messages, args):
    """生成回复"""

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    # 只取新生成的 token
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response


def merge_and_save(args):
    """合并 LoRA 权重到基座模型并保存"""

    print("🔀 合并 LoRA 权重到基座模型...")

    # 合并时需要以全精度加载
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    model = PeftModel.from_pretrained(model, args.adapter_path)
    model = model.merge_and_unload()

    print(f"💾 保存合并后的模型到: {args.save_path}")
    model.save_pretrained(args.save_path)
    tokenizer.save_pretrained(args.save_path)
    print("✅ 合并完成! 可以直接用 transformers 加载这个模型,无需 peft 库。")


def interactive_chat(model, tokenizer, args):
    """交互式对话"""

    print("\n" + "=" * 50)
    print("  💬 交互式对话 (输入 'quit' 退出, 'clear' 清空历史)")
    print("=" * 50)

    messages = [{"role": "system", "content": args.system_prompt}]
    print(f"\n[System] {args.system_prompt}\n")

    while True:
        user_input = input("👤 你: ").strip()

        if user_input.lower() == "quit":
            print("👋 再见!")
            break
        elif user_input.lower() == "clear":
            messages = [{"role": "system", "content": args.system_prompt}]
            print("🗑️ 对话历史已清空\n")
            continue
        elif not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        response = generate_response(model, tokenizer, messages, args)
        messages.append({"role": "assistant", "content": response})

        print(f"🤖 助手: {response}\n")


def main():
    args = parse_args()

    if args.merge:
        merge_and_save(args)
        return

    model, tokenizer = load_model(args)

    if args.prompt:
        # 单次推理
        messages = [
            {"role": "system", "content": args.system_prompt},
            {"role": "user", "content": args.prompt},
        ]
        response = generate_response(model, tokenizer, messages, args)
        print(f"\n🤖 回复: {response}")
    else:
        # 交互式对话
        interactive_chat(model, tokenizer, args)


if __name__ == "__main__":
    main()
