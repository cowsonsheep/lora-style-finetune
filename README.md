# LoRA 微调实战 — 风格化写作模型

使用 QLoRA 在 RTX 5070 (12GB) 上微调 Qwen2.5-1.5B-Instruct，让模型学会特定的对话风格。

## 项目结构

```
lora-style-finetune/
├── requirements.txt      # 依赖包
├── train.py              # 训练脚本 (核心)
├── inference.py          # 推理 & 对话脚本
├── data/
│   └── custom_data.json  # 自定义数据集示例 (鲁迅风格)
├── output/               # 训练输出 (自动创建)
│   ├── checkpoint-xxx/   # 训练中间检查点
│   └── final_adapter/    # 最终 LoRA adapter
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
# 建议先创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

### 2. 训练模型

**方式 A: 使用 BeyondDialogue 开源数据集 (推荐新手)**

```bash
python train.py
```

BeyondDialogue 是一个中文角色扮演对话数据集，模型会学习多种角色的说话风格。
数据集会自动从 HuggingFace 下载。

**方式 B: 使用自定义数据集 (鲁迅风格示例)**

```bash
python train.py --use_custom_data --epochs 10 --max_seq_len 512
```

自定义数据在 `data/custom_data.json`，你可以替换成任何风格的数据。

### 3. 推理测试

```bash
# 交互式对话
python inference.py

# 单次推理
python inference.py --prompt "请用讽刺的语气评价一下加班文化"

# 对比: 不加载 adapter, 看基座模型的原始回答
python inference.py --no_adapter --prompt "请用讽刺的语气评价一下加班文化"
```

### 4. 合并模型 (可选)

```bash
# 将 LoRA 权重合并进基座模型, 方便分享和部署
python inference.py --merge --save_path ./output/merged_model
```

## 自定义你的数据集

编辑 `data/custom_data.json`，格式如下:

```json
[
    {
        "system": "角色设定/系统提示",
        "instruction": "用户的问题或指令",
        "output": "期望模型给出的回答"
    }
]
```

**数据量建议:**
- 最少: 50 条 (能看到初步效果)
- 推荐: 200-500 条 (效果明显)
- 更多: 1000+ 条 (效果稳定)

**数据制作技巧:**
- 质量 > 数量，每条数据都应该是高质量的
- 保持风格一致性
- 可以用 Claude/GPT 辅助生成初稿，再人工修改润色

## 关键参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--lora_r` | 16 | LoRA 秩。越大学习能力越强，但显存占用越多 |
| `--lora_alpha` | 32 | 通常设为 r 的 2 倍 |
| `--lr` | 2e-4 | 学习率。QLoRA 常用 1e-4 ~ 3e-4 |
| `--epochs` | 3 | 训练轮数。数据少时可增大 |
| `--batch_size` | 2 | 每卡 batch。12GB 显存建议 1-2 |
| `--grad_accum` | 8 | 梯度累积。等效 batch = batch_size × grad_accum |
| `--max_seq_len` | 1024 | 序列长度。越长越耗显存 |

## 显存估算 (RTX 5070 12GB)

| 模型 | 量化 | max_seq_len | batch_size | 预估显存 |
|------|------|-------------|------------|----------|
| Qwen2.5-1.5B | 4-bit | 1024 | 2 | ~5-6 GB |
| Qwen2.5-1.5B | 4-bit | 2048 | 1 | ~7-8 GB |
| Qwen2.5-3B | 4-bit | 1024 | 1 | ~7-8 GB |
| Qwen2.5-3B | 4-bit | 2048 | 1 | ~9-10 GB |

## 常见问题

**Q: 报 CUDA OOM 怎么办?**
减小 `--batch_size` 到 1，或减小 `--max_seq_len` 到 512。

**Q: 训练 loss 不下降?**
检查数据格式是否正确，适当增大学习率。

**Q: 训练完效果不好?**
增加数据量，增大 epoch，或尝试增大 lora_r。

**Q: 如何换其他基座模型?**
只需修改 `--model_name` 参数，如 `Qwen/Qwen2.5-3B-Instruct`。
