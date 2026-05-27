from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

# Load dataset
dataset = load_dataset(
    "json",
    data_files="rcoem_dataset.jsonl",
    split="train"
)

def format_sample(row):
    return {
        "text": f"### Question: {row['prompt']}\n### Answer: {row['completion']}"
    }

dataset = dataset.map(format_sample)

print("Dataset loaded:", len(dataset), "samples")

# Small lightweight model
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Model
model = AutoModelForCausalLM.from_pretrained(model_name)

# LoRA config
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# Training arguments
args = TrainingArguments(
    output_dir="rcoem-chatbot-output",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch"
)

# Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=256,
    args=args
)

# Train
trainer.train()

# Save model
model.save_pretrained("rcoem-chatbot-final")
tokenizer.save_pretrained("rcoem-chatbot-final")

print("Training complete!")