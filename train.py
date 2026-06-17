import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType

def load_model_and_tokenizer(model_name: str):
    """Load Llama-2 base model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return model, tokenizer

def apply_lora(model, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    """Apply LoRA adapters to the model — only ~8M params trained instead of 7B."""
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none"
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model

def train(model_name: str = "meta-llama/Llama-2-7b-hf", output_dir: str = "./artifacts"):
    """Fine-tune Llama-2 with LoRA on domain-specific data."""
    model, tokenizer = load_model_and_tokenizer(model_name)
    model = apply_lora(model)
    dataset = load_dataset("json", data_files={"train": "data/train.jsonl"})
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        tokenizer=tokenizer
    )
    trainer.train()
    model.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    train()
