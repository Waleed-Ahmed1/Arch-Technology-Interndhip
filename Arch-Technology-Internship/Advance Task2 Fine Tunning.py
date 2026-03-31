!pip install unsloth transformers accelerate peft trl datasets
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Llama-3.2-1B-Instruct",
    max_seq_length = 4096,
    dtype = None,
    load_in_4bit = True,
)
from datasets import load_dataset

dataset = load_dataset("medalpaca/medical_meadow_medqa", split="train")

def format_medical_example(example):
    return {
        "prompt": f"Patient info: {example['instruction']}\nStep-by-step reasoning:",
        "output": example["output"]
    }

dataset = dataset.map(format_medical_example)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none"
)
from transformers import DataCollatorForLanguageModeling

train_data = dataset.shuffle().select(range(1000))

tokenized = train_data.map(
    lambda x: tokenizer(
        [p + o for p, o in zip(x['prompt'], x['output'])],
        truncation=True,
        padding=True,
        return_attention_mask=True,
    ),
    batched=True
)
from torch.utils.data import DataLoader

data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
train_dataloader = DataLoader(tokenized, batch_size=4, shuffle=True, collate_fn=data_collator)
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    num_train_epochs=3,
    logging_dir="./logs",
    logging_steps=10,
    report_to="wandb"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=data_collator,
)

trainer.train()
!pip install evaluate rouge_score
from evaluate import load
rouge = load("rouge")

def evaluate_model(model, tokenizer, dataset, sample_size=100):
    predictions, references = [], []
    for example in dataset.select(range(sample_size)):
        prompt = example["prompt"]
        true_output = example["output"]
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
        generated_ids = model.generate(input_ids, max_new_tokens=100)
        output = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        predictions.append(output)
        references.append(true_output)
    result = rouge.compute(predictions=predictions, references=references)
    return result["rougeL"]
from huggingface_hub import login, create_repo, upload_folder

login(token="hf_silNZwFo........................................")

model.save_pretrained("llama3-medical")
tokenizer.save_pretrained("llama3-medical")
!huggingface-cli repo create llama3-medical --type=model
!huggingface-cli upload llama3-medical
