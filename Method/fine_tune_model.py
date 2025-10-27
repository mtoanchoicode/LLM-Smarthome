from datasets import load_dataset
import torch
import evaluate
import os
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

dataset = load_dataset("coqa")
dataset_split = dataset['train'].train_test_split(test_size=.01)
print(dataset_split)

#-----------------------------------------------------------------
def preprocess_logits_for_metrics(logits, labels):
  if isinstance(logits, tuple):
    logits = logits[0]
  return logits.argmax(dim=-1) # argmax của hàng softmaxxed. 

metric = evaluate.load('accuracy')
def compute_metrics(eval_preds):
  preds, labels = eval_preds
  # Shift the labels and predictions
  labels = labels[:, 1:].reshape(-1)
  preds = preds[:, :-1].reshape(-1)

  mask = labels != -100 

  # áp dụng mask để lọc các ignored labels và corresponding predictions  filtered_labels = labels[mask]
  filtered_preds = preds[mask]

  return metric.compute(predictions=filtered_preds, references=filtered_labels)


#-----------------------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", torch_dtype = torch.bfloat16, device_map='auto')
# databricks-dolly-15k
#['instruction', 'context', 'response', 'category'],
# Processing a raw example
# def formatting_prompts_func(example):
#   output_texts = []
#   for i in range(len(example['instruction'])):
#     text = f"### Input: {example['context'][i] + ' ' + example['instruction'][i]}\n ### Output: {example['response'][i]}"
#     output_texts.append(text)
#   return output_texts

#CoQA
def formatting_prompts_func(example):
    output_texts = []
    
    for i in range(len(example['questions'])):  # Loop through all question-answer pairs
        text = f"### Input: {example['story']} {example['questions'][i]}\n ### Output: {example['answers'][i]['input_text']}"
        output_texts.append(text)
    
    return output_texts

#-----------------------------------------------------------------

# Add context to response template
response_template_with_context = "### Input: input\n ### Output:"
response_template_ids = tokenizer.encode(response_template_with_context, add_special_tokens=False)
print(response_template_ids)
response_template_ids = response_template_ids[-1*len(tokenizer.encode(" ### Output:", add_special_tokens=False)):]
print(response_template_ids)
collator = DataCollatorForCompletionOnlyLM(response_template_ids, tokenizer=tokenizer)

output_dir = "/home/datpham/datpham/LLM_SM/result"

# Disable wandb logging
os.environ["WANDB_DISABLED"] = "true"

training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=4,
    gradient_accumulation_steps=32,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    warmup_steps=10,
    weight_decay=0.01,
    evaluation_strategy='steps',
    eval_steps=10, # evaluate - 10 
    logging_steps=1,
    gradient_checkpointing=True, # recomputes forward in backward  
    save_steps=500 # checkpoint - 500 
)
#-----------------------------------------------------------------

trainer = SFTTrainer(
    model,
    args=training_args,
    train_dataset=dataset_split['train'],
    eval_dataset=dataset_split['test'],
    formatting_func=formatting_prompts_func,
    data_collator=collator,
    preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    compute_metrics=compute_metrics,
    max_seq_length=2048 # Truncate sequences > 2048 tokens.
)
trainer.train()
