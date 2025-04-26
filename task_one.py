import pandas as pd
import torch
from transformers.file_utils import is_tf_available, is_torch_available
from transformers import BertTokenizerFast, BertForQuestionAnswering, AutoTokenizer, AutoModelForSequenceClassification, pipeline
from transformers import Trainer, TrainingArguments

import json
from datasets import load_dataset, Dataset


data_files = {
    "train": "./data/train-v2.0.json",
    "validation": "./data/dev-v2.0.json"
}
device = ""
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

train = pd.read_json(data_files["train"])
validation = pd.read_json(data_files["validation"])
modelName = "bert-base-uncased"
tokenizer = BertTokenizerFast.from_pretrained(modelName, do_lower_case=True)
model = BertForQuestionAnswering.from_pretrained(modelName).to(device)

def load_squad_json(path, is_v2=False):
    with open(path, "r") as f:
        squad_dict = json.load(f)

    data = []
    for article in squad_dict["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                question = qa["question"]
                qid = qa["id"]
                if is_v2 and qa.get("is_impossible", False):
                    data.append({
                        "id": qid,
                        "context": context,
                        "question": question,
                        "answers": {"text": [], "answer_start": []}
                    })
                else:
                    for answer in qa["answers"]:
                        data.append({
                            "id": qid,
                            "context": context,
                            "question": question,
                            "answers": {
                                "text": [answer["text"]],
                                "answer_start": [answer["answer_start"]]
                            }
                        })

    return Dataset.from_list(data).with_format("python")

def preprocess_function(examples):
    questions = [q.strip() for q in examples["question"]]
    contexts = [c.strip() for c in examples["context"]]
    tokenized_examples = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=384,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length"
    )

    sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized_examples.pop("offset_mapping")
    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized_examples["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized_examples.sequence_ids(i)
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]

        if len(answers["answer_start"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            start_char = answers["answer_start"][0]
            end_char = start_char + len(answers["text"][0])
            token_start_index = 0
            while sequence_ids[token_start_index] != 1:
                token_start_index += 1
            token_end_index = len(input_ids) - 1
            while sequence_ids[token_end_index] != 1:
                token_end_index -= 1

            if not (offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char):
                start_positions.append(cls_index)
                end_positions.append(cls_index)
            else:
                while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                    token_start_index += 1
                start_positions.append(token_start_index - 1)

                while offsets[token_end_index][1] >= end_char:
                    token_end_index -= 1
                end_positions.append(token_end_index + 1)

    tokenized_examples["start_positions"] = start_positions
    tokenized_examples["end_positions"] = end_positions
    return tokenized_examples

# Load data
dataset = load_squad_json("./data/train-v2.0.json", is_v2=True)
val_dataset = load_squad_json("./data/dev-v2.0.json", is_v2=True)

# Tokenize
tokenized_train = dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)
tokenized_val = val_dataset.map(preprocess_function, batched=True, remove_columns=val_dataset.column_names)

training_args = TrainingArguments(
    output_dir='./results',          # output directory
    num_train_epochs=3,              # total number of training epochs
    per_device_train_batch_size=12,  # batch size per device during training
    per_device_eval_batch_size=12,   # batch size for evaluation
    warmup_steps=500,                # number of warmup steps for learning rate scheduler
    weight_decay=0.01,               # strength of weight decay
    logging_dir='./logs',            # directory for storing logs
    load_best_model_at_end=True,     # load the best model when finished training (default metric is loss)
    # but you can specify `metric_for_best_model` argument to change to accuracy or other metric
    logging_steps=400,               # log & save weights each logging_steps
    save_steps=400,
    evaluation_strategy="steps",     # evaluate each `logging_steps`
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train.select(range(2000)),  # Use subset for quicker runs
    eval_dataset=tokenized_val.select(range(500))
)

# Train and evaluate
trainer.train()
trainer.evaluate()

# Save model
model.save_pretrained("./bert_qa_model")
tokenizer.save_pretrained("./bert_qa_model")