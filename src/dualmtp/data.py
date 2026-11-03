"""Dataset conversion for the main experiments."""
import pandas as pd
from torch.utils.data import Dataset

IGNORE_TOKEN_ID = -100


class ParquetDataset(Dataset):
    """Tokenize MATH, GSM8K or plain-text Parquet rows."""
    def __init__(self, data_path, tokenizer, max_length):
        df = pd.read_parquet(data_path)
        if not ({"problem", "solution"} <= set(df.columns)
                or {"question", "answer"} <= set(df.columns) or "text" in df.columns):
            raise ValueError("Unsupported training columns: " + ", ".join(df.columns))
        self.data = []
        for _, row in df.iterrows():
            if "problem" in row and "solution" in row:
                self.data.append({
                    "messages": [
                        {"role": "user", "content": str(row["problem"])},
                        {"role": "assistant", "content": str(row["solution"])},
                    ]
                })
            elif "question" in row and "answer" in row:
                # GSM8K format: question + answer → problem + solution
                self.data.append({
                    "messages": [
                        {"role": "user", "content": str(row["question"])},
                        {"role": "assistant", "content": str(row["answer"])},
                    ]
                })
            elif "text" in row:
                self.data.append({"text": str(row["text"])})
        print(f"  Loaded {len(self.data)} samples from {data_path}")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        if "messages" in item:
            text = self.tokenizer.apply_chat_template(item["messages"], tokenize=False)
        else:
            text = item["text"]
        encoded = self.tokenizer(text, truncation=True, max_length=self.max_length,
                                  padding="max_length", return_tensors="pt")
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        labels[attention_mask == 0] = IGNORE_TOKEN_ID
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
