"""
Filename : data.py
Description : Data source pipeline.
"""


# ---------------- Imports ----------------
from datasets import load_dataset
from collections import Counter
from torch.utils.data import Dataset



dataset = load_dataset(VIITPune/Deshika-Maharashtri_Prakrit_to_English_Parallel_Corpus)
train_data = dataset["train"]

print(train_data[0])



# ---------------- Tokenization ----------------
def tokenize(text):
    return text.lower().strip().split()


# ---------------- Volcabulary Builder ----------------
class Vocab :
    def __init__(self):
        self.freqs = Counter()
        self.itos  = []
        self.stoi  = {}

        # special tokens
        self.specials = ["<pad>", "<sos>", "<eos>", "<unk>"]
    
    def build(self, sentences):
        for sent in sentences:
            self.freqs.update(sent)

        self.itos = self.specials.copy()

        for word, freq in self.freqs.items():
            if freq >= 2:
                self.itos.append(word)

        self.stoi = {tok:i for i, tok in enumerate(self.itos)}


    def numericalize(self, tokens):
        return [
            self.stoi.get(tok, self.stoi["<unk>"])
            for tok in tokens
        ]
    
    def __len__(self):
            return len(self.itos)
    


class TranslationDataset(Dataset):
    def __init__(self, src_data, tgt_data):
        self.src_data = src_data
        self.tgt_data = tgt_data

    def __len__(self):
        return len(self.src_data)

    def __getitem__(self, idx):
        return self.src_data[idx], self.tgt_data[idx]