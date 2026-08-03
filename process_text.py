# import re
# import tiktoken
# import torch
# from torch.utils.data import Dataset, DataLoader
#
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# #词元化文本
# preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
# preprocessed = [item.strip() for item in preprocessed if item.strip()]
#
# #创建词汇表
# all_words = sorted(set(preprocessed))
# vocab_size = len(all_words)
# print(vocab_size)
# vocab = {token:integer for integer, token in enumerate(all_words)}
#
# class SimpleTokenizerV1:
#     def __init__(self, vocab):
#         self.str_to_int = vocab
#         self.int_to_str = {integer:token for integer, token in enumerate(vocab)}
#
#     def encode(self, text):
#         preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
#         preprocessed = [item.strip() for item in preprocessed if item.strip()]
#         ids = [self.str_to_int[item] for item in preprocessed]
#         return ids
#
#     def decode(self, ids):
#         text = " ".join([self.int_to_str[id] for id in ids])
#         text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
#         return text
#
# class SimpleTokenizerV2:
#     def __init__(self, vocab):
#         self.str_to_int = vocab
#         self.int_to_str = {integer:token for integer, token in enumerate(vocab)}
#
#     def encode(self, text):
#         preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
#         preprocessed = [item.strip() for item in preprocessed if item.strip()]
#         preprocessed = [item if item in self.str_to_int else "<|unk|>" for item in preprocessed]
#         ids = [self.str_to_int[item] for item in preprocessed]
#         return ids
#
#     def decode(self, ids):
#         text = " ".join([self.int_to_str[id] for id in ids])
#         text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
#         return text
#
# # 引入特殊上下文词元
# all_tokens = sorted(list(set(preprocessed)))
# all_tokens.extend(["<|endoftext|>", "<|unk|>"])
# vocab = {token:integer for integer, token in enumerate(all_tokens)}
# print(len(vocab))
#
# tokenizer = SimpleTokenizerV2(vocab)
#
# tokenizer = tiktoken.get_encoding("gpt2")
#
# integers = tokenizer.encode(raw_text)
#
# enc_sample = integers[50:]
# context_size = 4
# x = enc_sample[:context_size]
# y = enc_sample[1:context_size + 1]
#
# for i in range(1, context_size + 1):
#     context = enc_sample[:i]
#     desired = enc_sample[i]
#
# class GPTDatasetV1(Dataset):
#     def __init__(self, txt, tokenizer, max_length, stride):
#         self.input_ids = []
#         self.target_ids = []
#
#         token_ids = tokenizer.encode(txt)
#         for i in range(0, len(token_ids) - max_length, stride):
#             input_chunk = token_ids[i:i + max_length]
#             target_chunk = token_ids[i + 1:i + max_length + 1]
#             self.input_ids.append(torch.tensor(input_chunk))
#             self.target_ids.append(torch.tensor(target_chunk))
#
#     def __len__(self):
#         return len(self.input_ids)
#
#     def __getitem__(self, index):
#         return self.input_ids[index], self.target_ids[index]
#
# def create_dataloader_V1(txt,batch_size = 4, max_length = 256,
#                          stride = 128, shuffle = True, drop_last = True,
#                          num_workers = 0):
#     tokenizer = tiktoken.get_encoding("gpt2")
#     dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
#     dataloader = DataLoader(
#         dataset,
#         batch_size=batch_size,
#         shuffle=shuffle,
#         num_workers=num_workers)
#     return dataloader
#
# dataloader = create_dataloader_V1(
#     raw_text,
#     batch_size = 1,
#     max_length = 4,
#     stride = 1,
#     shuffle = False
# )
#
# data_iter = iter(dataloader)
# first_batch = next(data_iter)
# print(first_batch)
import tiktoken
from torch.utils.data import Dataset, DataLoader
import torch

class GPTDataset(Dataset):
    def __init__(self, text, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(text)
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i: i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader(txt, batch_size=4, max_length=256,
                      stride=128,shuffle=True, drop_last=True,
                      num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDataset(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return dataloader




vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

max_length = 4
dataloader = create_dataloader(
    raw_text,
    batch_size=8,
    max_length=max_length,
    stride=max_length,
    shuffle=False
)
data_iter = iter(dataloader)
input_ids, target_ids = next(data_iter)
token_embeddings = token_embedding_layer(input_ids)
print(token_embeddings.shape)

context_length = max_length
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_length))

inputs_embeddings = token_embeddings + pos_embeddings
print(inputs_embeddings)


