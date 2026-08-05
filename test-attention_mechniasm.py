#注意力分数——>注意力权重——>上下文向量
import torch

inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89],
        [0.55, 0.87, 0.66],
        [0.57, 0.85, 0.64],
        [0.22, 0.58, 0.33],
        [0.77, 0.25, 0.10],
        [0.05, 0.80, 0.55]
    ]
)

query = inputs[1]

attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(query, x_i)

attn_weights_2 = torch.softmax(attn_scores_2, dim=0)

context_vec_2 = torch.zeros(inputs.shape)
for i, x_i in enumerate(inputs):
    context_vec_2[i] += attn_weights_2[i] * x_i


all_scores = inputs @ inputs.T
all_weights = torch.softmax(all_scores, dim=-1)
context_vec = all_weights @ inputs
print(context_vec)

x_2 = inputs[1]
dim_in = inputs.shape[-1]
dim_out = 8

torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.randn(dim_in, dim_out))
W_key = torch.nn.Parameter(torch.randn(dim_in, dim_out))
W_value = torch.nn.Parameter(torch.randn(dim_in, dim_out))

query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value

keys = inputs @ W_key
values = inputs @ W_value

keys_2 = keys[1]
attn_scores_22 = query_2.dot(keys_2)

attn_scores_2 = query_2 @ keys.T

dim_keys = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / dim_keys**0.5, dim=-1)
context_vec_2 = attn_weights_2 @ values
print(context_vec_2)

