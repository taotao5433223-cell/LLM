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
att_acores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    att_acores_2[i] = torch.dot(x_i, query)

attn_wrights_2_tmp = att_acores_2 / att_acores_2.sum()

attn_wrights_2 = torch.softmax(att_acores_2, dim=0)



context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec_2 += attn_wrights_2[i] * x_i

# all_scores_for = torch.empty(6, 6)
# for i, x_i in enumerate(inputs):
#     for j, x_j in enumerate(inputs):
#         all_scores_for[i, j] = torch.dot(x_i, x_j)

all_scores = inputs @ inputs.T

attn_wrights = torch.softmax(all_scores, dim=-1)

all_context_vecs = all_scores @ inputs


x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2

torch.manual_seed(123)

W_query = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.randn(d_in, d_out), requires_grad=False)

query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value

keys = inputs @ W_key
values = inputs @ W_value

keys_2 = keys[1]
attn_scores_22 = query_2.dot(keys_2)

attn_scores_2 = query_2 @ keys.T

d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)

context_vec_2 = attn_wrights_2 @ values


