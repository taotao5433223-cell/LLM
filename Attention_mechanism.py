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
    context_vec_2 += attn_wrights_2_tmp[i] * x_i

all_scores_for = torch.empty(6, 6)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        all_scores_for[i, j] = torch.dot(x_i, x_j)
print(all_scores_for)

all_scores = inputs @ inputs.T
print(all_scores)

attn_wrights = torch.softmax(all_scores, dim=-1)
print(attn_wrights)

all_context_vecs = all_scores @ inputs
print(all_context_vecs)