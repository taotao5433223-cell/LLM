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
#注意力分数
attn_scores_2 = torch.empty(inputs.shape[0])
for i, i_x in enumerate(inputs):
    attn_scores_2[i] = torch.dot(i_x, query)
print(attn_scores_2)

attn_weights_2_tmp = attn_scores_2 / attn_scores_2.sum()
print(attn_weights_2_tmp)
#注意力权重
attn_weights_2 = torch.softmax(attn_scores_2, dim=-1)
print(attn_weights_2)

#上下文向量
context_vec_2 = torch.zeros(query.shape)
for i, i_x in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * i_x
print(context_vec_2)

#所有输入词元的上下文向量
all_scores_for = torch.empty(inputs.shape[0], inputs.shape[0])
for i, i_x in enumerate(inputs):
    for j, i_y in enumerate(inputs):
        all_scores_for[i][j] = torch.dot(i_x, i_y)
print(all_scores_for)

#全部注意力分数
all_scores = inputs @ inputs.T
print(all_scores)

#全部注意力权重
attn_weights = torch.softmax(all_scores, dim=-1)
print(attn_weights)

#全部注意力分数
all_attn_vecs = attn_weights @ inputs
print(all_attn_vecs)
