from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import time
# import misc.utils as utils
from collections import OrderedDict
import torch

import sys
sys.path.append("cider")
# from ..cider.pyciderevalcap.ciderD.ciderD import CiderD
from mycode.compare_test.cider.pyciderevalcap.ciderD.ciderD import CiderD
sys.path.append("coco-caption")
# from pycocoevalcap.bleu.bleu import Bleu
from mycode.compare_test.cococaption.pycocoevalcap.bleu.bleu import Bleu

CiderD_scorer = None
Bleu_scorer = None


def init_scorer(cached_tokens):  # 初始化评分器
    # print(cached_tokens)
    global CiderD_scorer
    # CiderD_scorer = CiderD(df=cached_tokens)
    CiderD_scorer = CiderD_scorer or CiderD(df=cached_tokens)
    if CiderD_scorer is None:
        raise ValueError("CiderD_scorer initialization failed.")
    global Bleu_scorer
    Bleu_scorer = Bleu_scorer or Bleu(4)

def array_to_str(arr):  # 数组转字符串
    out = ''
    for i in range(len(arr)):
        out += str(arr[i]) + ' '
        if arr[i] == 0:
            break
    return out.strip()


"""# def get_self_critical_reward(model, clip_feat, resnet_feat, v_mask, data_gts, gen_result, opt):
# def get_self_critical_reward(model, fused_feats, label_emb, v_mask, data_gts, gen_result, opt):"""


def get_self_critical_reward(model, pre_model, pre_clip_feat, pre_resnet_feat, v_mask, data_gts, gen_result, opt):
    # reward = get_self_critical_reward(self.model, fused_feats, label_emb, v_mask, gts, gen_result, self.opt)
    """
       用于强化学习阶段的self-critical奖励计算。
       参数：
           model: 当前训练的模型，用于生成 sampled 句子。
           pre_model: 用于生成 baseline 参考句子的预训练 caption 模型。
           pre_clip_feat, pre_resnet_feat: baseline使用的特征，来源于 pre_fusion_model。
           data_gts: ground truth captions。
           gen_result: 当前模型采样生成的结果（sample）。
           opt: 参数配置。
       """
    batch_size = gen_result.size(0)  # batch_size = sample_size * seq_per_img
    seq_per_img = batch_size // len(data_gts)
    global CiderD_scorer
    CiderD_scorer = CiderD(df='sydney-modified_train-idf-idxs')

    # get greedy decoding baseline
    model.eval()
    with torch.no_grad():
        greedy_res, _ = pre_model(pre_clip_feat, pre_resnet_feat, None, mode='sample')
        # greedy_res, _ = model(clip_feat, resnet_feat, None, mode='sample')
        # greedy_res, _ = model(fused_feats, label_emb, None, mode='sample')
    model.train()
    
    gen_result = gen_result.data.cpu().numpy()
    greedy_res = greedy_res.data.cpu().numpy()

    res = OrderedDict()  # 原始代码

    for i in range(batch_size):
        res[i] = [array_to_str(gen_result[i])]
    for i in range(batch_size):
        res[batch_size + i] = [array_to_str(greedy_res[i])]

    gts = OrderedDict()
    for i in range(len(data_gts)):
        gts[i] = [array_to_str(data_gts[i][j]) for j in range(len(data_gts[i]))]

    res_ = [{'image_id':i, 'caption': res[i]} for i in range(2 * batch_size)]
    res__ = {i: res[i] for i in range(2 * batch_size)}
    gts = {i: gts[i % batch_size // seq_per_img] for i in range(2 * batch_size)}
    if CiderD_scorer is None:
        raise ValueError("CiderD_scorer initialization failed.")
    if opt.cider_reward_weight > 0:
        _, cider_scores = CiderD_scorer.compute_score(gts, res_)
        print('Cider scores:', _)
    else:
        cider_scores = 0

    if opt.bleu_reward_weight > 0:
        _, bleu_scores = Bleu_scorer.compute_score(gts, res__)
        bleu_scores = np.array(bleu_scores[3])
        print('Bleu scores:', _[3])
    else:
        bleu_scores = 0
    scores = opt.cider_reward_weight * cider_scores + opt.bleu_reward_weight * bleu_scores

    scores = scores[:batch_size] - scores[batch_size:]

    rewards = np.repeat(scores[:, np.newaxis], gen_result.shape[1], 1)

    return rewards


if __name__ == "__main__":
    arr = [1, 2, 3, 0, 4, 5]
    result = array_to_str(arr)
    print(result)


