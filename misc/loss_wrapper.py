import torch
import compare_test.misc.utils as utils
from misc.rewards import init_scorer, get_self_critical_reward

class LossWrapper(torch.nn.Module):
    def __init__(self, model, opt):
        super(LossWrapper, self).__init__()
        self.opt = opt
        self.model = model
        if opt.label_smoothing > 0:
            self.crit = utils.LabelSmoothing(smoothing=opt.label_smoothing)
        else:
            self.crit = utils.LanguageModelCriterion()
        self.rl_crit = utils.RewardCriterion()  # 强化学习损失



    def forward(self, clip_feat, resnet_feat, label_emb, gts_labels, masks, v_mask, gts, gt_indices, sc_flag, opt):
        out = {}
        if not sc_flag:
            if opt.caption_model == 'm2transformer':
                loss = self.crit(self.model(fused_feats, label_emb, gts_labels, v_mask), gts_labels[:, 1:], masks[:, 1:])
            if opt.caption_model == 'MV':
                loss = self.crit(self.model(clip_feat, resnet_feat, gts_labels, v_mask), gts_labels[:, 1:], masks[:, 1:])
            if opt.caption_model == 'label':
                loss = self.crit(self.model(clip_feat, resnet_feat, label_emb, gts_labels, v_mask), gts_labels[:, 1:], masks[:, 1:])
        else:
            gen_result, sample_logprobs = self.model(clip_feat, resnet_feat, v_mask, opt={'sample_max': 0}, mode='sample')
            # gen_result, sample_logprobs = self.model(label_emb, fused_feats, v_mask, opt={'sample_max': 0}, mode='sample')
            gts = [gts[_] for _ in gt_indices.tolist()]
            reward = get_self_critical_reward(self.model, pre_model, pre_clip_feat, pre_resnet_feat, v_mask, gts, gen_result, self.opt)
            # reward = get_self_critical_reward(self.model, clip_feat, resnet_feat, v_mask, gts, gen_result, self.opt)
            # reward = get_self_critical_reward(self.model, label_emb, fused_feats, v_mask, gts, gen_result, self.opt)
            reward = torch.from_numpy(reward).float().to(gen_result.device)
            loss = self.rl_crit(sample_logprobs, gen_result.data, reward)
            # if loss<-2:
            #     loss=torch.tensor(-2.0,requires_grad=True).cuda()
            out['reward'] = reward[:, 0] #.mean()
        out['loss'] = loss
        return out
