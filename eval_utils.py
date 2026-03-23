from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn

import numpy as np
import json
from json import encoder
import random
import string
import time
import os
import sys
import misc.utils as utils


bad_endings = ['a', 'an', 'the', 'in', 'for', 'at', 'of', 'with',
               'before', 'after', 'on', 'upon', 'near', 'to', 'is', 'are', 'am']
bad_endings += ['the']

# 判断最后一个单词是否非法
def count_bad(sen):
    sen = sen.split(' ')
    if sen[-1] in bad_endings:
        return 1
    else:
        return 0


def language_eval(dataset, preds, model_id, split):
    import sys
    sys.path.append("cococaption")
    annFile = 'cococaption/annotations/rsicd_val2014.json'
    # annFile = 'cococaption/annotations/ucm_data.json'
    # annFile = 'cococaption/annotations/sydney_data.json'
    # annFile = 'cococaption/annotations/sydney_modified_val.json'
    # annFile = 'cococaption/annotations/sydney_plus_val.json'
    # annFile = 'cococaption/annotations/ucm_modified_val.json'
    from cococaption.pycocotools.coco import COCO
    from cococaption.pycocoevalcap.eval import COCOEvalCap

    if not os.path.isdir('eval_results'):
        os.mkdir('eval_results')

    # cache_path = os.path.join('eval_results/', '.cache_' + model_id + '_' + split + '.json')
    # 使用时间戳或者 epoch 信息生成唯一的文件名
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    # cache_path = os.path.join('eval_results/Sydney', f'.cache_{model_id}_{split}_{timestamp}.json')
    cache_path = os.path.join('eval_results/RSICD', f'.cache_{model_id}_{split}_{timestamp}.json')
    # cache_path = os.path.join('eval_results/UCM', f'.cache_{model_id}_{split}_{timestamp}.json')
    coco = COCO(annFile)
    valids = coco.getImgIds()
    print(valids)

    preds_filt = [p for p in preds if p['image_id'] in valids]
    print('using %d/%d predictions' % (len(preds_filt), len(preds)))
    # serialize to temporary json file. Sigh, COCO API...
    json.dump(preds_filt, open(cache_path, 'w'))

    cocoRes = coco.loadRes(cache_path)
    cocoEval = COCOEvalCap(coco, cocoRes)
    cocoEval.params['image_id'] = cocoRes.getImgIds()
    cocoEval.evaluate()

    # create output dictionary
    out = {}
    for metric, score in cocoEval.eval.items():
        out[metric] = score

    imgToEval = cocoEval.imgToEval
    for p in preds_filt:
        image_id, caption = p['image_id'], p['caption']
        imgToEval[image_id]['caption'] = caption

    out['bad_count_rate'] = sum([count_bad(_['caption'])
                                 for _ in preds_filt]) / float(len(preds_filt))

    # outfile_path = os.path.join(
    #     'eval_results/', model_id + '_' + split + '.json')
    # with open(outfile_path, 'w') as outfile:
    #     json.dump({'overall': out, 'imgToEval': imgToEval}, outfile)

    # 保存结果，使用唯一文件名避免覆盖
    outfile_path = os.path.join(
        'eval_results/RSICD', f'{model_id}_{split}_{timestamp}.json')
    with open(outfile_path, 'w') as outfile:
        json.dump({'overall': out, 'imgToEval': imgToEval}, outfile)

    return out


def eval_split(encoder_model, model, crit, loader, opt, eval_kwargs={}):
    # 从eval_kwargs里获取参数
    verbose = eval_kwargs.get('verbose', True)
    verbose_beam = eval_kwargs.get('verbose_beam', 1)
    verbose_loss = eval_kwargs.get('verbose_loss', 1)
    num_images = eval_kwargs.get('num_images', eval_kwargs.get('val_images_use', -1))
    split = eval_kwargs.get('split', 'val')
    lang_eval = eval_kwargs.get('language_eval', 0)
    dataset = eval_kwargs.get('dataset', 'rsicd')
    beam_size = eval_kwargs.get('beam_size', 3)
    remove_bad_endings = eval_kwargs.get('remove_bad_endings', 0)

    # Use this nasty way to make other code clean since it's a global configuration
    os.environ["REMOVE_BAD_ENDINGS"] = str(remove_bad_endings)

    # 确定验证模式
    encoder_model.eval()
    model.eval()

    loader.reset_iterator(split)

    n = 0
    loss = 0
    loss_sum = 0
    loss_evals = 1e-8
    predictions = []

    # 添加时间戳到文件名，防止覆盖 添加的
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    # 验证流程
    while True:
        data = loader.get_batch(split)

        n = n + loader.batch_size

        tmp = [data['clip_fc_feats'], data['clip_g_feats'], data['res_fc_feats'],
               data['gts_labels'], data['masks']]
        tmp = [_.cuda() if _ is not None else _ for _ in tmp]
        clip_fc_feats, clip_g_feats, res_fc_feats, gts_labels, masks = tmp

        if opt.batch_size == 1:
            res_fc_feats = res_fc_feats.unsqueeze(0)

        with torch.no_grad():

            clip_fea, resnet_fea, label_emb = encoder_model(clip_fc_feats, res_fc_feats, clip_g_feats, encoder_mode='label_similar', similar_mode='two', output_mode='feature_label')  # global
            clip_fea = clip_fea.unsqueeze(1).expand(*((clip_fea.size(0), 5,) + clip_fea.size(
                )[1:])).contiguous().view((clip_fea.size(0) * 5), -1, clip_fea.size()[-1])
            resnet_fea = resnet_fea.unsqueeze(1).expand(*((resnet_fea.size(0), 5,) + resnet_fea.size(
                )[1:])).contiguous().view((resnet_fea.size(0) * 5), -1, resnet_fea.size()[-1])
            label_emb = label_emb.expand(-1, opt.seq_per_img, -1)  # 扩展成 [32, 5, 512]
            label_emb = label_emb.contiguous().view(label_emb.size(0) * opt.seq_per_img, label_emb.size(2))

            _clip_fea = clip_fea
            _resnet_fea = resnet_fea
            _label_me = label_emb


        if data.get('gts_labels', None) is not None:
            with torch.no_grad():  # 计算损失
                seq = model(clip_fea, resnet_fea, label_emb, gts_labels, None)
                loss = crit(seq, gts_labels[:, 1:], masks[:, 1:]).item()
            loss_sum = loss_sum + loss
            loss_evals = loss_evals + 1

        # forward the model to also get generated samples for each image  生成描述，而不计算损失
        with torch.no_grad():
            """encoder 融合"""
            tmp = [
                    _clip_fea[np.arange(loader.batch_size) * loader.seq_per_img],
                    _resnet_fea[np.arange(loader.batch_size) * loader.seq_per_img],
                    _label_me[np.arange(loader.batch_size) * loader.seq_per_img]
                ]
            tmp = [_.cuda() if _ is not None else _ for _ in tmp]
            clip_fea, resnet_fea, label_emb = tmp
            seq = model(clip_fea, resnet_fea, label_emb, None, opt=eval_kwargs, mode='sample')[0].data  # None,


        # Print beam search
        if beam_size > 1 and verbose_beam:
            for i in range(loader.batch_size):
                print('\n'.join([utils.decode_sequence(loader.get_vocab(), _['seq'].unsqueeze(0))[0] for _ in model.done_beams[i]]))
                print('--' * 10)

        sents = utils.decode_sequence(loader.get_vocab(), seq)  # sents是预测的句子

        for k, sent in enumerate(sents):
            entry = {'image_id': data['infos'][k]['id'],
                     'caption': sent,
                     'image_path':os.path.join(data['infos'][k]['file_path'])}

            if eval_kwargs.get('dump_path', 0) == 1:
                entry['file_name'] = data['infos'][k]['file_path']
            predictions.append(entry)

            # if eval_kwargs.get('dump_images', 0) == 0:
            #     # dump the raw image to vis/ folder
            #     cmd = 'cp "' + os.path.join( data['infos'][k]['file_path']) + \
            #         '" vis/imgs/img' + \
            #         str(len(predictions)) + '.jpg'
            #     # bit gross
            #     print(cmd)
            #     os.system(cmd)

            if eval_kwargs.get('dump_images', 0) == 0:
                # dump the raw image to vis/ folder with unique names
                img_save_path = os.path.join('vis', 'imgs', f'img_{len(predictions)}_{timestamp}.jpg')
                cmd = f'cp "{data["infos"][k]["file_path"]}" {img_save_path}'
                print(cmd)
                os.system(cmd)

            if verbose:
                print('image %s: %s' % (entry['image_id'], entry['caption']))

        # if we wrapped around the split or used up val imgs budget then bail
        ix0 = data['bounds']['it_pos_now']
        ix1 = data['bounds']['it_max']
        if num_images != -1:
            ix1 = min(ix1, num_images)
        for i in range(n - ix1):
            predictions.pop()

        if verbose:
            print('evaluating validation preformance... %d/%d (%f)' %
                  (ix0 - 1, ix1, loss))

        if data['bounds']['wrapped']:
            break
        if num_images >= 0 and n >= num_images:
            break

    lang_stats = None
    if lang_eval == 1:
        lang_stats = language_eval(
            dataset, predictions, eval_kwargs['id'], split)

    # Switch back to training mode
    encoder_model.train()
    model.train()
    return loss_sum / loss_evals, predictions, lang_stats
