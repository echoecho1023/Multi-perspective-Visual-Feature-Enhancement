from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import eval_utils
import time
import os
from six.moves import cPickle
import traceback
import opts
import models
import sys
print(sys.path)

from data.my_dataloader import *
# from data.new_dataloader import *

from models.encoder import *
import skimage.io
import misc.utils as utils
from misc.rewards import init_scorer, get_self_critical_reward
from misc.loss_wrapper import LossWrapper

# import eval_utils
# import misc.utils as utils
# from misc.rewards import init_scorer, get_self_critical_reward
# from misc.loss_wrapper import LossWrapper
# from models.VitModel import VisionTransformer
try:
    import tensorboardX as tb
except ImportError:
    print("tensorboardX is not installed")
    tb = None

torch.cuda.set_device(0)

def add_summary_value(writer, key, value, iteration):
    if writer:
        writer.add_scalar(key, value, iteration)

def train(opt):
    clip_dim = 768
    # resnet_dim = 2048
    resnet_dim = 1024
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载数据
    loader = DataLoader(opt)
    opt.vocab_size = loader.vocab_size  # 1256
    opt.seq_length = loader.seq_length  # 17

    tb_summary_writer = tb and tb.SummaryWriter(opt.checkpoint_path)

    infos = {}
    histories = {}

    infos['iter'] = 0
    infos['epoch'] = 0
    infos['iterators'] = loader.iterators
    infos['split_ix'] = loader.split_ix
    infos['vocab'] = loader.get_vocab()
    infos['opt'] = opt

    iteration = infos.get('iter', 0)
    epoch = infos.get('epoch', 0)

    val_result_history = histories.get('val_result_history', {})
    loss_history = histories.get('loss_history', {})
    lr_history = histories.get('lr_history', {})
    ss_prob_history = histories.get('ss_prob_history', {})

    loader.iterators = infos.get('iterators', loader.iterators)
    loader.split_ix = infos.get('split_ix', loader.split_ix)
    if opt.load_best_score == 1:
        best_val_score = infos.get('best_val_score', None)

    """加载模型：特征融合模型、caption模型、预训练好的模型"""

    fusion_model = NewFusionModel(clip_dim=clip_dim, resnet_dim=resnet_dim,
                                      weight_path='G:/my_work/mycode/compare_test/weight/rsicd_off_clip_model.pth', device=device).to(device)

    fusion_model.cuda()
    model = models.setup(opt).cuda()

    lw_model = LossWrapper(model, opt)
    dp_lw_model = lw_model
    epoch_done = True
    dp_lw_model.train()

    if opt.noamopt:
        assert opt.caption_model == 'transformer', 'noamopt can only work with transformer'
        optimizer = utils.get_std_opt(
            model, factor=opt.noamopt_factor, warmup=opt.noamopt_warmup)
        optimizer._step = iteration
    elif opt.reduce_on_plateau:
        optimizer = utils.build_optimizer(model.parameters(), opt)
        optimizer = utils.ReduceLROnPlateau(optimizer, threshold_mode='rel', factor=0.5, patience=3)  # 自适应学习率
        # optimizer = utils.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    else:
        optimizer = utils.build_optimizer(model.parameters(), opt)

    """adam或者Radam"""
    # 设置融合模块的优化器 Load the optimizer
    fusion_optimizer = optim.Adam(
        fusion_model.parameters()
        , lr=opt.cnn_learning_rate, weight_decay=opt.cnn_weight_decay)

    # fusion_optimizer = optim.RAdam(
    #     fusion_model.parameters()
    #     , lr=opt.cnn_learning_rate, weight_decay=opt.cnn_weight_decay)

    if vars(opt).get('start_from', None) is not None:
        if opt.finetune_cnn_after != -1:
            if os.path.isfile(os.path.join(opt.start_from, 'optimizer-vit-best.pth')):
                fusion_optimizer.load_state_dict(torch.load(
                    os.path.join(opt.start_from, 'optimizer-vit-best.pth')))


    def save_checkpoint(model, encoder_model, infos, optimizer, vit_optimizer, histories=None, append=''):
        if len(append) > 0:
            append = '-' + append
        # if checkpoint_path doesn't exist
        if not os.path.isdir(opt.checkpoint_path):
            os.makedirs(opt.checkpoint_path)

        # 保存transformer编解码器的权重
        checkpoint_path = os.path.join(
            opt.checkpoint_path, 'model%s.pth' % append)
        torch.save(model.state_dict(), checkpoint_path)
        # print("model saved to {}".format(checkpoint_path))

        # 保存fusion_model的权重
        fusion_model_path = os.path.join(opt.checkpoint_path, 'fusion_model%s.pth' % append)
        torch.save(fusion_model.state_dict(), fusion_model_path)
        print("fusion_model saved to {}".format(fusion_model_path))

        optimizer_path = os.path.join(
            opt.checkpoint_path, 'optimizer%s.pth' % (append))
        torch.save(optimizer.state_dict(), optimizer_path)

        if opt.finetune_cnn_after != -1 and epoch >= opt.finetune_cnn_after:
            vit_optimizer_path = os.path.join(
                opt.checkpoint_path, 'optimizer%s-vit.pth' % (append))
            torch.save(vit_optimizer.state_dict(), vit_optimizer_path)

        with open(os.path.join(opt.checkpoint_path, 'infos_' + opt.id + '%s.pkl' % (append)), 'wb') as f:
            utils.pickle_dump(infos, f)
        if histories:
            with open(os.path.join(opt.checkpoint_path, 'histories_' + opt.id + '%s.pkl' % (append)), 'wb') as f:
                utils.pickle_dump(histories, f)

    # epoch_similarities = []
    # all_epochs = []

    try:
        while True:
            if epoch_done:
                if not opt.noamopt and not opt.reduce_on_plateau:
                    # Assign the learning rate
                    if epoch > opt.learning_rate_decay_start and opt.learning_rate_decay_start >= 0:
                        frac = (
                            epoch - opt.learning_rate_decay_start) // opt.learning_rate_decay_every
                        decay_factor = opt.learning_rate_decay_rate ** frac
                        opt.current_lr = opt.learning_rate * decay_factor
                    else:
                        opt.current_lr = opt.learning_rate
                    # set the decayed rate
                    utils.set_lr(optimizer, opt.current_lr)
                # Assign the scheduled sampling prob
                if epoch > opt.scheduled_sampling_start and opt.scheduled_sampling_start >= 0:
                    frac = (
                        epoch - opt.scheduled_sampling_start) // opt.scheduled_sampling_increase_every
                    opt.ss_prob = min(
                        opt.scheduled_sampling_increase_prob * frac, opt.scheduled_sampling_max_prob)
                    model.ss_prob = opt.ss_prob

                # Update the training stage of cnn
                if opt.finetune_cnn_after == -1 or epoch < opt.finetune_cnn_after:
                    for p in fusion_model.parameters():
                        p.requires_grad = False
                    fusion_model.eval()
                else:
                    for p in fusion_model.parameters():
                        p.requires_grad = True
                    fusion_model.train()

                # If start self critical training
                if opt.self_critical_after != -1 and epoch >= opt.self_critical_after:
                    sc_flag = True
                    # print(opt.cached_tokens)
                    init_scorer(opt.cached_tokens)

                else:
                    sc_flag = False

                epoch_done = False

            start = time.time()
            # 加载数据
            data = loader.get_batch('train', batch_size=opt.batch_size)
            torch.cuda.synchronize()
            print('Read data:', time.time() - start)

            torch.cuda.synchronize()
            start = time.time()

            tmp = [data['clip_fc_feats'], data['clip_g_feats'], data['res_fc_feats'],
                   data['gts_labels'], data['masks']]

            tmp = [_ if _ is None else _.cuda() for _ in tmp]
            clip_fc_feats, clip_g_feats, res_fc_feats, gts_labels, masks = tmp

            if opt.batch_size == 1:
                res_fc_feats = res_fc_feats.unsqueeze(0)

            clip_fea, resnet_fea, label_emb = fusion_model(clip_fc_feats, res_fc_feats, clip_g_feats,
                                                               encoder_mode='label_similar', similar_mode='three', output_mode='feature_label')  # feature_label
            clip_fea = clip_fea.unsqueeze(1).expand(*((clip_fea.size(0), opt.seq_per_img,) + clip_fea.size(
                )[1:])).contiguous().view((clip_fea.size(0) * opt.seq_per_img), -1, clip_fea.size()[-1])
            resnet_fea = resnet_fea.unsqueeze(1).expand(*((resnet_fea.size(0), opt.seq_per_img,) + resnet_fea.size(
                )[1:])).contiguous().view((resnet_fea.size(0) * opt.seq_per_img), -1, resnet_fea.size()[-1])

            label_emb = label_emb.expand(-1, opt.seq_per_img, -1)  # 扩展成 [32, 5, 512]
            label_emb = label_emb.contiguous().view(label_emb.size(0) * opt.seq_per_img, label_emb.size(2))  # 重塑为 [160, 512]
            model_out = dp_lw_model(clip_fea, resnet_fea, label_emb, gts_labels, masks, None, data['gts'], torch.arange(0, len(data['gts'])), sc_flag, opt)

            optimizer.zero_grad()
            if opt.finetune_cnn_after != -1 and epoch >= opt.finetune_cnn_after:
                fusion_optimizer.zero_grad()

            loss = model_out['loss'].mean()
            loss.backward()
            optimizer.step()

            if opt.finetune_cnn_after != -1 and epoch >= opt.finetune_cnn_after:
                utils.clip_gradient(fusion_optimizer, opt.grad_clip)
                fusion_optimizer.step()

            train_loss = loss.item()
            torch.cuda.synchronize()
            end = time.time()

            if not sc_flag:
                print("iter {} (epoch {}), train_loss = {:.3f}, time/batch = {:.3f}"
                      .format(iteration, epoch, train_loss, end - start))
            else:
                print("iter {} (epoch {}), avg_reward = {:.3f}, time/batch = {:.3f}"
                      .format(iteration, epoch, model_out['reward'].mean(), end - start))

            # Update the iteration and epoch
            iteration += 1
            if data['bounds']['wrapped']:
                epoch += 1
                epoch_done = True

            # Write the training loss summary
            if (iteration % opt.losses_log_every == 0):
                add_summary_value(tb_summary_writer,
                                  'train_loss', train_loss, iteration)
                if opt.noamopt:
                    opt.current_lr = optimizer.rate()
                elif opt.reduce_on_plateau:
                    opt.current_lr = optimizer.current_lr
                add_summary_value(tb_summary_writer,
                                  'learning_rate', opt.current_lr, iteration)
                add_summary_value(
                    tb_summary_writer, 'scheduled_sampling_prob', model.ss_prob, iteration)
                if sc_flag:
                    add_summary_value(
                        tb_summary_writer, 'avg_reward', model_out['reward'].mean(), iteration)

                loss_history[iteration] = train_loss if not sc_flag else model_out['reward'].mean(
                )
                lr_history[iteration] = opt.current_lr
                ss_prob_history[iteration] = model.ss_prob

            # update infos
            infos['iter'] = iteration
            infos['epoch'] = epoch
            infos['iterators'] = loader.iterators
            infos['split_ix'] = loader.split_ix

            # make evaluation on validation set, and save model
            if (iteration % opt.save_checkpoint_every == 0):
                # eval model
                eval_kwargs = {'split': 'val',
                               'dataset': opt.input_json}
                eval_kwargs.update(vars(opt))
                val_loss, predictions, lang_stats = eval_utils.eval_split(fusion_model, model, lw_model.crit, loader, opt, eval_kwargs)
                # print("val_loss:", val_loss)
                # print("predictions:", predictions)
                # print("lang_stats:", lang_stats)

                if opt.reduce_on_plateau:
                    if 'CIDEr' in lang_stats:
                        optimizer.scheduler_step(-lang_stats['CIDEr'])
                    else:
                        optimizer.scheduler_step(val_loss)
                # Write validation result into summary
                add_summary_value(tb_summary_writer,
                                  'validation loss', val_loss, iteration)
                if lang_stats is not None:
                    for k, v in lang_stats.items():
                        add_summary_value(tb_summary_writer, k, v, iteration)
                val_result_history[iteration] = {
                    'loss': val_loss, 'lang_stats': lang_stats, 'predictions': predictions}

                # Save model if is improving on validation result
                if opt.language_eval == 1:
                    current_score = lang_stats['CIDEr']
                else:
                    current_score = - val_loss

                best_flag = False

                if best_val_score is None or current_score > best_val_score:
                    best_val_score = current_score
                    best_flag = True

                infos['best_val_score'] = best_val_score
                histories['val_result_history'] = val_result_history
                histories['loss_history'] = loss_history
                histories['lr_history'] = lr_history
                histories['ss_prob_history'] = ss_prob_history

                save_checkpoint(model, fusion_model, infos,
                                optimizer, fusion_optimizer, histories)
                if opt.save_history_ckpt:
                    save_checkpoint(model, fusion_model, infos, optimizer, fusion_optimizer, append=str(iteration))

                if best_flag:
                    save_checkpoint(model, fusion_model, infos, optimizer, fusion_optimizer, append='best')

            # Stop if reaching max epochs
            if epoch >= opt.max_epochs and opt.max_epochs != -1:
                break

    except (RuntimeError, KeyboardInterrupt):
        print('Save ckpt on exception ...')
        save_checkpoint(model, fusion_model, infos, optimizer, fusion_optimizer)
        print('Save ckpt done.')
        stack_trace = traceback.format_exc()
        print(stack_trace)

    if opt.reduce_on_plateau:
        if 'CIDEr' in lang_stats:
            optimizer.scheduler_step(-lang_stats['CIDEr'])
        else:
            optimizer.scheduler_step(val_loss)

    if lang_stats is not None:
        for k, v in lang_stats.items():
            add_summary_value(tb_summary_writer, k, v, iteration)
    val_result_history[iteration] = {
        'loss': val_loss, 'lang_stats': lang_stats, 'predictions': predictions}


opt = opts.parse_opt()
train(opt)