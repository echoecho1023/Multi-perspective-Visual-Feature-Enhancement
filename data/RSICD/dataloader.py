from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import h5py
import numpy as np
import random
import os
import torch
from torch.utils.data import Dataset, DataLoader


class DataLoader(Dataset):

    def get_vocab(self):
        return self.ix_to_word

    def get_seq_length(self):
        return self.seq_length

    def get_vocab_size(self):
        return self.vocab_size

    def __init__(self, opt):
        self.opt = opt
        self.batch_size = self.opt.batch_size
        self.seq_per_img = self.opt.seq_per_img

        # 加载数据和初始化
        self.info = json.load(open(self.opt.input_json))
        self.ix_to_word = self.info['ix_to_word']
        self.vocab_size = len(self.ix_to_word)

        self.h5_label_file = h5py.File(self.opt.input_label_h5, 'r')
        self.seq_length = self.h5_label_file['labels'].shape[1]

        self.label_start_ix = self.h5_label_file['label_start_ix'][:]
        self.label_end_ix = self.h5_label_file['label_end_ix'][:]
        self.num_images = self.label_start_ix.shape[0]

        # 按分割加载图像索引
        self.split_ix = {'train': [], 'val': [], 'test': []}
        for ix, img in enumerate(self.info['images']):
            self.split_ix[img['split']].append(ix)

        # 初始化迭代器
        self.iterators = {'train': 0, 'val': 0, 'test': 0}

    def get_features(self, img_id):
        # 直接从文件加载特征
        resnet_path = os.path.join(self.opt.input_resnet_local_dir, f"{img_id}.npy")
        clip_path = os.path.join(self.opt.input_clip_local_dir, f"{img_id}.npz")
        clip_g_path = os.path.join(self.opt.input_clip_fc_dir, f"{img_id}.npz")

        # 加载 ResNet 卷积特征
        resnet_features = np.load(resnet_path)

        # 加载 CLIP 特征
        clip_features = np.load(clip_path)['features']

        # 加载 clip全连接特征
        clip_g_features = np.load(clip_g_path)

        return resnet_features, clip_features, clip_g_features

    def get_batch(self, split, batch_size=None, seq_per_img=None):
        batch_size = batch_size or self.batch_size
        seq_per_img = seq_per_img or self.seq_per_img

        resnet_batch = []
        clip_batch = []
        clip_g_batch = []
        label_batch = []

        gts = []
        infos = []

        for i in range(batch_size):
            img_id = self.split_ix[split][self.iterators[split]]  # 获取当前图像索引
            self.iterators[split] += 1
            if self.iterators[split] >= len(self.split_ix[split]):
                self.iterators[split] = 0  # 如果到达末尾，重置迭代器

            # 加载特征
            resnet_features, clip_features, clip_g_features = self.get_features(img_id)

            # 将加载的特征添加到批量列表中
            clip_batch.append(clip_features)
            clip_g_batch.append(clip_g_features)
            resnet_batch.append(resnet_features)


            # 获取描述标签
            tmp_label = np.zeros([seq_per_img, self.seq_length + 2], dtype='int')
            tmp_label[:, 1:self.seq_length + 1] = self.get_captions(img_id, seq_per_img)
            label_batch.append(tmp_label)

            # 获取真实标签
            gts.append(self.h5_label_file['labels'][self.label_start_ix[img_id] - 1: self.label_end_ix[img_id]])

            # 记录相关信息
            info_dict = {
                'ix': img_id,
                'id': self.info['images'][img_id]['id'],
                'file_path': self.info['images'][img_id]['file_path']
            }
            infos.append(info_dict)

        # 处理批次数据
        data = {
            'resnet_feats': np.stack(resnet_batch),
            'clip_feats': np.stack(clip_batch),
            'fc_feats': np.stack(clip_g_batch),
            'labels': np.vstack(label_batch),
            'gts': gts,
            'infos': infos,
            'bounds': {'it_pos_now': self.iterators[split], 'it_max': len(self.split_ix[split])}
        }

        # 转换为 PyTorch 张量
        data = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in data.items()}

        return data

    def get_captions(self, ix, seq_per_img):
        # 获取描述句子
        ix1 = self.label_start_ix[ix] - 1
        ix2 = self.label_end_ix[ix] - 1
        ncap = ix2 - ix1 + 1
        assert ncap > 0, 'an image does not have any label.'

        if ncap < seq_per_img:
            seq = np.zeros([seq_per_img, self.seq_length], dtype='int')
            for q in range(seq_per_img):
                ixl = random.randint(ix1, ix2)
                seq[q, :] = self.h5_label_file['labels'][ixl, :self.seq_length]
        else:
            ixl = random.randint(ix1, ix2 - seq_per_img + 1)
            seq = self.h5_label_file['labels'][ixl: ixl + seq_per_img, :self.seq_length]

        return seq

    def __getitem__(self, index):
        # 直接获取指定索引的数据
        img_id = self.split_ix['train'][index]  # 假设我们在训练集中
        resnet_feat, clip_feat, fc_feat = self.get_features(img_id)

        return resnet_feat, clip_feat, fc_feat

    def __len__(self):
        return len(self.split_ix['train'])  # 返回训练集的样本数量
