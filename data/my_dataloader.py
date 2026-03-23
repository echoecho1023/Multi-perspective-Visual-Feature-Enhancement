from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import h5py
import lmdb
import os
import numpy as np
import random

import torch
import torch.utils.data as data

import multiprocessing
import six


class HybridLoader:

    def __init__(self, db_path, ext, key=None):
        self.db_path = db_path
        self.ext = ext
        self.key = key
        if self.ext == '.npy':
            self.loader = lambda x: np.load(x)
        else:
            self.loader = lambda x: np.load(x)[self.key] if self.key else self._load_first_array

        if db_path.endswith('.lmdb'):
            self.db_type = 'lmdb'
            self.env = lmdb.open(db_path, subdir=os.path.isdir(db_path),
                                 readonly=True, lock=False,
                                 readahead=False, meminit=False)
        else:
            self.db_type = 'dir'

    def _load_first_array(self, npz_path):
        """加载 .npz 文件中的第一个数组"""
        data = np.load(npz_path)
        first_key = data.files[0]  # 获取第一个数组的键
        return data[first_key]      # 返回第一个数组

    def get(self, key):

        if self.db_type == 'lmdb':
            env = self.env
            with env.begin(write=False) as txn:
                byteflow = txn.get(key)
            f_input = six.BytesIO(byteflow)
        else:
            f_input = os.path.join(self.db_path, key + self.ext)
            if not os.path.exists(f_input):
                raise FileNotFoundError(f"File '{f_input}' does not exist.")

        # load image
        feat = self.loader(f_input)

        return feat


class DataLoader(data.Dataset):

    def reset_iterator(self, split):
        del self._prefetch_process[split]
        self._prefetch_process[split] = BlobFetcher(
            split, self, split == 'train')
        self.iterators[split] = 0

    def get_vocab_size(self):
        return self.vocab_size

    def get_vocab(self):
        return self.ix_to_word

    def get_seq_length(self):
        return self.seq_length

    def __init__(self, opt):
        self.opt = opt
        self.batch_size = self.opt.batch_size
        self.seq_per_img = opt.seq_per_img

        # feature related options
        # self.use_fc = getattr(opt, 'use_fc', True)
        # self.use_att = getattr(opt, 'use_att', True)
        # self.use_box = getattr(opt, 'use_box', 0)
        # self.norm_att_feat = getattr(opt, 'norm_att_feat', 0)
        # self.norm_box_feat = getattr(opt, 'norm_box_feat', 0)

        # load the json file which contains additional information about the dataset
        print('DataLoader loading json file: ', opt.input_json)
        self.info = json.load(open(self.opt.input_json))
        self.ix_to_word = self.info['ix_to_word']
        self.vocab_size = len(self.ix_to_word)
        print('vocab size is ', self.vocab_size)

        # open the hdf5 file
        print('DataLoader loading h5 file: ', opt.input_resnet_local_dir,
              opt.input_resnet_fc_dir, opt.input_clip_local_dir, opt.input_clip_global_dir, opt.input_label_h5)
        self.h5_label_file = h5py.File(self.opt.input_label_h5, 'r')

        self.clip_fc_loader = HybridLoader(self.opt.input_clip_local_dir, '.npz', 'features')
        self.clip_g_loader = HybridLoader(self.opt.input_clip_global_dir, '.npz', 'g_feature')  # 普通clip的全连接特征key为g_feature
        # self.remoteclip_loader = HybridLoader(self.opt.input_remoteclip_dir, '.npz', 'features')   # remote clip的全连接特征key为features
        self.res_fc_loader = HybridLoader(self.opt.input_resnet_local_dir, '.npy')

        # load in the sequence data
        seq_size = self.h5_label_file['labels'].shape
        self.seq_length = seq_size[1]
        print('max sequence length in data is', self.seq_length)
        # load the pointers in full to RAM (should be small enough)
        self.label_start_ix = self.h5_label_file['label_start_ix'][:]
        self.label_end_ix = self.h5_label_file['label_end_ix'][:]

        self.num_images = self.label_start_ix.shape[0]
        print('read %d image features' % (self.num_images))

        # separate out indexes for each of the provided splits 往split_ix里加图像id
        # split_ix = {'train': [0,1,2,3,4...], 'val': [100,101,102,...], 'test': [1000,1001,1002,...]}
        self.split_ix = {'train': [], 'val': [], 'test': []}
        for ix in range(len(self.info['images'])):
            img = self.info['images'][ix]
            if img['split'] == 'train':
                self.split_ix['train'].append(ix)
            elif img['split'] == 'val':
                self.split_ix['val'].append(ix)
            elif img['split'] == 'test':
                self.split_ix['test'].append(ix)
            elif opt.train_only == 0:  # restval
                self.split_ix['train'].append(ix)

        print('assigned %d images to split train' %
              len(self.split_ix['train']))
        print('assigned %d images to split val' % len(self.split_ix['val']))
        print('assigned %d images to split test' % len(self.split_ix['test']))

        self.iterators = {'train': 0, 'val': 0, 'test': 0}

        self._prefetch_process = {}  # The three prefetch process
        for split in self.iterators.keys():
            self._prefetch_process[split] = BlobFetcher(split, self, split == 'train')
            # Terminate the child process when the parent exists

        def cleanup():
            print('Terminating BlobFetcher')
            for split in self.iterators.keys():
                del self._prefetch_process[split]
        import atexit
        atexit.register(cleanup)

    def get_captions(self, ix, seq_per_img):
        # fetch the sequence labels
        ix1 = self.label_start_ix[ix] - 1  # label_start_ix starts from 1
        ix2 = self.label_end_ix[ix] - 1
        ncap = ix2 - ix1 + 1  # number of captions available for this image
        assert ncap > 0, 'an image does not have any label. this can be handled but right now isn\'t'

        if ncap < seq_per_img:
            # we need to subsample (with replacement)
            seq = np.zeros([seq_per_img, self.seq_length], dtype='int')
            for q in range(seq_per_img):
                ixl = random.randint(ix1, ix2)
                seq[q, :] = self.h5_label_file['labels'][ixl, :self.seq_length]
        else:
            ixl = random.randint(ix1, ix2 - seq_per_img + 1)
            seq = self.h5_label_file['labels'][ixl: ixl
                                               + seq_per_img, :self.seq_length]

        return seq

    def get_batch(self, split, batch_size=None, seq_per_img=None):
        batch_size = batch_size or self.batch_size
        seq_per_img = seq_per_img or self.seq_per_img

        # np.ndarray((batch_size * seq_per_img, self.opt.fc_feat_size), dtype = 'float32')
        clip_fc_batch = []
        # np.ndarray((batch_size * seq_per_img, 14, 14, self.opt.att_feat_size), dtype = 'float32')
        clip_g_batch = []
        res_fc_batch = []
        # remote_batch = []
        # np.zeros([batch_size * seq_per_img, self.seq_length + 2], dtype = 'int')
        label_batch = []
        id_batch = []

        wrapped = False

        infos = []
        gts = []

        for i in range(batch_size):
            # fetch image
            tmp_clip_fc, tmp_clip_g, tmp_res_fc, ix, tmp_wrapped = self._prefetch_process[split].get()
            if tmp_wrapped:
                wrapped = True

            clip_fc_batch.append(tmp_clip_fc)
            clip_g_batch.append(tmp_clip_g)
            res_fc_batch.append(tmp_res_fc)
            # remote_batch.append(tmp_remote)

            tmp_label = np.zeros([seq_per_img, self.seq_length + 2], dtype='int')
            tmp_label[:, 1: self.seq_length + 1] = self.get_captions(ix, seq_per_img)
            label_batch.append(tmp_label)

            # Used for reward evaluation
            gts.append(self.h5_label_file['labels'][self.label_start_ix[ix] - 1: self.label_end_ix[ix]])

            # record associated info as well
            info_dict = {}
            info_dict['ix'] = ix
            info_dict['id'] = self.info['images'][ix]['id']
            info_dict['file_path'] = self.info['images'][ix]['file_path']
            infos.append(info_dict)

        clip_fc_batch, clip_g_batch, res_fc_batch, label_batch, gts, infos = \
            zip(*sorted(zip(clip_fc_batch, clip_g_batch, res_fc_batch, label_batch, gts, infos), key=lambda x: 0, reverse=True))

        # 整合数据到data字典
        data = {}

        data['clip_fc_feats'] = np.squeeze(np.stack([[_] for _ in clip_fc_batch]), 1)

        max_g_len = max([_.shape[0] for _ in clip_g_batch])
        data['clip_g_feats'] = np.zeros([len(clip_g_batch), max_g_len, clip_g_batch[0].shape[1]], dtype='float32')
        for i in range(len(clip_g_batch)):
            data['clip_g_feats'][i, :clip_g_batch[i].shape[0]] = clip_g_batch[i]

        data['res_fc_feats'] = np.squeeze(np.stack([[_] for _ in res_fc_batch]))

        # att_mask暂时不需要

        # data['att_masks'] = np.zeros(
        #     data['att_feats'].shape[:2], dtype='float32')
        # for i in range(len(att_batch)):
        #     data['att_masks'][i, :att_batch[i].shape[0]] = 1
        # # set att_masks to None if attention features have same length
        # if data['att_masks'].sum() == data['att_masks'].size:
        #     data['att_masks'] = None

        # Move gts to GPU
        def move_nested_to_cuda(item):
            if isinstance(item, list):
                return [move_nested_to_cuda(x) for x in item]
            if isinstance(item, tuple):
                return tuple(move_nested_to_cuda(x) for x in item)
            if isinstance(item, torch.Tensor):
                return item.cuda()
            return item

        data['gts_labels'] = np.vstack(label_batch)

        # 生成句子mask
        nonzeros = np.array(list(map(lambda x: (x != 0).sum() + 2, data['gts_labels'])))
        mask_batch = np.zeros(
            [data['gts_labels'].shape[0], self.seq_length + 2], dtype='float32')
        for ix, row in enumerate(mask_batch):
            row[:nonzeros[ix]] = 1
        data['masks'] = mask_batch


        data['gts'] = gts  # all ground truth captions of each images
        data['bounds'] = {'it_pos_now': self.iterators[split],
                          'it_max': len(self.split_ix[split]), 'wrapped': wrapped}
        data['infos'] = infos

        # Turn all ndarray to torch tensor
        data = {k: torch.from_numpy(v) if type(
            v) is np.ndarray else v for k, v in data.items()}

        data['gts_labels'] = torch.LongTensor(np.vstack(label_batch))

        return data

    def __getitem__(self, index):
        ix = index
        clip_fc = self.clip_fc_loader.get(str(self.info['images'][ix]['id']))
        clip_g = self.clip_g_loader.get(str(self.info['images'][ix]['id']))
        res_fc = self.res_fc_loader.get(str(self.info['images'][ix]['id']))
        # remote_fc = self.remoteclip_loader.get(str(self.info['images'][ix]['id']))

        return (clip_fc,
                clip_g,
                res_fc,
                ix)

    def __len__(self):
        return len(self.info['images'])


class SubsetSampler(torch.utils.data.sampler.Sampler):
    r"""Samples elements randomly from a given list of indices, without replacement.
    Arguments:
        indices (list): a list of indices
    """

    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return (self.indices[i] for i in range(len(self.indices)))

    def __len__(self):
        return len(self.indices)


class BlobFetcher():
    """Experimental class for prefetching blobs in a separate process."""

    def __init__(self, split, dataloader, if_shuffle=False):
        """
        db is a list of tuples containing: imcrop_name, caption, bbox_feat of gt box, imname
        """
        self.split = split
        self.dataloader = dataloader
        self.if_shuffle = if_shuffle

    # Add more in the queue
    def reset(self):
        """
        Two cases for this function to be triggered:
        1. not hasattr(self, 'split_loader'): Resume from previous training. Create the dataset given the saved split_ix and iterator
        2. wrapped: a new epoch, the split_ix and iterator have been updated in the get_minibatch_inds already.
        """
        # batch_size is 1, the merge is done in DataLoader class
        self.split_loader = iter(data.DataLoader(dataset=self.dataloader,
                                                 batch_size=1,
                                                 sampler=SubsetSampler(
                                                     self.dataloader.split_ix[self.split][self.dataloader.iterators[self.split]:]),
                                                 shuffle=False,
                                                 pin_memory=True,

                                                 collate_fn=lambda x: x[0]))

    def _get_next_minibatch_inds(self):
        max_index = len(self.dataloader.split_ix[self.split])
        wrapped = False

        ri = self.dataloader.iterators[self.split]
        ix = self.dataloader.split_ix[self.split][ri]

        ri_next = ri + 1
        if ri_next >= max_index:
            ri_next = 0
            if self.if_shuffle:
                random.shuffle(self.dataloader.split_ix[self.split])
            wrapped = True
        self.dataloader.iterators[self.split] = ri_next

        return ix, wrapped

    def get(self):
        if not hasattr(self, 'split_loader'):
            self.reset()

        ix, wrapped = self._get_next_minibatch_inds()
        # tmp = self.split_loader.next()
        tmp = next(self.split_loader)
        if wrapped:
            self.reset()

        # assert tmp[3] == ix, "ix not equal"
        assert tmp[3] == ix, "ix not equal"

        return tmp + [wrapped]
