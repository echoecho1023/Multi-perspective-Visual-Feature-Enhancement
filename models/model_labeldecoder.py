from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
import mask.misc.utils as utils

import copy
import math
import numpy as np
import mycode.compare_test.opts as opts

# from .CaptionModel import CaptionModel
from .AttModel import sort_pack_padded_sequence, pad_unsort_packed_sequence, pack_wrapper, AttModel
from .tools import sinusoid_encoding_table


class EncoderDecoder(nn.Module):
    """
    A standard Encoder-Decoder architecture. Base for this and many
    other models.
    tgt代表解码器输入
    src代表编码器输入
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src_clip, src_res, tgt, src_mask, tgt_mask, label_emb):
        "Take in and process masked src and target sequences."
        memory, memory_list = self.encode(src_clip, src_res)  # 获取每一层的输出
        return self.decode(memory_list, src_mask, tgt, tgt_mask, label_emb)

    def encode(self, src_clip, src_res, v_mask=None, clip_mask=None):
        return self.encoder(self.src_embed(src_clip), self.src_embed(src_res), v_mask, clip_mask)

    def decode(self, memory_list, src_mask, tgt, tgt_mask, label_emb, final=False):
        return self.decoder(self.tgt_embed(tgt), memory_list, src_mask, tgt_mask, label_emb, final)


class Generator(nn.Module):  # 这个类无修改
    "Define standard linear + softmax generation step."

    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return F.log_softmax(self.proj(x), dim=-1)


# Encoder
def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class Encoder(nn.Module):
    "Core encoder is a stack of N layers"

    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, y, mask, clip_mask):
        # def encode(self, src_clip, src_res, v_mask=None, clip_mask=None):
        "Pass the input (and mask) through each layer in turn."
        memory_list = []
        # for layer in self.layers:
        #     x = layer(x, y, mask, clip_mask)
        #     # print("x:", x.shape)
        #     x = self.norm(x)
        #     memory_list.append(x)  # 保存每一层的输出 160,49,512
        # return x, memory_list  # 返回所有层的输出

        for layer in self.layers:
            y = layer(x, y, mask, clip_mask)
            # print("x:", x.shape)
            y = self.norm(y)
            memory_list.append(y)  # 保存每一层的输出 160,49,512
        return y, memory_list  # 返回所有层的输出


# 归一化层
class LayerNorm(nn.Module):
    "Construct a layernorm module (See citation for details). 归一化层"

    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


# 残差连接
class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Note for code simplicity the norm is first as opposed to last.
    """

    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        "Apply residual connection to any sublayer with the same size."
        return x + self.dropout(sublayer(self.norm(x)))


# 整体encoder架构
class EncoderLayer(nn.Module):
    "Encoder is made up of self-attn and feed forward (defined below)"

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size
        self.norm = LayerNorm(size)
        self.src_attn = src_attn  # src_attn = self.attn

    def forward(self, x, y, mask, clip_mask):
        """Follow Figure 1 (left) for connections.
        x is resnet feature; y is clip feature
        """
        # y = self.norm(y)
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask) + self.src_attn(x, y, y, clip_mask))
        # y = self.sublayer[0](y, lambda y: self.self_attn(y, y, y, mask))
        return self.sublayer[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    "Decoder is made of self-attn, src-attn, and feed forward (defined below)"

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout, num_encoder_layers):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = clones(src_attn, num_encoder_layers)  # 每层对应一个交叉注意力模块   6个交叉注意力模块
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 4 + num_encoder_layers)
        self.num_encoder_layers = num_encoder_layers

        # 可训练权重向量
        self.weights = nn.Parameter(torch.ones(num_encoder_layers))  # 初始化为全1

    def forward(self, x, memory_layers, src_mask, tgt_mask, label_emb):

        x_kv = torch.cat([label_emb.unsqueeze(1), x], dim=1)
        l = tgt_mask.new_ones((x.size(0), tgt_mask.size(1), 1))
        # tgt_mask = torch.cat((l, tgt_mask), dim=-1)

        x = self.sublayer[0](x, lambda x: self.self_attn(x, x_kv, x_kv, tgt_mask))

        results = []
        for i in range(self.num_encoder_layers):
            result = self.sublayer[1 + i](x, lambda x: self.src_attn[i](x, memory_layers[i], memory_layers[i], src_mask))
            results.append(result)

        weights = F.softmax(self.weights, dim=0)  # 归一化权重
        weighted_output = sum(w * r for w, r in zip(weights, results))

        residual_output = self.sublayer[-1](weighted_output, self.feed_forward)  # 残差连接后的结果

        return residual_output, weighted_output  # 返回残差和非残差输出


class Decoder(nn.Module):
    "Generic N layer decoder with masking."

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x, memory_layers, src_mask, tgt_mask, label_emb, final=False):
        # return self.decoder(self.tgt_embed(tgt), memory_list, src_mask, tgt_mask, label_emb, final)
        o_list = []

        for layer in self.layers:
            x, o = layer(x, memory_layers, src_mask, tgt_mask, label_emb)
            o_list.append(o)
        feats = x
        return self.norm(self.dropout(feats))


# decoder的上三角掩码
def subsequent_mask(size):
    "Mask out subsequent positions."
    attn_shape = (1, size, size)
    subsequent_mask = np.triu(np.ones(attn_shape), k=1).astype('uint8')
    return torch.from_numpy(subsequent_mask) == 0


# 注意力
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) \
             / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    output = torch.matmul(p_attn, value)
    return output, p_attn


# 多头注意力
class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        "Take in model size and number of heads."
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        "Implements Figure 2"
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = \
            [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
             for l, x in zip(self.linears, (query, key, value))]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attn = attention(query, key, value, mask=mask,
                                 dropout=self.dropout)

        # 3) "Concat" using a view and apply a final linear.
        x = x.transpose(1, 2).contiguous() \
            .view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


# 位置编码
class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    "Implement the PE function."

    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class LabelTransformerModel(AttModel):

    def __init__(self, opt):
        super(LabelTransformerModel, self).__init__(opt)
        self.opt = opt

        delattr(self, 'att_embed')
        delattr(self, 'fc_embed')
        delattr(self, 'embed')
        self.embed = lambda x: x
        delattr(self, 'logit')
        del self.ctx2att

        tgt_vocab = self.vocab_size + 1
        self.model = self.make_model(
            src_vocab=0,
            tgt_vocab=tgt_vocab,
            N=opt.num_layers,
            d_model=512,  # the encoding size of each token in the vocabulary, and the image.
            d_ff=2048,  # size of the rnn in number of hidden nodes in each layer
            h=8,
            dropout=opt.drop_prob_lm
        )

    def make_model(self, src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
        "Helper: Construct a model from hyperparameters."
        c = copy.deepcopy
        attn = MultiHeadedAttention(h, d_model)
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        position = PositionalEncoding(d_model, dropout)
        model = EncoderDecoder(
            Encoder(EncoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
            Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout, num_encoder_layers=6), N),
            lambda x: x,  # 视觉特征不需要embedding，这里应该是位置编码，但是视觉特征就还好
            # nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
            nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),  # 对句子进行编码
            Generator(d_model, tgt_vocab))

        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform(p)
        return model

    def logit(self, x):  # unsafe way
        return self.model.generator.proj(x)

    def init_hidden(self, bsz):
        return None

    def _prepare_feature(self, clip_fea, resnet_fea, label_emb, v_mask=None):

        """
        这个函数是验证阶段使用的，所以没有seq
            预处理融合模块输出特征，用于 Transformer 的编码器。

            参数:
                fused_feats: 从融合模块输出的图像特征 (batch_size, seq_len, feature_dim)。
                masks: 特征对应的掩码，用于屏蔽无效特征 (batch_size, seq_len)。

            返回:
                memory: 编码器输出的上下文表示 (batch_size, seq_len, d_model)。
                masks: 注意力掩码 (batch_size, seq_len)。
            """
        print("first label_emb:", label_emb.shape)
        clip_fea, resnet_fea, label_emb, seq, v_mask, seq_mask = self._prepare_feature_forward(clip_fea, resnet_fea, label_emb, v_mask, seq=None)  # seq=None 验证过程不需要mask

        encoded_clip_feats = self.model.src_embed(clip_fea)  # (batch_size, seq_len, d_model)
        encoded_resnet_feats = self.model.src_embed(resnet_fea)

        memory_list = self.model.encode(encoded_clip_feats, encoded_resnet_feats, None)  # 这里由于图像特征长度都是一致的，所以不需要填充也就不需要掩码

        final_output, all_memory = memory_list
        print("子类中的_prepare_feature函数被调用了")

        return label_emb, all_memory, v_mask

    def _prepare_feature_forward(self, clip_fea, resnet_fea, label_emb, v_mask=None, seq=None):  # 给seq加mask的

        if seq is not None:  # 这里可以选择是否对seq进行mask

            seq = seq[:, :-1]

            seq_mask = (seq.data > 0).long()
            seq_mask[:, 0] += 1

            seq_mask = seq_mask.unsqueeze(-2)
            seq_mask = seq_mask & subsequent_mask(seq.size(-1)).to(seq_mask)

            random_mask = torch.rand((seq.size(0), seq.size(1))).cuda()

            random_mask = (random_mask > 0.3).long()

            seq = seq * random_mask  # 不对输入语句进行随机mask
            # seq = seq

        else:
            seq_mask = None

        return clip_fea, resnet_fea, label_emb, seq, v_mask, seq_mask

    def _forward(self, clip_fea, resnet_fea, label_emb, seq, v_mask=None):  # seq=None
        clip_fea, resnet_fea, label_emb, seq, v_mask, seq_mask = self._prepare_feature_forward(clip_fea, resnet_fea, label_emb, v_mask, seq)

        out = self.model(clip_fea, resnet_fea, seq, v_mask, seq_mask, label_emb)

        outputs = self.model.generator(out)

        return outputs

    def core(self, it, memory, label_emb, state, v_mask, final=False):
        """
        推理阶段：逐步生成序列。
        """
        if state is None:
            ys = it.unsqueeze(1)
        else:
            ys = torch.cat([state[0][0], it.unsqueeze(1)], dim=1)
        # 根据目标序列生成掩码
        tgt_mask = subsequent_mask(ys.size(1)).to(memory[0].device)
        tgt_mask = tgt_mask.expand(ys.size(0), tgt_mask.size(1), tgt_mask.size(2))

        # 解码器生成输出
        out = self.model.decode(memory, v_mask, ys, tgt_mask, label_emb, final)

        return out[:, -1], [ys.unsqueeze(0)]


class Batch:
    "Object for holding a batch of data with mask during training."

    def __init__(self, src, trg=None, pad=0):
        self.src = src
        self.src_mask = (src != pad).unsqueeze(-2)
        if trg is not None:
            self.trg = trg[:, :-1]
            self.trg_y = trg[:, 1:]
            self.trg_mask = self.make_std_mask(self.trg, pad)
            self.ntokens = (self.trg_y != pad).data.sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        "Create a mask to hide padding and future words."
        tgt_mask = (tgt != pad).unsqueeze(-2)
        tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(tgt_mask.data)
        return tgt_mask

