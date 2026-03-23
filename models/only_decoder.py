import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import math
import numpy as np

from .AttModel import sort_pack_padded_sequence, pad_unsort_packed_sequence, pack_wrapper
from .tools import sinusoid_encoding_table


class EncoderDecoder(nn.Module):
    """
    A standard Encoder-Decoder architecture. Base for this and many
    other models.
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
        return self.decode(src_clip, src_res, src_mask, tgt, tgt_mask, label_emb)

    def decode(self, src_clip, src_res, src_mask, tgt, tgt_mask, label_emb, final=False):
        return self.decoder(self.tgt_embed(tgt), src_clip, src_res, src_mask, tgt_mask, label_emb, final)


class Generator(nn.Module):  # 这个类无修改
    "Define standard linear + softmax generation step."
    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return F.log_softmax(self.proj(x), dim=-1)


def clones(module, N):
    "Produce N identical layers."
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class LayerNorm(nn.Module):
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


class DecoderLayer(nn.Module):
    "Decoder is made of self-attn, src-attn, and feed forward (defined below)"

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout, num_encoder_layers):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.label_linear = nn.Linear(768, 512)
        self.self_attn = self_attn
        self.src_attn = clones(src_attn, 2)  # 每层对应一个交叉注意力模块   6个交叉注意力模块
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 4)
        self.num_encoder_layers = num_encoder_layers

        # 可训练权重向量
        self.weights = nn.Parameter(torch.ones(num_encoder_layers))  # 初始化为全1

    def forward(self, x, src_clip, src_res, src_mask, tgt_mask, label_emb):

        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))  # 用于消融

        # 2. 分别与每个编码器层进行交叉注意力
        results = []
        for i in range(self.num_encoder_layers):
            result = self.sublayer[1 + i](x, lambda x: self.src_attn[i](x, memory_layers[i], memory_layers[i], src_mask))
            results.append(result)

        # 3. 权重加权求和
        weights = F.softmax(self.weights, dim=0)  # 归一化权重
        weighted_output = sum(w * r for w, r in zip(weights, results))

        # 4. 残差连接和前馈网络
        residual_output = self.sublayer[-1](weighted_output, self.feed_forward)  # 残差连接后的结果

        return residual_output, weighted_output  # 返回残差和非残差输出


class Decoder(nn.Module):
    "Generic N layer decoder with masking."

    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x, memory_layers, src_mask, tgt_mask, final=False):
        # return self.decoder(self.tgt_embed(tgt), memory_list, src_mask, tgt_mask, label_emb, final)
        o_list = []
        # 逐层传递数据，每一层负责拼接和处理
        for layer in self.layers:
            x, o = layer(x, memory_layers, src_mask, tgt_mask)
            o_list.append(o)
        feats = x
        return self.norm(self.dropout(feats))


# decoder的上三角掩码
def subsequent_mask(size):
    "Mask out subsequent positions."
    attn_shape = (1, size, size)
    subsequent_mask = np.triu(np.ones(attn_shape), k=1).astype('uint8')
    return torch.from_numpy(subsequent_mask) == 0


def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


class PositionwiseFeedForward(nn.Module):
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




class DecoderOnlyModel(nn.Module):
    def __init__(self, decoder, tgt_embed, generator):
        super(DecoderOnlyModel, self).__init__()
        self.decoder = decoder
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, tgt, tgt_mask):
        emb = self.tgt_embed(tgt)
        dec_output = self.decoder(emb, tgt_mask)
        return self.generator(dec_output)

    def make_decoder_only_model(self, vocab_size, d_model=512, d_ff=2048, N=6, h=8, dropout=0.1):
        attn = MultiHeadedAttention(h, d_model)
        ff = PositionwiseFeedForward(d_model, d_ff, dropout)
        decoder_layer = DecoderLayer(d_model, attn, ff, dropout)
        decoder = DecoderOnlyModel(decoder_layer, N)

        position = PositionwiseFeedForward(d_model, dropout)
        tgt_embed = nn.Sequential(nn.Embedding(vocab_size, d_model), position)
        generator = Generator(d_model, vocab_size)

        model = DecoderOnlyModel(decoder, tgt_embed, generator)

        # 初始化参数
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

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
        # 将融合特征映射到 d_model 大小
        encoded_clip_feats = self.model.src_embed(clip_fea)  # (batch_size, seq_len, d_model)
        encoded_resnet_feats = self.model.src_embed(resnet_fea)
        # encode(self, src_clip, src_res, v_mask=None):

        return encoded_clip_feats, encoded_resnet_feats, label_emb, v_mask


    def core(self, it, memory, label_emb, state, v_mask, final=False):
        """
        推理阶段：逐步生成序列。
        """
        if state is None:
            ys = it.unsqueeze(1)
        else:
            ys = torch.cat([state[0][0], it.unsqueeze(1)], dim=1)
        # print("ys:", ys.shape)
        # 根据目标序列生成掩码
        tgt_mask = subsequent_mask(ys.size(1)).to(memory[0].device)
        tgt_mask = tgt_mask.expand(ys.size(0), tgt_mask.size(1), tgt_mask.size(2))
        # print("tgt_mask:", tgt_mask.shape)
        # print("memory:", len(memory), memory[0].shape)
        # print("label_emb:", label_emb.shape)
        # 解码器生成输出
        out = self.model.decode(memory, v_mask, ys, tgt_mask, label_emb, final)
        # decode(self, memory_list, src_mask, tgt, tgt_mask, final=False):
        # print("out:", out.size())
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