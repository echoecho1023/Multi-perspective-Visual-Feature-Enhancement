import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from CLIP.clip import clip
# import mycode.compare_test.CLIP.clip as clip  # 确保已安装 CLIP 库
import open_clip
from torchvision import transforms
import torch.nn.init as init



# RSICD
classnames = ['Airport', 'BareLand', 'BaseballField', 'Beach', 'Bridge', 'Center', 'Church', 'Commercial',
              'DenseResidential', 'Desert', 'Farmland', 'Forest', 'Industrial', 'Meadow', 'MediumResidential',
              'Mountain', 'Park', 'Parking', 'playfields', 'Playground', 'Pond', 'Port', 'RailwayStation', 'Resort',
              'River', 'School', 'SparseResidential', 'Square', 'Stadium', 'StorageTanks', 'Viaduct']

# UCM
# classnames = ['agricultural', 'airplane', 'baseballdiamond', 'beach', 'buildings', 'chaparral', 'denseresidential', 'forest',
#               'freeway', 'golfcourse', 'harbor', 'intersection', 'mediumresidential', 'overpass', 'mobilehomepark', 'parkinglot', 'river',
#               'runway', 'sparseresidential', 'storagetanks', 'tenniscourt']

# Sydney
# classnames = ['airport', 'industrial', 'meadow', 'ocean', 'residential', 'river', 'runway']


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)

        out = self.mlp(avg_pool) + self.mlp(max_pool)
        scale = self.sigmoid(out).view(b, c, 1, 1)

        return x * scale + x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = kernel_size // 2

        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)

        cat = torch.cat([avg_pool, max_pool], dim=1)
        scale = self.sigmoid(self.conv(cat))

        return x * scale + x


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        out = self.channel_attention(x)
        out = self.spatial_attention(out)
        return out


# 通道注意力
class SE_Block(nn.Module):
    def __init__(self, ch_in, reduction=16):
        super(SE_Block, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局自适应池化
        self.fc = nn.Sequential(
            nn.Linear(ch_in, ch_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(ch_in // reduction, ch_in, bias=False),
            nn.Sigmoid()
        )
        self.init_weights()

    def init_weights(self):
        # 初始化 fc 层的权重
        for m in self.fc:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        b, c, _, _ = x.size()  # 输入维度是 (batch_size, channels, height, width)
        y = self.avg_pool(x).view(b, c)  # squeeze操作，将输出调整为 (batch_size, channels)
        y = self.fc(y).view(b, c, 1, 1)  # 经过全连接层后重新调整为 (batch_size, channels, 1, 1)
        return x + x * y.expand_as(x)  # 注意力作用于每一个通道上


class CAM(nn.Module):
    def __init__(self, channels, reduction=16):
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size( )
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)  # (B, C)
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)  # (B, C)

        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)

        out = x * attention + x
        return out


class CrossAttention(nn.Module):
    def __init__(self, in_dim1, in_dim2, k_dim, v_dim, num_heads):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.k_dim = k_dim
        self.v_dim = v_dim

        # Q、K、V 的投影层
        self.proj_q1 = nn.Linear(512, k_dim * num_heads, bias=False)  # Q
        self.proj_k2 = nn.Linear(512, k_dim * num_heads, bias=False)  # K
        self.proj_v2 = nn.Linear(512, v_dim * num_heads, bias=False)  # V
        self.proj_o = nn.Linear(v_dim * num_heads, 512)  # 输出映射

    def forward(self, x1, x2, mask=None):
        batch_size, seq_len1, _ = x1.size()
        seq_len2 = x2.size(1)

        q1 = self.proj_q1(x1).view(batch_size, seq_len1, self.num_heads, self.k_dim).permute(0, 2, 1, 3)
        k2 = self.proj_k2(x2).view(batch_size, seq_len2, self.num_heads, self.k_dim).permute(0, 2, 3, 1)
        v2 = self.proj_v2(x2).view(batch_size, seq_len2, self.num_heads, self.v_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(q1, k2) / self.k_dim ** 0.5
        # print(attn.shape)

        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)

        attn = F.softmax(attn, dim=-1)
        output = torch.matmul(attn, v2).permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len1, -1)
        output = self.proj_o(output)

        return output


class SelfAttention(nn.Module):
    def __init__(self, q_dim, k_dim, v_dim):
        super(SelfAttention, self).__init__()
        self.q_dim = q_dim
        self.k_dim = k_dim
        self.v_dim = v_dim

        self.proj_q = nn.Linear(q_dim, k_dim, bias=False)
        self.proj_k = nn.Linear(q_dim, k_dim, bias=False)
        self.proj_v = nn.Linear(q_dim, v_dim, bias=False)
        self.proj_o = nn.Linear(v_dim, 512)  # 输出映射

        self.init_weights()

    def init_weights(self):
        # 初始化 Linear 层的权重
        for m in [self.proj_q, self.proj_k, self.proj_v, self.proj_o]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.size()

        # print("x:", x.shape)
        q = self.proj_q(x).view(batch_size, seq_len, self.q_dim)  # Q
        k = self.proj_k(x).view(batch_size, seq_len, self.k_dim)  # K
        v = self.proj_v(x).view(batch_size, seq_len, self.v_dim)   # V

        # 计算注意力分数 (Q x K^T) / sqrt(d_k)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.q_dim ** 0.5)  # [batch_size, seq_len, seq_len]

        # 处理 mask（如果有）
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)  # [batch_size, seq_len, seq_len]
        attn_output = torch.matmul(attn_weights, v)  # [batch_size, seq_len, v_dim]

        return attn_output, attn_weights

# 特征金字塔
class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels, pool_sizes=(1, 2, 3, 6), out_channels=256):
        super(PyramidPoolingModule, self).__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(output_size=ps),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for ps in pool_sizes
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + len(pool_sizes) * out_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        h, w = x.size(2), x.size(3)
        pyramids = [x]
        for stage in self.stages:
            out = stage(x)
            out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
            pyramids.append(out)
        output = torch.cat(pyramids, dim=1)
        return self.bottleneck(output)


# 空洞卷积
class AtrousConv(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 dilation=2,
                 stride=1,
                 padding=None,
                 use_bn=True,
                 use_relu=True):
        """
        空洞卷积模块

        参数：
        - in_channels: 输入通道
        - out_channels: 输出通道
        - kernel_size: 卷积核大小
        - dilation: 空洞率
        - stride: 步长
        - padding: 填充（如果None自动根据dilation和kernel_size计算）
        - use_bn: 是否使用BatchNorm
        - use_relu: 是否使用ReLU激活
        """
        super(AtrousConv, self).__init__()

        if padding is None:
            # 保证输出尺寸和输入相同的 padding
            padding = dilation * (kernel_size - 1) // 2

        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size=kernel_size,
                              stride=stride,
                              padding=padding,
                              dilation=dilation,
                              bias=not use_bn)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else None
        self.relu = nn.ReLU(inplace=True) if use_relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn:
            x = self.bn(x)
        if self.relu:
            x = self.relu(x)
        return x


import torch
import torch.nn as nn

class AoA_Module(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(AoA_Module, self).__init__()
        # 输入是 query 和 attention 输出拼接后的维度
        self.linear = nn.Linear(2 * input_dim, 2 * hidden_dim)
        self.gate = nn.Sigmoid()

    def forward(self, query, attention):
        """
        :param query: (batch_size, seq_len, dim)
        :param attention: (batch_size, seq_len, dim)
        :return: output after AoA fusion
        """
        # 拼接 query 和 attention（按特征维度拼接）
        combined = torch.cat([query, attention], dim=-1)  # shape: (B, L, 2*dim)

        # 线性层输出划分为两部分：信息和门控
        proj = self.linear(combined)  # shape: (B, L, 2*hidden_dim)
        info, gate = proj.chunk(2, dim=-1)  # 各为 (B, L, hidden_dim)

        # 应用门控控制
        output = gate.sigmoid() * info  # shape: (B, L, hidden_dim)

        return output


class NewFusionModel(nn.Module):
    # def __init__(self, clip_dim, resnet_dim, clip_model_path, weight_path, device):
    def __init__(self, clip_dim, resnet_dim, weight_path, device):
        super(NewFusionModel, self).__init__()
        self.device = device

        self.ppm = PyramidPoolingModule(
            in_channels=512,  # 通常就是 res_output 的 channel，比如 512
            pool_sizes=(1, 2, 3, 6),
            out_channels=128  # 每个尺度输出的通道
        )

        # 通道注意力层，仅应用于 ResNet 特征
        self.se_block = SE_Block(resnet_dim).to(device)  # 使用 SE_Block 作为通道注意力

        # 将特征统一到512维的线性层
        self.linear_clip = nn.Linear(clip_dim, 512)  # 将 CLIP 特征映射到 512 维
        self.linear_resnet = nn.Linear(resnet_dim, 512)  # 将 ResNet 特征映射到 512 维

        # self.self_att = SelfAttention(2048, 2048, 512)
        self.self_att = SelfAttention(1024, 1024, 512)

        '''加载预测类别模型 clip'''
        self.clip_model, _ = clip.load("ViT-B/16", device=self.device)
        self.clip_model.visual.fc = nn.Linear(self.clip_model.visual.output_dim, len(classnames)).to(self.device)
        self.clip_model.load_state_dict(torch.load(weight_path))


        # G 和 I 的线性层
        self.linear_g = nn.Linear(512 + 512, 512)  # G 的线性层
        self.linear_i = nn.Linear(512 + 512, 512)  # I 的线性层

        # 输出归一化和线性层
        self.layer_norm = nn.LayerNorm(1024)  # 512
        self.linear_o = nn.Linear(1024, 512)

        self.init_weight()

    def init_weight(self):
        # 线性层（fc层）的初始化，使用Xavier初始化
        init.xavier_uniform_(self.linear_clip.weight)
        init.xavier_uniform_(self.linear_resnet.weight)
        init.xavier_uniform_(self.linear_g.weight)
        init.xavier_uniform_(self.linear_i.weight)

        # 偏置初始化为0
        init.constant_(self.linear_clip.bias, 0)
        init.constant_(self.linear_resnet.bias, 0)
        init.constant_(self.linear_g.bias, 0)
        init.constant_(self.linear_i.bias, 0)

        if self.layer_norm.weight is not None:
            init.constant_(self.layer_norm.weight, 1.0)  # 默认将LayerNorm的权重初始化为1
        if self.layer_norm.bias is not None:
            init.constant_(self.layer_norm.bias, 0)  # 默认将LayerNorm的偏置初始化为0

    def predict_image(self, g_feature):  # 使用普通CLIP预测标签
        # 图像标签预测
        g_feature = g_feature.to(self.device)
        with torch.no_grad():
            outputs = self.clip_model.visual.fc(g_feature)
            _, predicted_class = torch.max(outputs, -1)
            # print("predicted_class shape:", predicted_class.shape)
        labels = [classnames[idx.item()] for idx in predicted_class]

        # 标签文本特征生成
        text_inputs = clip.tokenize(labels).to(self.device)

        with torch.no_grad():
            label_embeds = self.clip_model.encode_text(text_inputs)
        return labels, label_embeds

    def forward(self, clip_feature, res_feature, clip_g_feature, encoder_mode=None, similar_mode=None, output_mode=None):

        # 第一步，计算通道注意力
        batch_size, num_channels, h, w = res_feature.size()   # (32,14,14,2048)
        res_feature = self.se_block(res_feature)  # torch.Size([32, 2048, 14, 14])

        # 第二步：先把resnet特征从（B，C，H，W）转换为（B，H*W，C）
        res_feature = res_feature.view(batch_size, num_channels, -1).permute(0, 2, 1)  # torch.Size([32, 196, 2048])
        # # print("res_feature:", res_feature.shape)
        # att_feature, _ = self.self_att(res_feature, mask=None)
        # res_feature = self.linear_resnet(res_feature)  # (32, 196, 512)  如果自注意力输出特征维度是512那就不用了

        # 然后使用AoA模块
        concat_feature = torch.concat((res_feature, att_feature), dim=-1)

        G = self.linear_g(concat_feature)
        I = self.linear_i(concat_feature)
        # G = concat_feature
        # I = concat_feature

        G = torch.sigmoid(G)
        # res_output = self.linear_o(self.layer_norm(G * I))

        res_output = self.linear_o(res_feature)
        # res_output = F.adaptive_avg_pool2d(res_output, (1, 1)).view(batch_size, -1)  # [B, C]

        # 第三步，将CLIP的g_feature和global_feature进行交互
        labels, label_embs = self.predict_image(clip_g_feature)
        clip_feature = self.linear_clip(clip_feature)  # (32, 49, 512)

        if encoder_mode == 'label_similar':
            label_embs = label_embs.unsqueeze(1)

            label_embs_expanded = label_embs.expand(-1, clip_feature.size(1), -1)  # (32, 49, 512)
            similarity = F.cosine_similarity(clip_feature, label_embs_expanded, dim=-1)  # (32, 49)

        elif encoder_mode == 'global_similar':
            clip_feature_norm = F.normalize(clip_feature, p=2, dim=-1)  # (B, 49, 512)
            clip_g_feature_norm = F.normalize(clip_g_feature, p=2, dim=-1)  # (B, 1, 512)

            clip_g_feature_t = clip_g_feature_norm.transpose(1, 2)  # (B, 512, 1)
            similarity = torch.bmm(clip_feature_norm, clip_g_feature_t).squeeze(-1)  # (B, 49)

        if similar_mode == 'one':  # 加一除二
            similarity = (similarity + 1) / 2

        elif similar_mode == 'two':  # 对注意力使用softmax，但是相似度都很低，都是接近于0
            """softmax"""
            # similarity = torch.softmax(similarity, dim=-1)
            """max-min归一化"""
            min_val = similarity.min(dim=-1, keepdim=True)[0]
            max_val = similarity.max(dim=-1, keepdim=True)[0]
            similarity = (similarity - min_val) / (max_val - min_val + 1e-6)

        elif similar_mode == 'three':  # 对低注意力区域mask  或者获取top_k个
            """Top-K"""
            k = int(similarity.size(1) * 0.3)
            topk_values, topk_indices = torch.topk(similarity, k=k, dim=-1)
            mask = torch.zeros_like(similarity)
            mask.scatter_(dim=-1, index=topk_indices, src=torch.ones_like(topk_values))
            similarity = similarity * mask

            """mask:先max-min归一化"""
            # min_val = similarity.min(dim=-1, keepdim=True)[0]
            # max_val = similarity.max(dim=-1, keepdim=True)[0]
            # similarity = (similarity - min_val) / (max_val - min_val)
            # # similarity = (similarity - min_val) / (max_val - min_val + 1e-6)
            # threshold = 0.5
            # mask = (similarity > threshold).float()
            # similarity = similarity * mask
            # print('similar')

        elif similar_mode == 'four':  # max-min归一化
            min_val = similarity.min(dim=-1, keepdim=True)[0]
            max_val = similarity.max(dim=-1, keepdim=True)[0]
            similarity = (similarity - min_val) / (max_val - min_val)

        similarity_weight = similarity.unsqueeze(-1)  # (32, 49, 1)

        # 用相似度加权clip_feature
        weighted_clip_feature = clip_feature * similarity_weight  # (32, 49, 512)

        if output_mode == 'only_feature':
            return weighted_clip_feature, res_output
        elif output_mode == 'feature_label':
            return weighted_clip_feature, res_output, label_embs   # label_embs
        elif output_mode == 'feature_label_g':
            return weighted_clip_feature, res_output, label_embs, clip_g_feature


# 示例如何在主程序中使用 AoA 模块
if __name__ == "__main__":
    # 假设的特征形状
    batch_size = 32
    resnet_channels = 2048  # ResNet 特征的通道数
    clip_feature_dim = 768  # CLIP 特征的维度
    height = 14
    width = 14
    clip_seq_length = 49  # CLIP 特征的序列长度
    d_dim = 512  # 768
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 生成假特征
    resnet_features = torch.randn(batch_size, resnet_channels, height, width).to(device)  # ResNet 特征
    clip_features = torch.randn(batch_size, clip_seq_length, clip_feature_dim).to(device)  # CLIP 特征
    g_features = torch.randn(batch_size, 1, d_dim).to(device)

    # 实例化 FusionFeature 模块  G:\my_work\mycode\compare_test\others\best_remote_clip_classifier.pth
    fusion_model = NewFusionModel(clip_dim=clip_feature_dim, resnet_dim=resnet_channels,
                               weight_path='G:/my_work/mycode/compare_test/weight/sydney_off_clip_model.pth', device=device)
    # fusion_model = NewFusionModel(clip_dim=clip_feature_dim, resnet_dim=resnet_channels,
    #                            clip_model_path="G:/my_work/mycode/compare_test/weight/pretrain/RemoteCLIP-ViT-L-14.pt",
    #                            weight_path='G:/my_work/mycode/compare_test/weight/sydney_remote_clip_768to512.pth', device=device)

    fusion_model = fusion_model.to(device)

    # 进行前向传播
    clip_feature, resnet_feature = fusion_model(clip_features, resnet_features, g_features)

    # 输出结果的形状
    print("clip shape:", clip_feature.shape)  # 应该是 (batch_size, clip_seq_length, 512)
    print("resnet shape:", resnet_feature.shape)