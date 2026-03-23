import torch
import torch.nn as nn
import torch.nn.functional as F
from CLIP.clip import clip
# import mycode.compare_test.CLIP.clip as clip  # 确保已安装 CLIP 库
import open_clip
from torchvision import transforms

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

    def forward(self, x):
        b, c, _, _ = x.size()  # 输入维度是 (batch_size, channels, height, width)
        y = self.avg_pool(x).view(b, c)  # squeeze操作，将输出调整为 (batch_size, channels)
        y = self.fc(y).view(b, c, 1, 1)  # 经过全连接层后重新调整为 (batch_size, channels, 1, 1)
        return x + x * y.expand_as(x)  # 注意力作用于每一个通道上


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


class FusionModel(nn.Module):
    # def __init__(self, clip_dim, resnet_dim, clip_model_path, weight_path, device):  # remote clip加载需要两个权重路径
    def __init__(self, clip_dim, resnet_dim, weight_path, device):
        super(FusionModel, self).__init__()
        self.device = device
        # 交叉注意力
        self.cross_attention = CrossAttention(in_dim1=clip_dim, in_dim2=resnet_dim, k_dim=64, v_dim=64, num_heads=8)

        # 通道注意力层，仅应用于 ResNet 特征
        self.se_block = SE_Block(resnet_dim).to(device)  # 使用 SE_Block 作为通道注意力

        # 将特征统一到512维的线性层
        self.linear_clip = nn.Linear(clip_dim, 512)  # 将 CLIP 特征映射到 512 维
        self.linear_resnet = nn.Linear(resnet_dim, 512)  # 将 ResNet 特征映射到 512 维

        # G 和 I 的线性层
        self.linear_g = nn.Linear(512 + 512, 512)  # G 的线性层
        self.linear_i = nn.Linear(512 + 512, 512)  # I 的线性层

        self.layer_norm = nn.LayerNorm(512)  # 归一化层

        '''加载预测类别模型 clip'''
        self.clip_model, _ = clip.load("ViT-B/16", device=self.device)
        self.clip_model.visual.fc = nn.Linear(self.clip_model.visual.output_dim, len(classnames)).to(self.device)
        self.clip_model.load_state_dict(torch.load(weight_path))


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

    def forward(self, clip_feature, resnet_feature, clip_g_feature):

        # 第一步：计算resnet特征通道注意力
        batch_size, num_channels, h, w = resnet_feature.size()
        # print(resnet_feature.size())
        resnet_feature = self.se_block(resnet_feature)  # 应用 SE Block

        # 第二步：先把resnet特征从（B，C，H，W）转换为（B，H*W，C）
        # 将特征统一到512维
        resnet_feature = resnet_feature.view(batch_size, num_channels, -1).permute(0, 2, 1)
        clip_feature = self.linear_clip(clip_feature)  # (32, 49, 512)
        resnet_feature = self.linear_resnet(resnet_feature)  # (32, 196, 512)

        # 交叉注意力
        attn_output = self.cross_attention(clip_feature, resnet_feature, mask=None)

        # 第三步：视觉门
        # 拼接 Q 和交叉注意力输出
        C = torch.cat((clip_feature, attn_output), dim=-1)

        # 计算 G 和 I
        G = self.linear_g(C)  # (B, seq_len1, 512)
        I = self.linear_i(C)  # (B, seq_len1, 512)

        # 应用 Sigmoid 激活
        G = torch.sigmoid(G)  # 对 G 进行激活

        # 计算 G 和 I 的乘积
        output = G * I  # (B, seq_len1, 512)

        # 进行归一化
        output = self.layer_norm(output)  # 归一化处理
        # print("g_feature shape:", clip_g_feature.shape)
        # 标签预测
        labels, label_embs = self.predict_image(clip_g_feature)

        # return output, labels, label_embs, clip_feature
        return output, labels, label_embs


# 示例如何在主程序中使用 AoA 模块
if __name__ == "__main__":
    # 假设的特征形状
    batch_size = 32
    resnet_channels = 2048  # ResNet 特征的通道数
    clip_feature_dim = 768  # CLIP 特征的维度
    height = 14
    width = 14
    clip_seq_length = 49  # CLIP 特征的序列长度
    d_dim = 768
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 生成假特征
    resnet_features = torch.randn(batch_size, resnet_channels, height, width).to(device)  # ResNet 特征
    clip_features = torch.randn(batch_size, clip_seq_length, clip_feature_dim).to(device)  # CLIP 特征
    g_features = torch.randn(batch_size, 1, d_dim).to(device)

    # 实例化 FusionFeature 模块  G:\my_work\mycode\compare_test\others\best_remote_clip_classifier.pth
    # fusion_model = FusionModel(clip_dim=clip_feature_dim, resnet_dim=resnet_channels,
    #                            weight_path='G:/my_work/mycode/compare_test/weight/best_clip_model.pth', device=device)
    fusion_model = FusionModel(clip_dim=clip_feature_dim, resnet_dim=resnet_channels,
                               clip_model_path="G:/my_work/mycode/compare_test/weight/RemoteCLIP-ViT-L-14.pt",
                               weight_path='G:/my_work/mycode/compare_test/others/best_remote_clip_classifier.pth', device=device)

    fusion_model = fusion_model.to(device)

    # 进行前向传播
    output = fusion_model(clip_features, resnet_features, g_features)

    # 输出结果的形状
    # print("Output shape:", output.shape)  # 应该是 (batch_size, clip_seq_length, 512)
