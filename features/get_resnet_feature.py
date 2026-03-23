import os
import json
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
from mycode.compare_test.models.model_ResNet import ResNet101
from mycode.compare_test.models.model_mutilfeature import ResNetPPM
import torch.nn.functional as F

# 定义图像预处理
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""加载预训练的ResNet-101模型"""
# model = models.resnet101(pretrained=False)  # 如果使用标准权重，则设置为True
# model.load_state_dict(torch.load('G:/my_work/mycode/compare_test/weight/resnet101.pth'))

"""这里加载的权重是我修改后的权重，输入通道从128到14*14*1024；根据不同数据集加载权重"""
# UCM
# model = ResNet101(num_classes=21)
# model.load_state_dict(torch.load('G:/my_work/mycode/compare_test/weight/best_ucm_resnet101.pth'))
# Sydney
# model = ResNet101(num_classes=7)
# model.load_state_dict(torch.load('G:/my_work/mycode/compare_test/weight/best_sydney1024plus_resnet101.pth'))
# RSICD
# model = ResNet101(num_classes=31)
# model.load_state_dict(torch.load('G:/my_work/mycode/compare_test/weight/best_rsicd1024_resnet101.pth', weights_only=True))

# model.to(device)
# model.eval()

"""PPM feature"""
model = ResNetPPM(num_classes=7, down_dim=1024).to(device)
model.load_state_dict(torch.load('G:/my_work/mycode/compare_test/weight/sydney1024_PPM.pth', weights_only=True))
model.eval()


# 定义特征提取函数
def extract_features(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
        image = preprocess(image)
        image = image.unsqueeze(0).to(device)

        # with torch.no_grad():
        #     # local_feature = model.layer4(model.layer3(model.layer2(model.layer1(model.relu(model.bn1(model.conv1(image)))))))  # 预训练权重
        #     local_feature = model.layer4(model.layer3(model.layer2(model.layer1(model.maxpool(F.relu(model.bn1(model.conv1(image))))))))  # 分类任务训练权重
        #     global_feature = model.avgpool(local_feature)
        #     global_feature = torch.flatten(global_feature, 1)
        #
        # return local_feature, global_feature

        with torch.no_grad():
            local_feature = model.ppm(model.backbone(image))  # PPM2048

        return local_feature

    except Exception as e:
        print(f"处理 {image_path} 时出错: {e}")
        return None, None

dataset_name = "RSICD"

if dataset_name == "RSICD":
    json_file_path = 'G:/my_work/mycode/data/RSICD/rsicd_talk.json'
    # conv_feature_folder = 'G:/my_work/mycode/compare_test/features/RSICD_feature/ResNet_feature_class/att_feature'
    # fc_feature_folder = 'G:/my_work/mycode/compare_test/features/RSICD_feature/ResNet_feature_class/fc_feature'
    conv_feature_folder = 'G:/my_work/mycode/compare_test/features/RSICD_feature/PPM_feature'
    # fc_feature_folder = 'G:/my_work/mycode/compare_test/features/RSICD_feature/ResNet_feature_2/fc_feature'
    image_path = 'G:/my_work/mycode/data/RSICD/RSICD_images'
elif dataset_name == 'UCM':
    json_file_path = 'G:/my_work/mycode/compare_test/data/UCM/ucm_talk.json'
    # conv_feature_folder = 'G:/my_work/mycode/compare_test/features/UCM_feature/ResNet_feature_class/att_feature'
    # fc_feature_folder = 'G:/my_work/mycode/compare_test/features/UCM_feature/ResNet_feature_class/fc_feature'
    conv_feature_folder = 'G:/my_work/mycode/compare_test/features/UCM_feature/PPM_feature'
    # fc_feature_folder = 'G:/my_work/mycode/compare_test/features/UCM_feature/ResNet_feature_2/fc_feature'
    image_path = 'G:/my_work/mycode/compare_test/data/UCM/imgs'
elif dataset_name == 'Sydney':
    json_file_path = 'G:/my_work/mycode/compare_test/data/Sydney/sydney_talk.json'

    # conv_feature_folder = 'G:/my_work/mycode/compare_test/features/Sydney_plus/ResNet_feature_class'
    conv_feature_folder = 'G:/my_work/mycode/compare_test/features/Sydney_feature/PPM_feature'
    # fc_feature_folder = 'G:/my_work/mycode/compare_test/features/Sydney_feature/ResNet_feature_class/fc_feature'

    # conv_feature_folder = 'G:/my_work/mycode/compare_test/features/Sydney_feature/ResNet_feature_2/att_feature'
    # fc_feature_folder = 'G:/my_work/mycode/compare_test/features/Sydney_feature/ResNet_feature_2/fc_feature'

    image_path = 'G:/my_work/mycode/compare_test/data/Sydney/imgs'
    # image_path = 'G:/my_work/mycode/compare_test/data/Sydney/new_imgs'

os.makedirs(conv_feature_folder, exist_ok=True)
# os.makedirs(fc_feature_folder, exist_ok=True)

with open(json_file_path, 'r') as f:
    data = json.load(f)

# 遍历JSON中的图像信息
for image_info in data['images']:
    file_path = image_info['file_path']
    image_id = image_info['id']

    # 拼接完整的图像路径，假设图像文件存储在相同的目录下
    full_image_path = os.path.join(image_path, file_path)

    # 提取特征
    # local_feature, global_feature = extract_features(full_image_path)
    local_feature = extract_features(full_image_path)

    # if local_feature is not None and global_feature is not None:
    if local_feature is not None:
        # 保存特征，使用ID命名
        np.save(os.path.join(conv_feature_folder, f"{image_id}.npy"), local_feature.cpu().numpy())
        # np.save(os.path.join(fc_feature_folder, f"{image_id}.npy"), global_feature.cpu().numpy())
        print(f"已处理: {file_path} (ID: {image_id})")

print("特征提取完成！")
