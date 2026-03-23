import numpy as np
import os


"""读取npz文件"""
def load_single_npz(npz_file_path):
    # 加载 .npz 文件
    data = np.load(npz_file_path)

    print(f"Loaded {npz_file_path}:")
    # 输出所有数组的键
    print("Keys:", data.files)

    # 访问第一个数组并输出其形状和数据类型
    if len(data.files) > 0:
        first_key = data.files[0]  # 获取第一个数组的键
        array = data[first_key]  # 获取对应的数组
        print(f"Key: '{first_key}'")
        print(f"Array shape: {array.shape}")
        print(f"Array dtype: {array.dtype}")
        # print(f"Array contents: {array}")  # 可选：打印数组内容
        # second_key = data.files[1]  # 获取第一个数组的键
        # array_2 = data[second_key]  # 获取对应的数组
        # print(f"Key: '{second_key}'")
        # print(f"Array shape: {array_2.shape}")
        # print(f"Array dtype: {array_2.dtype}")
        # print(f"Array contents: {array_2}")  # 可选：打印数组内容


# 示例用法
# load_single_npz('G:/my_work/mycode/compare_test/features/UCM_feature/CLIP_feature/both_features/0.npz')  # 替换为你的文件路径
# load_single_npz('G:/my_work/mycode/compare_test/features/CLIP_feature/g_features/0.npz')  # 替换为你的文件路径


def load_single_npy(npy_file_path):
    # 加载 .npy 文件
    array = np.load(npy_file_path)

    print(f"Loaded {npy_file_path}:")
    # 输出数组的形状和数据类型
    print(f"Array shape: {array.shape}")
    print(f"Array dtype: {array.dtype}")
    # print(f"Array contents: {array}")  # 可选：打印数组内容


# 示例使用
# load_single_npy('G:/my_work/mycode/compare_test/features/ResNet_feature/att_feature/0.npy')
# load_single_npy('G:/my_work/mycode/compare_test/features/ResNet_feature/fc_feature/0.npy')


"""划分clip特征"""

def split_and_save_npz(npz_dir, features_output_dir, g_features_output_dir):
    # 创建输出目录
    os.makedirs(features_output_dir, exist_ok=True)
    os.makedirs(g_features_output_dir, exist_ok=True)

    # 遍历目录中的所有 .npz 文件
    for filename in os.listdir(npz_dir):
        if filename.endswith('.npz'):
            npz_path = os.path.join(npz_dir, filename)
            # 加载 .npz 文件
            data = np.load(npz_path)

            # 提取 features 和 g_features
            if 'features' in data.files and 'g_feature' in data.files:
                # features = data.get()['features']
                features = data['features']
                g_features = data['g_feature']

                # 保存 features
                features_output_path = os.path.join(features_output_dir,
                                                    f"{os.path.splitext(filename)[0]}.npz")
                np.savez(features_output_path, features=features)
                print(f"Saved features to: {features_output_path}")

                # 保存 g_features
                g_features_output_path = os.path.join(g_features_output_dir,
                                                      f"{os.path.splitext(filename)[0]}.npz")
                np.savez(g_features_output_path, g_feature=g_features)
                print(f"Saved g_features to: {g_features_output_path}")
            else:
                print(f"Warning: {filename} does not contain 'features' or 'g_feature'.")


# 示例用法
dataset_name = "Sydney"

if dataset_name == "RSICD":
    split_and_save_npz(
        npz_dir='G:/my_work/mycode/compare_test/features/both_feature',
        features_output_dir='G:/my_work/mycode/compare_test/features/RSICD_feature/CLIP_feature_14L/features',
        g_features_output_dir='G:/my_work/mycode/compare_test/features/RSICD_feature/CLIP_feature_14L/g_features'
    )
elif dataset_name == "UCM":
    split_and_save_npz(
        npz_dir='G:/my_work/mycode/compare_test/features/both_feature',
        features_output_dir='G:/my_work/mycode/compare_test/features/UCM_feature/CLIP_feature_14L/features',
        g_features_output_dir='G:/my_work/mycode/compare_test/features/UCM_feature/CLIP_feature_14L/g_features'
    )
elif dataset_name == "Sydney":
    split_and_save_npz(
        npz_dir='G:/my_work/mycode/compare_test/features/Sydney_plus/CLIP_feature/both_features',
        features_output_dir='G:/my_work/mycode/compare_test/features/Sydney_plus/CLIP_feature/features',
        g_features_output_dir='G:/my_work/mycode/compare_test/features/Sydney_plus/CLIP_feature/g_features'
    )
