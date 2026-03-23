from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import json
import argparse
import numpy as np
import torch
import mycode.compare_test.CLIP.visual_extractor as visual_extractor
import CLIP.clip as clip
from tqdm import tqdm


def load_dataset(json_file_path, images_root_dir):
    """读取JSON文件并返回图像路径和对应的输出路径"""
    with open(json_file_path, 'r') as f:
        dataset = json.load(f)

    src_list = []
    dst_list = []

    for image_info in dataset['images']:
        file_path = image_info['file_path']  # 从JSON中提取file_path
        img_path = os.path.join(images_root_dir, file_path)

        if not os.path.isfile(img_path):
            print(f"Warning: Image {img_path} does not exist.")
            continue

        src_list.append(img_path)

        img_id = image_info['id']  # 从JSON中提取id
        dst_path = os.path.join(params['output_dir'], f"{img_id}.npz")  # 使用id命名
        dst_list.append(dst_path)

    return src_list, dst_list


def main(params):
    # 创建保存特征的目录
    os.makedirs(params['output_dir'], exist_ok=True)

    # 载入数据集
    src_list, dst_list = load_dataset(params['input_json'], params['images_root'])

    # Extract
    worker = visual_extractor.create(args.ve_name, args, src_list, dst_list)
    worker.extract()

    print(f'特征已保存至 {params["output_dir"]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Input JSON
    parser.add_argument('--ve_name', type=str, default='ViT-B/16',
                        choices=['RN101', 'ViT-B/32', 'ViT-B/16', 'RN101_448', 'ViT-B/32_448'])
    parser.add_argument('--model_type_or_path', default="ViT-B/16", type=str,
                        help='model type from original CLIP or model path offline')
    parser.add_argument('--debug', action='store_true')

    dataset_name = "Sydney"

    if dataset_name == "RSICD":
        # RSICD
        parser.add_argument('--input_json', default='G:/my_work/mycode/data/RSICD/rsicd_talk.json',
                            help='input json file to process')
        parser.add_argument('--output_dir', default='G:/my_work/mycode/compare_test/feature/CLIP_feature',
                            help='output directory for local features')
        parser.add_argument('--images_root', default='G:/my_work/mycode/data/RSICD/RSICD_images',
                            help='root location of images')
    elif dataset_name == "UCM":
        # UCM
        parser.add_argument('--input_json', default='G:/my_work/mycode/compare_test/data/UCM/ucm_talk.json',
                            help='input json file to process')
        parser.add_argument('--output_dir', default='G:/my_work/mycode/compare_test/features/UCM_feature/CLIP_feature/both_features',
                            help='output directory for local features')
        parser.add_argument('--images_root', default='G:/my_work/mycode/compare_test/data/UCM/imgs',
                            help='root location of images')
    elif dataset_name == "Sydney":
        # Sydney
        # parser.add_argument('--input_json', default='G:/my_work/mycode/compare_test/data/Sydney/sydney_talk.json',
        #                     help='input json file to process')
        # parser.add_argument('--output_dir', default='G:/my_work/mycode/compare_test/features/Sydney_feature/CLIP_feature/both_features',
        #                     help='output directory for local features')
        # parser.add_argument('--images_root', default='G:/my_work/mycode/compare_test/data/Sydney/imgs',
        #                     help='root location of images')

        parser.add_argument('--input_json', default='G:/my_work/mycode/compare_test/data/Sydney/sydney_plus_talk.json',
                            help='input json file to process')
        parser.add_argument('--output_dir', default='G:/my_work/mycode/compare_test/features/Sydney_plus/CLIP_feature/both_features',
                            help='output directory for local features')
        parser.add_argument('--images_root', default='G:/my_work/mycode/compare_test/data/Sydney/new_imgs',
                            help='root location of images')

    args = parser.parse_args()
    params = vars(args)  # convert to ordinary dict
    print('Parsed input parameters:')
    print(json.dumps(params, indent=2))

    main(params)
