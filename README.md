1. **Environment Setup**
   Set up the environment according to the `environment.yml` file.
2. **Data Preparation**
   Save the dataset images and their corresponding JSON files in the `data` folder. Then, run the scripts `prepro_feats.py`, `prepro_label.py`, and `prepro_ngrmas.py` to generate files such as `rsicd_label.h5` and `rsicd_talk.json`.
3. **Local Feature Extraction**
   - Use `get_clip_feature.py` to extract visual features from ViT-L-14, and employ `split_clip_features` to split the CLIP features.
   - Use `get_resnet_feature.py` to extract visual features from ResNet-101. The weights are sourced from a pre-trained classification task based on ResNet-101.
4. **Training**
   Simply run the `mytrain.py` script. Configuration details can be found in the `opts.py` file.