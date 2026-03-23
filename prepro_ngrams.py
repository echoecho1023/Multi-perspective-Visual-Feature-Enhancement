"""
Preprocess a raw json dataset into hdf5/json files for use in data_loader.lua

Input: json file that has the form
[{ file_path: 'path/img.jpg', captions: ['a caption', ...] }, ...]
example element in this list would look like
{'captions': [u'A man with a red helmet on a small moped on a dirt road. ', u'Man riding a motor bike on a dirt road on the countryside.', u'A man riding on the back of a motorcycle.', u'A dirt path with a young person on a motor bike rests to the foreground of a verdant area with a bridge and a background of cloud-wreathed mountains. ', u'A man in a red shirt and a red hat is on a motorcycle on a hill side.'], 'file_path': u'val2014/COCO_val2014_000000391895.jpg', 'id': 391895}

This script reads this json, does some basic preprocessing on the captions
(e.g. lowercase, etc.), creates a special UNK token, and encodes everything to arrays

Output: a json file and an hdf5 file
The hdf5 file contains several fields:
/images is (N,3,256,256) uint8 array of raw image data in RGB format
/labels is (M,max_length) uint32 array of encoded labels, zero padded
/label_start_ix and /label_end_ix are (N,) uint32 arrays of pointers to the 
  first and last indices (in range 1..M) of labels for each image
/label_length stores the length of the sequence for each of the M sequences

The json file has a dict that contains:
- an 'ix_to_word' field storing the vocab in form {ix:'word'}, where ix is 1-indexed
- an 'images' field that is a list holding auxiliary information for each image, 
  such as in particular the 'split' it was assigned to.
"""

import os
import json
import argparse
from six.moves import cPickle
import misc.utils as utils
from collections import defaultdict
import opts


def precook(s, n=4, out=False):
    """
  Takes a string as input and returns an object that can be given to
  either cook_refs or cook_test. This is optional: cook_refs and cook_test
  can take string arguments as well.
  :param s: string : sentence to be converted into ngrams
  :param n: int    : number of ngrams for which representation is calculated
  :return: term frequency vector for occuring ngrams
  以 ” the cat sat on the mat“ 为例
  运行后会得到：
  {('the',): 2, ('cat',): 1, ('sat',): 1, ('on',): 1, ('mat',): 1,
  ('the', 'cat'): 1, ('cat', 'sat'): 1, ('sat', 'on'): 1, ('on', 'the'): 1, ('the', 'mat'): 1,
  ('the', 'cat', 'sat'): 1, ('cat', 'sat', 'on'): 1, ('sat', 'on', 'the'): 1, ('on', 'the', 'mat'): 1})
  包含从1-grams到n-grams的频率字典
  """
    words = s.split()
    counts = defaultdict(int)
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            ngram = tuple(words[i:i + k])
            counts[ngram] += 1
    return counts




def cook_refs(refs, n=4):  ## lhuang: oracle will call with "average"
    """Takes a list of reference sentences for a single segment
    and returns an object that encapsulates everything that BLEU
    needs to know about them.
    :param refs: list of string : reference sentences for some image
    :param n: int : number of ngrams for which (ngram) representation is calculated
    :return: result (list of dict)

    输入是一个描述句子的列表，对列表内每一个句子都进行precook操作
    refs = [
    "the cat sat on the mat",
    "the cat is on the mat",
    "there is a cat on the mat"]
    输出为
    [
    {
        ('the',): 2, ('cat',): 1, ('sat',): 1, ('on',): 1, ('mat',): 1,
        ('the', 'cat'): 1, ('cat', 'sat'): 1, ('sat', 'on'): 1,
        ('on', 'the'): 1, ('the', 'mat'): 1,
        ('the', 'cat', 'sat'): 1, ('cat', 'sat', 'on'): 1,
        ('sat', 'on', 'the'): 1, ('on', 'the', 'mat'): 1
    },
    {
        ('the',): 2, ('cat',): 1, ('is',): 1, ('on',): 1, ('mat',): 1,
        ('the', 'cat'): 1, ('cat', 'is'): 1, ('is', 'on'): 1,
        ('on', 'the'): 1, ('the', 'mat'): 1,
        ('the', 'cat', 'is'): 1, ('cat', 'is', 'on'): 1,
        ('is', 'on', 'the'): 1, ('on', 'the', 'mat'): 1
    },
    {
        ('there',): 1, ('is',): 1, ('a',): 1, ('cat',): 1, ('on',): 1, ('mat',): 1,
        ('there', 'is'): 1, ('is', 'a'): 1, ('a', 'cat'): 1, ('cat', 'on'): 1,
        ('on', 'the'): 1, ('the', 'mat'): 1,
        ('there', 'is', 'a'): 1, ('is', 'a', 'cat'): 1,
        ('a', 'cat', 'on'): 1, ('cat', 'on', 'the'): 1,
        ('on', 'the', 'mat'): 1
    }
    ]"""
    return [precook(ref, n) for ref in refs]


def create_crefs(refs):
    """

    Parameters
    ----------
    refs:refs是一个列表，这个列表每个元素都是一个包含了五个描述句子的列表
    例如：refs = [
    ["the cat sits on the mat", "a cat is on the mat", "there is a cat on the mat", "the mat is occupied by a cat", "cat on a mat"],
    ["a dog barks at the cat", "the dog is barking", "a barking dog scares the cat", "dog barks loudly", "the dog barks"]
    ]

    Returns：返回每个ref中每个句子的词频
    例如：
    [
    [
        {'the': 1, 'cat': 1, 'sits': 1, ...},  # 第一个ref中第一个句子的n-grams词频
        {'a': 1, 'cat': 1, 'is': 1, ...},      # 第一个ref中第二个句子的n-grams词频
        ...                                   # 其他句子
    ],
    [
        {'a': 1, 'dog': 1, 'barks': 1, ...},  # 第二个ref中第一个句子的n-grams词频
        {'the': 1, 'dog': 1, 'is': 1, ...},   # 第二个ref中第二个句子的n-grams词频
        ...                                   # 其他句子
    ]
    ]

    -------

    """
    crefs = []
    for ref in refs:
        # ref is a list of 5 captions
        crefs.append(cook_refs(ref))
    return crefs


def compute_doc_freq(crefs):
    '''
  Compute term frequency for reference data.
  This will be used to compute idf (inverse document frequency later)
  The term frequency is stored in the object
  :return: None
  生成一个整体的grams词频字典
  '''
    document_frequency = defaultdict(float)
    for refs in crefs:
        # refs, k ref captions of one image
        for ngram in set([ngram for ref in refs for (ngram, count) in ref.items()]):
            document_frequency[ngram] += 1
            # maxcounts[ngram] = max(maxcounts.get(ngram,0), count)
    return document_frequency


def build_dict(imgs, wtoi, params):
    wtoi['<eos>'] = 0

    count_imgs = 0

    refs_words = []
    refs_idxs = []
    for img in imgs:
        if (params['split'] == img['split']) or \
                (params['split'] == 'train' and img['split'] == 'restval') or \
                (params['split'] == 'all'):
            # (params['split'] == 'val' and img['split'] == 'restval') or \
            ref_words = []
            ref_idxs = []
            for sent in img['sentences']:
                tmp_tokens = sent['tokens'] + ['<eos>']
                tmp_tokens = [_ if _ in wtoi else 'UNK' for _ in tmp_tokens]
                ref_words.append(' '.join(tmp_tokens))
                ref_idxs.append(' '.join([str(wtoi[_]) for _ in tmp_tokens]))
            refs_words.append(ref_words)
            refs_idxs.append(ref_idxs)
            count_imgs += 1
    print('total imgs:', count_imgs)

    ngram_words = compute_doc_freq(create_crefs(refs_words))
    ngram_idxs = compute_doc_freq(create_crefs(refs_idxs))
    return ngram_words, ngram_idxs, count_imgs


def main(params):
    imgs = json.load(open(params['input_json'], 'r'))
    itow = json.load(open(params['dict_json'], 'r'))['ix_to_word']
    wtoi = {w: i for i, w in itow.items()}

    imgs = imgs

    ngram_words, ngram_idxs, ref_len = build_dict(imgs['images'], wtoi, params)

    print(cPickle.HIGHEST_PROTOCOL)

    utils.pickle_dump(({'document_frequency': ngram_words, 'ref_len': ref_len}),
                      open(params['output_pkl'] + '-words.p', 'wb+'))
    utils.pickle_dump(({'document_frequency': ngram_idxs, 'ref_len': ref_len}),
                      open(params['output_pkl'] + '-idxs.p', 'wb+'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # input RSICD json
    # parser.add_argument('--input_json', default="data/RSICD/dataset_rsicd.json",
    #                     help='input json file to process into hdf5')
    # parser.add_argument('--dict_json', default='data/RSICD/rsicd_talk.json', help='output json file')
    # parser.add_argument('--output_pkl', default='data/RSICD/rsicd-train-idf', help='output pickle file')

    # # input UCM json
    # parser.add_argument('--input_json', default="data/UCM/ucm_dataset.json",
    #                     help='input json file to process into hdf5')
    # parser.add_argument('--dict_json', default='data/UCM/ucm_talk.json', help='output json file')
    # parser.add_argument('--output_pkl', default='data/UCM/ucm-train-idf', help='output pickle file')

    parser.add_argument('--input_json', default="data/UCM/dataset_ucm_modified.json",
                        help='input json file to process into hdf5')
    parser.add_argument('--dict_json', default='data/UCM/ucm_modified_talk.json', help='output json file')
    parser.add_argument('--output_pkl', default='data/UCM/ucm-modified-train-idf', help='output pickle file')

    # input Sydney json
    # parser.add_argument('--input_json', default="data/Sydney/dataset.json",
    #                     help='input json file to process into hdf5')
    # parser.add_argument('--dict_json', default='data/Sydney/sydney_talk.json', help='output json file')
    # parser.add_argument('--output_pkl', default='data/Sydney/sydney-train-idf', help='output pickle file')

    # parser.add_argument('--input_json', default="data/Sydney/dataset_sydney_modified.json",
    #                     help='input json file to process into hdf5')
    # parser.add_argument('--dict_json', default='data/Sydney/sydney_modified_talk.json', help='output json file')
    # parser.add_argument('--output_pkl', default='data/Sydney/sydney-modified_train-idf', help='output pickle file')

    # parser.add_argument('--input_json', default="data/Sydney/dataset_plus.json",
    #                     help='input json file to process into hdf5')
    # parser.add_argument('--dict_json', default='data/Sydney/sydney_plus_talk.json', help='output json file')
    # parser.add_argument('--output_pkl', default='data/Sydney/sydney-plus_train-idf', help='output pickle file')

    parser.add_argument('--split', default='train', help='test, val, train, all')
    args = parser.parse_args()
    params = vars(args)  # convert to ordinary dict

    main(params)
    # 最后的输出结果，rsicd-train-idf-idxs.p/rsicd-train-idf-words.p分别是所有n-grams词频的idx版本和单词版本

