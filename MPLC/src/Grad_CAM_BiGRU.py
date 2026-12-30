import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K
from tensorflow.keras.backend import expand_dims
import keras
from tqdm import tqdm


def fasta2dict(fasta_name):
    fa_dict = {}
    keys = []
    with open(fasta_name) as fa:
        for line in fa:
            line = line.rstrip('\n')
            if not line:
                continue
            if line.startswith('>'):
                seq_name = line[1:]
                fa_dict[seq_name] = ''
                keys.append(seq_name)
            else:
                fa_dict[keys[-1]] += line
    return fa_dict


def normalize_name(raw):
    head = raw.strip().split()[0]
    if head.startswith('s') and '|' in head:
        return head.split('|')[1]
    return head


def iter_feature_table(path):
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            parts = line.split('\t')
            name = normalize_name(parts[0])
            feat = np.array([list(map(float, parts[1:]))], dtype=np.float32)
            yield name, feat


def count_feature_rows(path):
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def build_gradcam_function(model, layer_name):
    target_layer = model.get_layer(layer_name)
    layer_output = target_layer.output

    model_output = model.output
    if isinstance(model_output, (list, tuple)):
        model_output = model_output[0]

    pred_index = tf.argmax(model_output[0])
    class_score = tf.gather(model_output[0], pred_index)

    grads = K.gradients(class_score, layer_output)[0]
    pooled_grads = K.mean(grads, axis=(0, 1))

    return K.function([model.input], [pooled_grads, layer_output[0]])


def compute_heatmap(iterate, X):
    pooled_grads_val, conv_out_val = iterate([X])
    weighted = conv_out_val * pooled_grads_val
    heatmap = np.mean(weighted, axis=-1)
    return np.squeeze(heatmap)


def normalize_heatmap(hm):
    hm = np.maximum(hm, 0.0)
    return hm / (hm.max() + 1e-10)


def write_results(fa_dict, heatmaps, res_path):
    os.makedirs(res_path, exist_ok=True)
    for key, seq in fa_dict.items():
        name = normalize_name(key)
        if name not in heatmaps:
            continue
        hm = normalize_heatmap(heatmaps[name])
        n = len(hm)
        out_path = os.path.join(res_path, name + ".csv")
        with open(out_path, "w") as f:
            f.write("No.,residue,weight\n")
            for i, aa in enumerate(seq):
                w = float(hm[i]) if i < n else 0.0
                f.write(f"{i+1},{aa},{w}\n")


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM-BiGRU Algorithm")
    parser.add_argument("-iX", "--input_X", required=True, type=str)
    parser.add_argument("-m", "--model_path", required=True, type=str)
    parser.add_argument("-s", "--ss8_file", required=True, type=str)
    parser.add_argument("-r", "--res_path", required=True, type=str)
    parser.add_argument("-l", "--layer", default="bidirectional_1", type=str)
    args = parser.parse_args()

    model = load_model(
        args.model_path,
        custom_objects={
            'keras.backend': keras.backend,
            'expand_dims': expand_dims
        },
    )

    iterate = build_gradcam_function(model, args.layer)
    fa_dict = fasta2dict(args.ss8_file)

    total = count_feature_rows(args.input_X)

    heatmaps = {}
    total_samples = 0
    for name, X in tqdm(
        iter_feature_table(args.input_X),
        total=total,
        desc="Computing Grad-CAM-BiGRU heatmaps",
        unit="sample",
        dynamic_ncols=True,
    ):
        total_samples += 1
        hm = compute_heatmap(iterate, X)
        heatmaps.setdefault(name, []).append(hm)

    if total_samples == 0:
        raise ValueError("No samples found in input_X")

    for name in list(heatmaps.keys()):
        heatmaps[name] = np.mean(heatmaps[name], axis=0)

    fa_names = {normalize_name(k) for k in fa_dict}
    feat_names = set(heatmaps.keys())
    only_fa = fa_names - feat_names
    only_feat = feat_names - fa_names
    print(f"FASTA: {len(fa_names)}, Feature: {len(feat_names)}")
    if only_fa:
        print(f"[WARN] only in FASTA ({len(only_fa)}): {sorted(only_fa)[:10]}")
    if only_feat:
        print(f"[WARN] only in Feature ({len(only_feat)}): {sorted(only_feat)[:10]}")

    write_results(fa_dict, heatmaps, args.res_path)


if __name__ == '__main__':
    main()
