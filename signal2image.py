import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import cv2
import os
import numpy as np
import time
import argparse
import pandas as pd
from tqdm import tqdm

parser = argparse.ArgumentParser(description='Convert ECG signals to images (6 classes, no OTH)')
parser.add_argument('--data_path', type=str, required=True)
parser.add_argument('--output_path', type=str, default='/kaggle/working/ECG_images/')

_range_to_ignore = 20
_split_percentage = .70

# OTH removed: ignore rare labels "!" and "E"
labels_json = '{ ".": "NOR", "N": "NOR", "V": "PVC", "/": "PAB", "L": "LBB", "R": "RBB", "A": "APC" }'
labels_to_float = '{ "NOR": "0", "PVC": "1", "PAB": "2", "LBB": "3", "RBB": "4", "APC": "5" }'
original_labels = json.loads(labels_json)
labels = json.loads(labels_to_float)


def parse_annotations(ann_file):
    samples = []
    symbols = []
    with open(ann_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                sample_num = int(parts[1])
                symbol = parts[2]
                samples.append(sample_num)
                symbols.append(symbol)
            except (ValueError, IndexError):
                try:
                    sample_num = int(parts[0])
                    symbol = parts[1]
                    samples.append(sample_num)
                    symbols.append(symbol)
                except (ValueError, IndexError):
                    continue
    return np.array(samples), symbols


def read_csv_signal(csv_file):
    try:
        df = pd.read_csv(csv_file)
        if df.shape[1] >= 2:
            return df.iloc[:, 1].values.astype(float)
    except Exception:
        pass
    try:
        df = pd.read_csv(csv_file, header=None)
        if df.shape[1] >= 2:
            return df.iloc[:, 1].values.astype(float)
    except Exception:
        pass
    return None


def create_images_from_csv(data_dir, output_dir, img_size=(64, 64)):
    os.makedirs(output_dir, exist_ok=True)
    csv_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.csv')])
    if len(csv_files) == 0:
        print("ERROR: No .csv files found in " + data_dir)
        print("Files found:", os.listdir(data_dir)[:20])
        return

    random.shuffle(csv_files)
    split_point = int(len(csv_files) * _split_percentage)
    train_files = set(csv_files[:split_point])

    total_images = 0
    for csv_file in tqdm(csv_files, desc="Processing CSV files"):
        record_num = csv_file.replace('.csv', '')
        ann_file = None
        for ann_name in [f'{record_num}annotations.txt', f'{record_num}_annotations.txt', f'{record_num}.txt', f'{record_num}ann.txt']:
            candidate = os.path.join(data_dir, ann_name)
            if os.path.exists(candidate):
                ann_file = candidate
                break
        if ann_file is None:
            continue

        signal = read_csv_signal(os.path.join(data_dir, csv_file))
        if signal is None:
            continue

        ann_samples, ann_symbols = parse_annotations(ann_file)
        if len(ann_samples) == 0:
            continue

        split = 'train' if csv_file in train_files else 'validation'
        for i in range(1, len(ann_samples) - 1):
            symbol = ann_symbols[i]
            if symbol not in original_labels:
                continue
            label = original_labels[symbol]

            start = ann_samples[i - 1] + _range_to_ignore
            end = ann_samples[i + 1] - _range_to_ignore
            if start >= end or start < 0 or end > len(signal):
                continue

            beat_signal = signal[start:end]
            if len(beat_signal) < 10:
                continue

            class_dir = os.path.join(output_dir, split, label)
            os.makedirs(class_dir, exist_ok=True)

            fig = plt.figure(frameon=False)
            plt.plot(range(len(beat_signal)), beat_signal)
            plt.xticks([]), plt.yticks([])
            for spine in plt.gca().spines.values():
                spine.set_visible(False)

            filename = os.path.join(class_dir, f'{label}_{record_num}_{start}_{end}.png')
            fig.savefig(filename, bbox_inches='tight')

            im_gray = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
            if im_gray is not None:
                im_gray = cv2.resize(im_gray, img_size, interpolation=cv2.INTER_LANCZOS4)
                im_gray = np.invert(im_gray)
                cv2.imwrite(filename, im_gray)
                total_images += 1

            plt.cla()
            plt.clf()
            plt.close('all')

    print(f"\nTotal images generated: {total_images}")
    for split in ['train', 'validation']:
        split_dir = os.path.join(output_dir, split)
        if os.path.exists(split_dir):
            print(f"\n{split.upper()} set:")
            for cls in sorted(os.listdir(split_dir)):
                cls_dir = os.path.join(split_dir, cls)
                if os.path.isdir(cls_dir):
                    count = len(os.listdir(cls_dir))
                    print(f"  {cls}: {count} images")


if __name__ == '__main__':
    args = parser.parse_args()
    data_dir = args.data_path if args.data_path.endswith('/') else args.data_path + '/'
    output_dir = args.output_path if args.output_path.endswith('/') else args.output_path + '/'
    print("Starting signal to image conversion...")
    print(f"Reading from: {data_dir}")
    print(f"Saving to:   {output_dir}")
    print(f"Classes:     {list(set(original_labels.values()))}")
    start = time.time()
    create_images_from_csv(data_dir, output_dir)
    elapsed = (time.time() - start) / 60
    print(f"\nSignal to image conversion complete! Time: {elapsed:.2f} min")
