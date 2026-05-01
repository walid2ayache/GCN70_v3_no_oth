import os
import sys
import argparse

parser = argparse.ArgumentParser(description='GraphECGNet Full Pipeline')
parser.add_argument('--data_path', type=str, required=True)
parser.add_argument('--code_dir', type=str, default='/kaggle/working/GraphECGNet_Kaggle')
parser.add_argument('--work_dir', type=str, default='/kaggle/working')
args = parser.parse_args()

CODE_DIR = args.code_dir
WORK_DIR = args.work_dir
DATA_PATH = args.data_path


def step0_setup():
    print("=" * 60)
    print("STEP 0: Installing dependencies")
    print("=" * 60)
    os.system('pip install torch_geometric wfdb')
    sys.path.insert(0, CODE_DIR)
    import torch
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")


def step1_signal_to_image():
    cmd = f'python {CODE_DIR}/signal2image.py --data_path "{DATA_PATH}" --output_path {WORK_DIR}/ECG_images/'
    os.system(cmd)


def step2_edge_transformation():
    cmd1 = f'python {CODE_DIR}/edge_transformation.py --source_base {WORK_DIR}/ECG_images/train --dest_base {WORK_DIR}/ECG_edges/train'
    os.system(cmd1)
    cmd2 = f'python {CODE_DIR}/edge_transformation.py --source_base {WORK_DIR}/ECG_images/validation --dest_base {WORK_DIR}/ECG_edges/validation'
    os.system(cmd2)


def step3_graph_construction():
    cmd1 = f'python {CODE_DIR}/Graph_construction.py --edge_base {WORK_DIR}/ECG_edges/train --output_base {WORK_DIR}/GraphData --dataset_name Trainset_Prewitt_v2_64'
    os.system(cmd1)
    cmd2 = f'python {CODE_DIR}/Graph_construction.py --edge_base {WORK_DIR}/ECG_edges/validation --output_base {WORK_DIR}/GraphData --dataset_name Testset_Prewitt_v2_64'
    os.system(cmd2)


def step4_train_model():
    cmd = f'python {CODE_DIR}/main.py --root {WORK_DIR}/GraphData/ --output_dir {WORK_DIR}/'
    os.system(cmd)


if __name__ == '__main__':
    step0_setup()
    step1_signal_to_image()
    step2_edge_transformation()
    step3_graph_construction()
    step4_train_model()
    print("\nPIPELINE COMPLETE!")
