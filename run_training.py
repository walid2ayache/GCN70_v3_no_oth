import os
import sys
import argparse
import shutil

parser = argparse.ArgumentParser(description='GraphECGNet Model Training')
parser.add_argument('--graph_data', type=str, required=True)
parser.add_argument('--code_dir', type=str, default='/kaggle/working/GraphECGNet_Kaggle')
parser.add_argument('--work_dir', type=str, default='/kaggle/working')
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--batch_size', type=int, default=512)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--weight_decay', type=float, default=2e-5)
parser.add_argument('--step_size', type=int, default=20)
parser.add_argument('--class_weight_power', type=float, default=0.35)
parser.add_argument('--layer_name', type=str, default='AttentiveSAGE')
parser.add_argument('--c_hidden', type=int, default=64)
parser.add_argument('--num_layers', type=int, default=3)
parser.add_argument('--dp_rate', type=float, default=0.3)
parser.add_argument('--dp_rate_linear', type=float, default=0.5)
args = parser.parse_args()

CODE_DIR = args.code_dir
WORK_DIR = args.work_dir
GRAPH_DATA = args.graph_data


def step0_setup():
    print("=" * 60)
    print("STEP 0: Installing dependencies")
    print("=" * 60)
    os.system('pip install torch_geometric')
    sys.path.insert(0, CODE_DIR)
    import torch
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")


def step4_train_model():
    print("\n" + "=" * 60)
    print("PREPARING DATASET")
    print("=" * 60)

    working_graph_data = os.path.join(WORK_DIR, "GraphData")
    print(f"Copying graph dataset from {GRAPH_DATA} to {working_graph_data}...")
    shutil.copytree(GRAPH_DATA, working_graph_data, dirs_exist_ok=True)

    print("\n" + "=" * 60)
    print("TRAINING GNN MODEL")
    print("=" * 60)

    cmd = (
        f'python {CODE_DIR}/main.py'
        f' --root "{working_graph_data}/"'
        f' --output_dir "{WORK_DIR}/"'
        f' --epochs {args.epochs}'
        f' --batch_size {args.batch_size}'
        f' --lr {args.lr}'
        f' --weight_decay {args.weight_decay}'
        f' --step_size {args.step_size}'
        f' --class_weight_power {args.class_weight_power}'
        f' --layer_name {args.layer_name}'
        f' --c_hidden {args.c_hidden}'
        f' --num_layers {args.num_layers}'
        f' --dp_rate {args.dp_rate}'
        f' --dp_rate_linear {args.dp_rate_linear}'
    )
    print(f"Running: {cmd}")
    os.system(cmd)


if __name__ == '__main__':
    step0_setup()
    step4_train_model()
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"Results: {WORK_DIR}/results/")
    print(f"Weights: {WORK_DIR}/weights/")
