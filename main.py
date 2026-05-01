import time
import random
import numpy as np
import argparse
import os
import os.path as osp
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.profile import get_model_size, get_data_size, count_parameters

from models import *
from utils import *
from dataloader import GraphDataset


parser = argparse.ArgumentParser(description='PYG version of ECG Classification using GNN (6 classes)')

parser.add_argument('--root', type=str, default='/kaggle/working/GraphData/', metavar='DIR')
parser.add_argument('--training_dataset_name', type=str, default='Trainset_Prewitt_v2_64')
parser.add_argument('--testing_dataset_name', type=str, default='Testset_Prewitt_v2_64')
parser.add_argument('--output_dir', type=str, default='/kaggle/working/')

parser.add_argument('--cuda', action='store_true', default=True)
parser.add_argument('--seed', type=int, default=42, metavar='S')
parser.add_argument('--num_workers', type=int, default=2)

parser.add_argument('-b', '--batch_size', type=int, default=512, metavar='B')
parser.add_argument('--step_size', type=int, default=20, metavar='SS')
parser.add_argument('--lr', type=float, default=0.001, metavar='LR')
parser.add_argument('--weight_decay', type=float, default=2e-5)
parser.add_argument('--class_weight_power', type=float, default=0.35,
                    help='soft class-weight exponent (0=no weighting, 0.5=sqrt)')
parser.add_argument('-e', '--epochs', type=int, default=100, metavar='N')

parser.add_argument('--layer_name', type=str, default='AttentiveSAGE')
parser.add_argument('--c_hidden', type=int, default=64)
parser.add_argument('--num_layers', type=int, default=3)
parser.add_argument('--dp_rate_linear', type=float, default=0.5)
parser.add_argument('--dp_rate', type=float, default=0.3)

try:
    get_ipython()
    args = parser.parse_args(args=[])
    print("Running in Jupyter mode (using default args)")
except NameError:
    args = parser.parse_args()
    print("Running in CLI mode")

if torch.cuda.is_available():
    if not args.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")
    else:
        device_id = torch.cuda.current_device()
        print("***** USE DEVICE *****", device_id, torch.cuda.get_device_name(device_id))
device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
print("==== DEVICE ====", device)

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

os.makedirs(osp.join(args.output_dir, "weights"), exist_ok=True)
os.makedirs(osp.join(args.output_dir, "results"), exist_ok=True)

training_dataset = GraphDataset(root=args.root, name=args.training_dataset_name, use_node_attr=True)
testing_dataset = GraphDataset(root=args.root, name=args.testing_dataset_name, use_node_attr=True)

CLASS_NAMES = ['NOR', 'PVC', 'PAB', 'LBB', 'RBB', 'APC']

print('############## INFORMATION OF TRAINING DATA ##################')
print(f'Training Dataset name: {training_dataset}:')
print(f'Number of graphs:   {len(training_dataset)}')
print(f'Number of features: {training_dataset.num_features}')
print(f'Number of classes:  {training_dataset.num_classes}  (expected 6)')

training_data = training_dataset[0]
print(training_data)
print(f'Number of nodes:  {training_data.num_nodes}')
print(f'Number of edges:  {training_data.num_edges}')
print(f'Avg node degree:  {training_data.num_edges / training_data.num_nodes:.2f}')
print(f'Isolated nodes:   {training_data.has_isolated_nodes()}')
print(f'Self-loops:       {training_data.has_self_loops()}')
print(f'Is undirected:    {training_data.is_undirected()}')

print('############## INFORMATION OF TESTING DATA ##################')
print(f'Testing Dataset name: {testing_dataset}:')
print(f'Number of graphs:   {len(testing_dataset)}')
print(f'Number of features: {testing_dataset.num_features}')
print(f'Number of classes:  {testing_dataset.num_classes}')

testing_data = testing_dataset[0]
print(testing_data)
print(f'Number of nodes:  {testing_data.num_nodes}')
print(f'Number of edges:  {testing_data.num_edges}')
print(f'Avg node degree:  {testing_data.num_edges / testing_data.num_nodes:.2f}')

y_all = training_dataset.data.y.cpu().numpy()
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=args.seed)
try:
    train_idx, val_idx = next(splitter.split(np.zeros(len(y_all)), y_all))
    train_dataset = training_dataset[torch.from_numpy(train_idx)]
    val_dataset = training_dataset[torch.from_numpy(val_idx)]
except ValueError:
    # Fallback when a class has too few samples for stratification
    training_dataset = training_dataset.shuffle()
    split_idx = int(len(training_dataset) * 0.1)
    train_dataset = training_dataset[split_idx:]
    val_dataset = training_dataset[:split_idx]
test_dataset = testing_dataset

print(f'Number of training graphs: {len(train_dataset)}')
print(f'Number of val graphs:      {len(val_dataset)}')
print(f'Number of test graphs:     {len(test_dataset)}')

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

for step, data in enumerate(train_loader):
    print(f'Step {step + 1}: {data.num_graphs} graphs in batch')
    print(data)
    print()
    break

model = GraphGNNModel(
    c_in=training_dataset.num_node_features,
    c_out=training_dataset.num_classes,
    layer_name=args.layer_name,
    c_hidden=args.c_hidden,
    num_layers=args.num_layers,
    dp_rate_linear=args.dp_rate_linear,
    dp_rate=args.dp_rate
).to(device)

print('Model size:       ', get_model_size(model))
print('Model parameters: ', count_parameters(model))
print(model)
print('Data size:        ', get_data_size(data))

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

y_train = training_dataset.data.y
num_classes = training_dataset.num_classes
class_counts = torch.bincount(y_train, minlength=num_classes)
total_samples = len(y_train)

class_weights = (total_samples / (num_classes * class_counts.float())).pow(args.class_weight_power)
class_weights[class_counts == 0] = 1.0
class_weights = class_weights.to(device)

print(f"Class counts:  {class_counts.tolist()}")
print(f"Class weights (power={args.class_weight_power}): {class_weights.cpu().numpy()}")
criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=0.1)


def train():
    model.train()
    for data in tqdm(train_loader, desc=(f'Training epoch: {epoch:04d}')):
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


@torch.no_grad()
def test(loader, desc_name="Validation"):
    model.eval()
    correct = 0
    y_pred = []
    y_true = []
    running_loss = 0
    for data in tqdm(loader, desc=(f'{desc_name} epoch: {epoch:04d}')):
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        loss = criterion(out, data.y)
        pred = out.argmax(dim=1)
        correct += int((pred == data.y).sum())
        y_true.extend(data.y.cpu().numpy())
        y_pred.extend(np.squeeze(pred.cpu().numpy().T))
        running_loss += loss.item()
    val_loss = running_loss / len(loader)

    labels = list(range(training_dataset.num_classes))
    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=CLASS_NAMES[:training_dataset.num_classes],
        digits=4, zero_division=0
    )
    print(report)
    return correct / len(loader.dataset), val_loss


start = time.time()
best_val_acc = 0.0
train_accs, val_accs, train_losses, val_losses = [], [], [], []

for epoch in range(1, args.epochs):
    train()
    train_acc, train_loss = test(train_loader, desc_name="Training Eval")
    val_acc, val_loss = test(val_loader, desc_name="Validation Eval")
    scheduler.step()

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        save_weight_path = osp.join(args.output_dir, "weights",
                                    f"Graph_{args.layer_name}_{args.training_dataset_name}_best.pth")
        print(f'New best model saved (val_acc={best_val_acc:.4f}): {save_weight_path}')
        torch.save(model.state_dict(), save_weight_path)

    if epoch % 10 == 0:
        print(f'Epoch {epoch:03d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}')

    train_accs.append(train_acc)
    val_accs.append(val_acc)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

fig, ax = plt.subplots()
ax.plot(train_accs, c="steelblue", label="Train accuracy")
ax.plot(val_accs, c="orangered", label="Val accuracy")
ax.plot(train_losses, c="black", label="Train loss")
ax.plot(val_losses, c="green", label="Val loss")
ax.grid()
ax.legend(loc='best')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy / Loss')
ax.set_title("Training evolution")
plt.savefig(osp.join(args.output_dir, "results",
                     f"Evolution_training_{args.layer_name}_{args.training_dataset_name}.png"))

end = time.time()
print(f"Total training time (min): {(end - start) / 60:.2f}")
print("****End training process here******")


@torch.no_grad()
def inference(loader):
    model.eval()
    correct = 0
    y_pred = []
    y_true = []
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        pred = out.argmax(dim=1)
        correct += int((pred == data.y).sum())
        y_true.extend(data.y.cpu().numpy())
        y_pred.extend(np.squeeze(pred.cpu().numpy().T))

    labels = list(range(training_dataset.num_classes))
    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=CLASS_NAMES[:training_dataset.num_classes],
        digits=4, zero_division=0
    )
    print(report)

    display_labels = CLASS_NAMES[:training_dataset.num_classes]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plot_cm(cm=cm, display_labels=display_labels)
    return correct / len(loader.dataset)


print("******Start inference on test set*****")
start_2 = time.time()
inference(test_loader)
end_2 = time.time()
print(f"Total inference time (min): {(end_2 - start_2) / 60:.2f}")
