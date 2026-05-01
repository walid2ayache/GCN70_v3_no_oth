import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import torch
from torch_geometric.loader import DataLoader


def compute_accuracy(model: torch.nn.Module, loader: DataLoader, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    y_preds = []
    y_trues = []
    for data in loader:
        data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        y_preds.append(out.argmax(dim=1))
        y_trues.append(data.y)
    y_pred = torch.cat(y_preds).flatten()
    y_true = torch.cat(y_trues).flatten()
    return torch.sum(y_pred == y_true).item() / len(y_true)


def plot_cm(cm, display_labels=['NOR', 'PVC', 'PAB', 'LBB', 'RBB', 'APC']):
    font = {"size": 20}
    matplotlib.rc("font", **font)
    f, axes = plt.subplots(1, 1, figsize=(10, 10), sharey="row")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(ax=axes, xticks_rotation=45, cmap="Blues", values_format='d')
    disp.ax_.set_xlabel("Predicted label", fontsize=20)
    disp.ax_.set_ylabel("True label", fontsize=20)
    plt.savefig("/kaggle/working/results/confusion_matrix.png", bbox_inches='tight')
    plt.show()


def compute_cm(model, loader_test, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        model.eval()
        test_batch = next(iter(loader_test)).to(device)
        y_pred = model(test_batch.x, test_batch.edge_index, test_batch.batch).argmax(dim=1)
        y_true = test_batch.y
    cm = confusion_matrix(y_true.flatten().cpu(), y_pred.cpu())
    return cm
