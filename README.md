# GraphECGNet - No OTH Variant (6 classes)

This variant keeps the **same 2-stage Kaggle running logic as v2** (preprocessing once, training many times), but trains on 6 classes:
`NOR, PVC, PAB, LBB, RBB, APC`.

## What changed vs v2

1. `signal2image.py`: dropped `!` and `E` beats (no OTH merge).
2. `edge_transformation.py`: class folders reduced to 6 classes.
3. `Graph_construction.py`: graph labels reduced to 6 classes.
4. `main.py`: class names + reports + confusion matrix set to 6 classes.
5. `main.py`: softer class-weight penalization via `--class_weight_power` (default `0.35`).

## The 2-Stage Kaggle Workflow (same as v2)

### Stage 1: Data Preprocessing (Run Once)

1. **Upload this code** as a Kaggle dataset.
2. **Create Notebook 1** and attach:
   - your code dataset
   - MIT-BIH raw CSV dataset
3. **Run preprocessing:**

```python
# Cell 1: Copy code to writable directory
import shutil, sys
import os

# If Kaggle nested your folder, copy from the inner folder:
source_dir = '/kaggle/input/<your-code-dataset>/GCN70_v3_no_oth'
# If it's not nested, uncomment:
# source_dir = '/kaggle/input/<your-code-dataset>'

# Keep v2 path logic: run from /kaggle/working/GraphECGNet_Kaggle
shutil.copytree(source_dir, '/kaggle/working/GraphECGNet_Kaggle', dirs_exist_ok=True)
sys.path.insert(0, '/kaggle/working/GraphECGNet_Kaggle')
```

```python
# Cell 2: Run the preprocessing pipeline
!python /kaggle/working/GraphECGNet_Kaggle/run_preprocessing.py \
    --data_path /kaggle/input/<your-mitbih-dataset>
```

4. Save `/kaggle/working/GraphData` as a new Kaggle dataset.

### Stage 2: Model Training (Run Many Times)

1. **Create Notebook 2** and attach:
   - your code dataset
   - your preprocessed `GraphData` dataset
2. **Run training:**

```python
# Cell 1: Copy code to writable directory
import shutil, sys
import os

# If Kaggle nested your folder, copy from the inner folder:
source_dir = '/kaggle/input/<your-code-dataset>/GCN70_v3_no_oth'
# If it's not nested, uncomment:
# source_dir = '/kaggle/input/<your-code-dataset>'

shutil.copytree(source_dir, '/kaggle/working/GraphECGNet_Kaggle', dirs_exist_ok=True)
sys.path.insert(0, '/kaggle/working/GraphECGNet_Kaggle')
```

```python
# Cell 2: Run training pipeline
!python /kaggle/working/GraphECGNet_Kaggle/run_training.py \
    --graph_data /kaggle/input/<your-graphdata-dataset>/GraphData \
    --epochs 100 \
    --class_weight_power 0.35 \
    --layer_name AttentiveSAGE
```

## Notes

- `--class_weight_power 0.35` is softer than sqrt weighting (`0.5`).
- Set `--class_weight_power 0.0` to disable class weighting.
