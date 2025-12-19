# Link prediction using a Graph AutoEncoder (GraphSAGE)

## Full Report

[Read the full report (PDF)](DKRBonusReport.pdf)

This code implements **Model M9**, a **Graph AutoEncoder (GAE)** based on **GraphSAGE**, for the task of **temporal link prediction in large semantic knowledge graphs**.

The implementation is adapted to the datasets released in the *Future of AI via AI* project, introduced in:

> *Forecasting the Future of Artificial Intelligence with Machine Learning–based Link Prediction in Knowledge Networks*  
> Mario Krenn et al., Nature Machine Intelligence

The goal of the model is to predict whether **new edges will appear in future graph snapshots**, given only the observed historical graph structure.

---

## Why this model

Graph AutoEncoders are a natural baseline for link prediction on large graphs.  
Unlike simple network metrics (e.g. Common Neighbours or Preferential Attachment), GAEs learn **continuous node representations** that capture higher-order structural patterns.

In this model:
- **GraphSAGE** is used as the encoder to efficiently aggregate neighborhood information,
- node embeddings are learned **from scratch**, since no node features are provided,
- a **dot-product decoder** is used to score candidate edges.

This approach corresponds to **Model M9** in the assignment and serves as a learning-based alternative to heuristic baselines and node2vec-based pipelines.

---

## Model description

- **Encoder:** 2-layer GraphSAGE (PyTorch Geometric)
- **Decoder:** Dot product of node embeddings
- **Loss:** Binary cross-entropy
- **Negative sampling:** Uniform random sampling of non-edges
- **Evaluation metric:** Area Under the ROC Curve (AUC)

The model is trained on a historical graph and evaluated on candidate node pairs representing possible future edges.

---

## Running the model

### Requirements
- Python ≥ 3.9
- PyTorch
- PyTorch Geometric
- NumPy, scikit-learn

---

### Steps

1. Download the datasets from  
   https://github.com/MarioKrenn6240/FutureOfAIviaAI

2. Place the files  'SemanticGraph_delta_{N}cutoff{M}minedge{P}.pkl' in the project root directory.

3. Run the model on a single dataset:
```bash
python all_models/M9_GAE/train_eval.py \
  --data_path SemanticGraph_delta_1_cutoff_0_minedge_1.pkl
```

4. Run the model on all datasets in a directory:
```bash
python run_all.py --data_dir .
```

5. Training progress and AUC scores are printed to stdout and can be redirected to a file:
```bash
python run_all.py --data_dir . > m9_results.txt
```
---

## Results Summary

### AUC for prediction of new edge_weights = 1

| delta | cutoff=0 | cutoff=5 | cutoff=25 |
| ----: | :------: | :------: | :-------: |
|     1 |  0.6115  |  0.5963  |   0.5894  |
|     3 |  0.6449  |  0.6014  |   0.5776  |
|     5 |  0.6616  |  0.5937  |   0.5690  |

### AUC for prediction of new edge_weights = 3

| delta | cutoff=0 | cutoff=5 | cutoff=25 |
| ----: | :------: | :------: | :-------: |
|     1 |  0.6458  |  0.6519  |   0.6226  |
|     3 |  0.6977  |  0.6572  |   0.6258  |
|     5 |  0.7206  |  0.6639  |   0.6342  |

---

## Visualization of Results

The following plots illustrate the relationship between **prediction horizon (`delta`)** and **AUC**, for different historical cutoff values.

### minedge = 1

![M9-GAE AUC vs Delta (minedge=1)](m9_auc_minedge_1.png)

For `minedge=1`, performance generally improves as `delta` increases when no cutoff is applied.
Higher cutoff values remove informative historical edges, leading to reduced performance.

### minedge = 3

![M9-GAE AUC vs Delta (minedge=3)](m9_auc_minedge_3.png)

For `minedge=3`, AUC values are consistently higher across all configurations.
This indicates that predicting **stronger future edges** is an easier and more stable task for the model.

---

## Key Observations

* Higher **minedge** thresholds yield better AUC (cleaner positives).
* Performance generally improves with increasing **delta**.
* Higher **cutoff** values tend to reduce performance due to loss of historical context.
* While competitive, M9 does not explicitly model temporal alignment, unlike stronger baselines (e.g. node2vec + Transformer).


A separate script (`make_table.py`) is provided to parse the logs and generate comparison tables across different values of `delta`, `cutoff`, and `minedge`.

---

## Notes

* To handle large graphs, training edges are optionally subsampled.
* The model does not explicitly model temporal alignment between snapshots.
* Results are therefore expected to be lower than transformer-based node2vec pipelines, but higher than purely heuristic baselines.

---

## Authors

Ekaterina Akimenko\
Innopolis University\
Data & Knowledge Representation



