# Robust graph-based bot detection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssef324/Social-Network-Project/blob/main/Social-project.ipynb)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NetworkX 3.7](https://img.shields.io/badge/NetworkX-3.7-176B87)
![Gephi GEXF](https://img.shields.io/badge/Gephi-GEXF-087F71)


**Which detector stays closer to its clean F1 when ties or training labels change?** Logistic regression (LR) was more stable than the two-layer graph convolutional network (GCN) in this run. Both clean scores were close to 0.50 on a balanced test set.

[Run](#run) · [Dataset](#dataset) · [Method](#method) · [Task 05](#task-05) · [Results](#results) · [Gephi](#gephi) · [Team](#team)

## Run

[Launch the current GitHub notebook in Colab](https://colab.research.google.com/github/youssef324/Social-Network-Project/blob/main/Social-project.ipynb). Select a Python 3.12 runtime and run all eight cells. Upload the extracted CSV if prompted. The last cell downloads the outputs. Colab uses its bundled scientific libraries and pins NetworkX. Use the local environment for pinned versions.

For [pipeline.py](pipeline.py) or local [Jupyter](Social-project.ipynb), put the CSV beside the script and use Python 3.12.

```bash
git clone https://github.com/youssef324/Social-Network-Project.git
cd Social-Network-Project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python pipeline.py
```

In Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`. For interactive use run `python -m pip install jupyterlab` followed by `jupyter lab Social-project.ipynb`. Close any plot window to finish the script. NumPy and SciPy implement the GCN and sparse matrices. NetworkX handles graphs, pandas handles records, scikit-learn provides LR and evaluation, and Matplotlib generates figures and the PDF.

## Dataset

goyaladi. [Twitter-Bot Detection Dataset](https://www.kaggle.com/datasets/goyaladi/twitter-bot-detection-dataset), Kaggle. Offline file **bot_detection_data.csv**, 50,000 rows × 11 fields. The supplied CSV has no release identifier. Match the exact reference input by SHA-256.

```text
78f8faad3f330921db2c125842520c948a34f50e1473d83eb3c5391c73ec4d7a
```

The full file has 24,982 humans and 25,018 bots. Before sampling, check required fields, remove duplicate rows and reject missing or repeated IDs, missing or invalid labels, non-text tags and insufficient rows. Missing tags (8,341 rows) are allowed. User ID identifies accounts, Hashtags supplies relations and Bot Label is the target (1 means bot). No live account queries are involved.

## Method

| Cells | Operation |
| --- | --- |
| 01–02 | Validate and sample 3,000 accounts with seed 42. Stratify into 2,400 training and 600 test nodes. |
| 03 | Connect each pair sharing a case-folded hashtag once. Test separate copies with 1,495 random deletions or 1,495 unique non-edge additions. Separately flip 360 training labels. |
| 04 | Compute degree, clustering, PageRank, core number, average neighbor degree and Louvain group size. Fit the scaler on clean training nodes only. |
| 05 | Define a GCN with symmetric normalized adjacency, self-loops, 16 hidden units, ReLU and manual backpropagation. Train with 100 Adam steps at 0.01. |
| 06 | Compare LR and GCN before and after review. LR uses the same six features. The GCN also aggregates over two hops. |
| 07–08 | Render fixed-position views of 350 accounts and bundle the report, tables, source digest and five GEXFs. |

This is transductive evaluation. Graph structure includes test nodes. Only training labels enter model fitting and review. Test labels are reserved for stratification and scoring. Shared hashtags indicate overlap and cannot establish follows or malicious intent.

## Task 05

Select 600 training accounts once. For each reviewed account, rebuild its expected neighbors from trusted original hashtag records. Restore missing incident links and remove unsupported ones. Recompute graph features and normalized adjacency after changes. Keep the original scaler and fitted weights fixed for structural evaluation. Restore audited labels from trusted training records and refit both classifiers for the poisoning experiment.

| Scenario | Before review | After review |
| --- | --- | --- |
| Clean | 29,903 edges | No inconsistencies found |
| Removal | 28,408 edges | 552 restored, 28,960 total |
| Addition | 31,398 edges | 512 removed, 30,886 total |
| Poisoning | 360 flipped labels | 87 corrected, 273 remaining |

The clean condition is a control. Review runs even when it makes no edits. Perfect source records and correct manual decisions are optimistic assumptions.

## Results

Each entry is bot F1 on the same 600 accounts. Mean absolute shift averages the absolute difference from each model’s clean F1 over removal, addition and poisoning with equal weight.

| Model | Review | Clean | Removal | Addition | Poisoning | Mean absolute shift |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LR | Before | .4842 | .4957 | .5117 | .4874 | .0140 |
| LR | After | .4842 | .4924 | .4932 | .4795 | .0073 |
| GCN | Before | .5050 | .4835 | .3613 | .5469 | .0690 |
| GCN | After | .5050 | .4724 | .3363 | .4850 | .0738 |

**LR showed smaller shifts both before and after review.** Its average shift nearly halved. The GCN shift grew slightly. F1 fell after review in all six disturbed model–scenario pairs.

- Addition reduced isolates from 452 to 168. New neighbors change normalized aggregation and can mix unrelated accounts. GCN recall fell from .5033 to .2867 before review. This single run cannot isolate the effect of aggregation from changing node features.
- GCN training with noisy labels caught 24 more bots and falsely flagged 18 more humans than clean training. Review reduced false positives from 165 to 156 but increased missed bots from 125 to 154.
- Structural repairs can affect community assignments beyond audited nodes. Partial repair does not guarantee higher F1. Repeat across samples and seeds before generalizing.

## Gephi

Gephi Lite 1.1.2 views of **clean.gexf** and **changed.gexf** use the same original ForceAtlas2 coordinates, original community colors and degree-dependent sizes. The 452 isolates form a display ring. The separate submission archive contains the styled graphs, PNGs and editable workspaces. The script regenerates the raw graphs. Open them in [Gephi Lite](https://lite.gephi.org/v1.1.2/) as undirected graphs. Use community for color and degree_count for size. Group IDs are local to each graph.

The generated **bot-results.zip** contains clean, changed (removal), added, removed_reviewed and added_reviewed graphs. Check **comparison.csv** for all 16 precision, recall, F1 and TN/FP/FN/TP rows, **paired_f1.csv** for signed differences, **robustness.csv** for stability and **graph.csv** for network statistics. It also includes source.txt, views.png and report.pdf.

## Team

| Member | Assigned responsibilities |
| --- | --- |
| Joey | Overview, data preparation, validation and graph construction |
| Afroto | Perturbations, label noise, network metrics and feature extraction |
| Ali | Adjacency normalization, GCN, backpropagation and Adam |
| Omar | Defense, LR, experiment design and evaluation |
| Wesso | Interpretation, visualizations, Gephi, exports and discussion |
