# Robust graph-based bot detection

**Alexandria National University** · Social Network Computing · Cybersecurity

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssef324/Social-Network-Project/blob/main/Social-project.ipynb)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NetworkX 3.7](https://img.shields.io/badge/NetworkX-3.7-176B87)
![Gephi GEXF](https://img.shields.io/badge/Gephi-GEXF-087F71)

How much does a bot detector depend on the connections it sees and the labels it learns from? We tested logistic regression (LR) and a graph convolutional network (GCN) on a shared-hashtag network, then measured how their predictions changed when we removed edges or introduced incorrect training labels.

> **Key finding**  
> Logistic regression was more stable across both tests. Neither model reliably separated bots from humans on this sample. On clean data, the GCN falsely flagged 147 of 300 human accounts and missed 149 of 300 bots.

[Quick start](#quick-start) · [Notebook guide](#notebook-guide) · [Experiment design](#experiment-design) · [Results](#results) · [Generated files](#generated-files) · [Gephi](#gephi) · [Limitations](#limitations)

## Results at a glance

| Model | Clean F1 | 5% of edges removed | 15% of training labels flipped | After label review |
| :--- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.4842 | 0.4957 | 0.4874 | 0.4795 |
| Graph convolutional network | 0.5050 | 0.4835 | 0.5469 | 0.4850 |

We measure stability by the absolute change in F1 from the clean run. The last column shows what happened when we reviewed a quarter of the training labels after introducing errors. [See the confusion matrices and error analysis](#results).

## Quick start

[Shared Colab notebook](https://colab.research.google.com/drive/1Hj1gQAyGX9Vi6IPEXS9jCzznsSbHxxMC) · [Notebook source](Social-project.ipynb) · [Python script](pipeline.py) · [Pinned dependencies](requirements.txt)

Use an offline copy of [Twitter Bot Detection Dataset by goyaladi](https://www.kaggle.com/datasets/goyaladi/twitter-bot-detection-dataset). Extract **bot_detection_data.csv** from the archive. The pipeline reads User ID, Hashtags and Bot Label. It requires unique account IDs after cleaning and binary labels (1 for bot, 0 for human). Keep the CSV local.

### Google Colab

1. Open the badge above for a fresh copy or use the shared notebook.
2. Select a Python 3.12+ runtime and choose **Runtime → Run all**.
3. Upload the extracted CSV when prompted. If it already exists in the runtime, the notebook reuses it.
4. The final cell downloads **bot-results.zip**. If the browser blocks the download, use the Colab Files panel.

### Local Python

Tested with Python 3.12. Use a virtual environment and the pinned packages for the closest match to the reference run. Colab pins NetworkX and uses its runtime versions for the remaining libraries.

```bash
git clone https://github.com/youssef324/Social-Network-Project.git
cd Social-Network-Project
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Place bot_detection_data.csv in this directory before running.
python pipeline.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Close the graph window if execution pauses there. Each run reuses the results directory and archives everything in it. Keep unrelated files out of that folder.

## Notebook guide

Each code cell has a numbered ASCII header. Run the cells in order because later steps use objects created earlier.

| Cell | Purpose | What to check |
| :--- | :--- | :--- |
| 01 · SETUP | Load dependencies and locate the CSV | The file is available in the runtime |
| 02 · DATA | Validate records and split accounts | 2,400 training and 600 test accounts |
| 03 · GRAPH | Build the graph and create controlled changes | The clean graph and test labels remain intact |
| 04 · METRICS | Extract features and write Gephi files | Graph statistics for both conditions |
| 05 · GCN | Define graph convolution and training | This cell defines a function and produces no scores |
| 06 · TESTS | Fit and evaluate both detectors | 12 rows of results, each covering 600 predictions |
| 07 · REPORT | Plot paired views and assemble the PDF | Confirm team credits before submission |
| 08 · EXPORT | Download the archive | Extract the files before opening them in Gephi |

## Experiment design

### From records to a graph

The source CSV contains 50,000 accounts. After cleaning, we draw a reproducible sample of 3,000 with seed 42. Each node represents one account. We split tags on whitespace, remove hash marks, normalize case and count each tag once per account. Accounts sharing at least one tag receive a single undirected edge. A shared tag does not establish that either account follows the other.

### Features and split

Both models use degree, clustering coefficient, PageRank, core number, mean neighbor degree and Louvain community size. We use a stratified 80/20 split and fit the standardizer on the clean training nodes. The GCN also uses the adjacency matrix.

### Models and evaluation

LR uses scikit-learn with up to 1,000 iterations. The two-layer GCN uses NumPy and SciPy, self-loops, symmetric adjacency normalization, 16 hidden units, ReLU and a sigmoid output. Manual backpropagation uses 100 Adam steps with a 0.01 learning rate.

The experiment is transductive. Features and neighborhoods include the test nodes. Test labels are used for stratification and evaluation only. The models receive no IDs, usernames, text or labels as input features.

- **Structural change** removes 1,495 randomly selected edges from a copy. Recompute features and adjacency, reuse the original scaler and models, and score the same test accounts.
- **Label noise** flips 360 training labels (15%) and refits both models on the original graph. Test labels stay unchanged.
- **Trusted review** restores the original labels of 600 randomly selected training accounts (25%). This corrected 87 errors. Review does nothing to clean labels, so the clean and structural rows are identical with review enabled.

## Results

### Classification performance

Reference run with seed 42. The positive class is bot. Confusion matrices use rows for actual classes and columns for predictions, ordered human then bot.

| Model | Condition | Precision | Recall | F1 | TN | FP | FN | TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | Clean | 0.4818 | 0.4867 | 0.4842 | 143 | 157 | 154 | 146 |
| LR | Edges removed | 0.5125 | 0.4800 | 0.4957 | 163 | 137 | 156 | 144 |
| LR | Label noise | 0.4915 | 0.4833 | 0.4874 | 150 | 150 | 155 | 145 |
| LR | Noise + review | 0.4930 | 0.4667 | 0.4795 | 156 | 144 | 160 | 140 |
| GCN | Clean | 0.5067 | 0.5033 | 0.5050 | 153 | 147 | 149 | 151 |
| GCN | Edges removed | 0.5055 | 0.4633 | 0.4835 | 164 | 136 | 161 | 139 |
| GCN | Label noise | 0.5147 | 0.5833 | 0.5469 | 135 | 165 | 125 | 175 |
| GCN | Noise + review | 0.4834 | 0.4867 | 0.4850 | 144 | 156 | 154 | 146 |

**Why did noisy GCN training score higher?** It caught 24 more bots but incorrectly flagged 18 more humans than the clean model. The recall gain raised F1 on this split. The audit reduced false positives for both models while increasing missed bots. Neither model improved its noisy-run F1 after review.

### Network structure

| Graph | Edges | Isolates | Components | Largest component | Mean clustering | Louvain groups | Modularity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 29,903 | 452 | 453 | 2,548 | 0.3913 | 476 | 0.3523 |
| Changed | 28,408 | 452 | 453 | 2,548 | 0.3720 | 474 | 0.3571 |

## Generated files

Both entry points generate the following files under **results/** and bundle them into **bot-results.zip**.

| File | Contents |
| --- | --- |
| clean.gexf, changed.gexf | Undirected networks with sample indices, community IDs and degrees |
| graph.csv | Network statistics including density and modularity |
| comparison.csv | All 12 model, condition and audit combinations with full-precision metrics |
| views.png | Same 350 accounts from the largest original component in a fixed layout |
| report.pdf | Methods, comparison table, interpretation and paired views |

## Gephi

1. Import each GEXF into a separate workspace as an undirected graph.
2. Color nodes by **Appearance → Nodes → Partition → community**. Size them by **Ranking → degree_count**.
3. Run ForceAtlas2, stop when the layout stabilizes, and export each view through Preview.
4. Community IDs are assigned independently. Matching colors may describe different groups. Use the fixed Python layout in views.png for direct positional comparison.

## Limitations

Common tags connect unrelated people. The 452 isolates have no neighbor evidence. Random edge loss represents one type of disruption. Trusted review assumes perfect access to clean labels. One sample and seed cannot establish general robustness. A bot label alone says nothing about malicious intent.

The pipeline checks ID uniqueness, binary classes, edge counts, test-label integrity and confusion totals. Two local runs reproduced the reference metrics. To extend the study, repeat across seeds and report uncertainty.

### Submission checklist

- [x] Reproduce the metrics and export both graphs.
- [x] Generate the paired NetworkX views and PDF report.
- [ ] Export the two native Gephi views.
- [ ] Enter the six members’ verified contributions in `credits` and regenerate the PDF.
