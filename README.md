# Robust graph-based bot detection

```text
    ____  ____  ______     o-----o
   / __ )/ __ \/_  __/    / \   / \
  / __  / / / / / /      o---o-o---o
 / /_/ / /_/ / / /        \ /   \ /
/_____/\____/ /_/          o-----o

 GRAPH-BASED BOT DETECTION  |  ANU  /  SNC
```

**Alexandria National University · Social Network Computing · Cybersecurity**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/youssef324/Social-Network-Project/blob/main/Social-project.ipynb)
[Shared notebook](https://colab.research.google.com/drive/1Hj1gQAyGX9Vi6IPEXS9jCzznsSbHxxMC) · [Python pipeline](pipeline.py) · [Dependencies](requirements.txt)

Can a detector still recognize bots when some links disappear or some training labels are wrong? This offline experiment compares logistic regression (LR) with a graph convolutional network (GCN) on the same accounts.

**Main finding.** LR had smaller F1 shifts in both tests. Both models scored close to 0.50 on the clean, balanced test set. Stability alone gives little reason to trust their predictions.

[Run the project](#run-the-project) · [Method](#method) · [Results](#results) · [Outputs](#outputs) · [Gephi](#gephi) · [Limitations](#limitations)

## Run the project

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

## Method

| Stage | Procedure |
| --- | --- |
| 01 · Sample | Inspect missing values, duplicates, ID counts and class balance. Drop exact duplicates and rows missing IDs or labels. Sample 3,000 of 50,000 accounts with seed 42. |
| 02 · Connect | Lowercase via case folding, strip hash marks and split on whitespace. Connect every pair sharing a tag once. Missing tags leave isolated nodes. Edges represent shared interests, never inferred follows. |
| 03 · Measure | Compute degree, clustering, PageRank, core number, average neighbor degree and Louvain community size. Fit the standardizer on clean training nodes only. |
| 04 · Fit | Use a stratified 80/20 split with 2,400 training and 600 test accounts. Both models use the same six features. The GCN also aggregates neighboring features. |
| 05 · Stress test | Compare frozen models after edge removal. Separately retrain with corrupted labels and repeat after a simulated audit. |
| 06 · Report | Export graph statistics, predictions summarized as confusion counts, paired network views and a two-page PDF. |

### Models and evaluation

LR uses scikit-learn with up to 1,000 iterations. The two-layer GCN uses NumPy and SciPy, self-loops, symmetric adjacency normalization, 16 hidden units, ReLU and a sigmoid output. Manual backpropagation uses 100 Adam steps with a 0.01 learning rate.

The experiment is transductive. Features and neighborhoods include the test nodes. Test labels are used for stratification and evaluation only. The models receive no IDs, usernames, text or labels as input features.

- **Structural change** removes 1,495 randomly selected edges from a copy. Recompute features and adjacency, reuse the original scaler and models, and score the same test accounts.
- **Label noise** flips 360 training labels (15%) and refits both models on the original graph. Test labels stay unchanged.
- **Trusted review** restores the original labels of 600 randomly selected training accounts (25%). This corrected 87 errors. Review does nothing to clean labels, so the clean and structural rows are identical with review enabled.

## Results

Reference run with seed 42. The positive class is bot. Confusion matrices use rows for actual classes and columns for predictions, ordered human then bot.

| Model | Condition | Precision | Recall | F1 | TN | FP | FN | TP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | Clean | .4818 | .4867 | .4842 | 143 | 157 | 154 | 146 |
| LR | Edges removed | .5125 | .4800 | .4957 | 163 | 137 | 156 | 144 |
| LR | Label noise | .4915 | .4833 | .4874 | 150 | 150 | 155 | 145 |
| LR | Noise + review | .4930 | .4667 | .4795 | 156 | 144 | 160 | 140 |
| GCN | Clean | .5067 | .5033 | .5050 | 153 | 147 | 149 | 151 |
| GCN | Edges removed | .5055 | .4633 | .4835 | 164 | 136 | 161 | 139 |
| GCN | Label noise | .5147 | .5833 | .5469 | 135 | 165 | 125 | 175 |
| GCN | Noise + review | .4834 | .4867 | .4850 | 144 | 156 | 154 | 146 |

**Why did noisy GCN training score higher?** It caught 24 more bots but incorrectly flagged 18 more humans than the clean model. The recall gain raised F1 on this split. The audit reduced false positives for both models while increasing missed bots. Neither model improved its noisy-run F1 after review.

| Graph | Edges | Isolates | Components | Largest component | Mean clustering | Louvain groups | Modularity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 29,903 | 452 | 453 | 2,548 | .3913 | 476 | .3523 |
| Changed | 28,408 | 452 | 453 | 2,548 | .3720 | 474 | .3571 |

## Outputs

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

**Submission status.** The paired views are generated with NetworkX. Native Gephi exports and verified individual contributions remain pending. Replace the credits variable in the chosen entry point with the six members' confirmed roles before preparing the final PDF.
