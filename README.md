# Robust graph-based bot detection
Alexandria National University · Social Network Computing

[Open the project in Colab](https://colab.research.google.com/drive/1Hj1gQAyGX9Vi6IPEXS9jCzznsSbHxxMC) or [open the GitHub notebook](https://colab.research.google.com/github/youssef324/Social-Network-Project/blob/main/Social-project.ipynb). Run all cells and select the offline bot_detection_data.csv when prompted. The source is the [Kaggle Twitter Bot Detection Dataset](https://www.kaggle.com/datasets/goyaladi/twitter-bot-detection-dataset). No account queries or API keys are needed.

## Local run
Place the CSV beside pipeline.py. Use Python 3.12 or later.

```bash
python -m pip install -r requirements.txt
python pipeline.py
```

The run writes results/ and bot-results.zip. Import clean.gexf and changed.gexf separately into Gephi as undirected graphs. Use Appearance → Partition → community, rank size by degree_count and apply ForceAtlas2. Community numbers can change between runs. The PNG and PDF use a fixed NetworkX layout on the same 350 nodes for comparison.

