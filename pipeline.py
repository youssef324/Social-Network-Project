print(r"""    ____  ____  ______     o-----o
   / __ )/ __ \/_  __/    / \   / \
  / __  / / / / / /      o---o-o---o
 / /_/ / /_/ / / /        \ /   \ /
/_____/\____/ /_/          o-----o

 GRAPH-BASED BOT DETECTION  |  ANU  /  SNC""")

# %% Data quality and reproducible account sample
print("\n[01/06] Data quality and reproducible account sample")
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.sparse import eye, diags
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from matplotlib.backends.backend_pdf import PdfPages

seed = 42
rng = np.random.default_rng(seed)
out = Path('results')
out.mkdir(exist_ok=True)
df = pd.read_csv('bot_detection_data.csv')
print(df.shape, df.isna().sum(), df.duplicated().sum(), df['User ID'].duplicated().sum())
print(df.describe(), df['Bot Label'].value_counts())
df = df.drop_duplicates().dropna(subset=['User ID','Bot Label'])
assert df['User ID'].is_unique and set(df['Bot Label']) == {0,1}
df = df.sample(3000, random_state=seed).reset_index(drop=True)
n = len(df)
y = df['Bot Label'].to_numpy(int)
train, test = train_test_split(np.arange(n), test_size=.2, stratify=y, random_state=seed)
print('Sample counts', np.bincount(y))
# %% Shared tags and structural perturbation
print("\n[02/06] Shared tags and structural perturbation")
groups = {}
for i, tags in enumerate(df.Hashtags.fillna('')):
    for tag in sorted(set(tags.casefold().replace('#','').split())):
        groups.setdefault(tag, []).append(i)
G = nx.Graph()
G.add_nodes_from(range(n))
for members in groups.values():
    G.add_edges_from(combinations(members, 2))
edges = list(G.edges)
budget = round(.05 * len(edges))
H = G.copy()
H.remove_edges_from(edges[i] for i in rng.choice(len(edges), budget, replace=False))
assert G.number_of_edges()-H.number_of_edges() == budget
flips = rng.choice(train, round(.15*len(train)), replace=False)
noisy = y.copy()
noisy[flips] = 1-noisy[flips]
assert np.array_equal(noisy[test], y[test])
# %% Network statistics and Gephi exports
print("\n[03/06] Network statistics and Gephi exports")
stats = []
def features(graph, name):
    communities = nx.community.louvain_communities(graph, seed=seed)
    partition = {i:k for k,c in enumerate(communities) for i in c}
    clustering = nx.clustering(graph)
    rank = nx.pagerank(graph)
    core = nx.core_number(graph)
    neighbors = nx.average_neighbor_degree(graph)
    stats.append(dict(graph=name, edges=graph.size(), isolates=nx.number_of_isolates(graph),
        density=nx.density(graph), components=nx.number_connected_components(graph),
        largest=len(max(nx.connected_components(graph),key=len)),
        clustering=np.mean(list(clustering.values())), communities=len(communities),
        modularity=nx.community.modularity(graph, communities)))
    nx.set_node_attributes(graph, partition, 'community')
    nx.set_node_attributes(graph, dict(graph.degree), 'degree_count')
    nx.write_gexf(graph, out / (name+'.gexf'))
    X = np.array([[graph.degree[i], clustering[i], rank[i], core[i], neighbors[i],
                   len(communities[partition[i]])] for i in range(n)])
    A = nx.to_scipy_sparse_array(graph, nodelist=list(range(n)), dtype=float) + eye(n)
    D = diags(np.asarray(A.sum(axis=1)).reshape(-1)**(-.5))
    return X, (D @ A @ D).tocsr()

X,A = features(G,'clean')
Z,B = features(H,'changed')
summary = pd.DataFrame(stats)
print(summary.to_string(index=False))
summary.to_csv(out/'graph.csv', index=False)
scale = StandardScaler().fit(X[train])
X,Z = scale.transform(X),scale.transform(Z)
# %% Two-layer graph convolution with manual backpropagation
print("\n[04/06] Two-layer graph convolution with manual backpropagation")
def fit_gcn(labels, weights):
    # S is symmetric normalized adjacency with self loops.
    # logits = S ReLU(S X W1 + b1) W2 + b2
    gen = np.random.default_rng(seed)
    params = [gen.normal(0,.3,(X.shape[1],16)),np.zeros(16),
              gen.normal(0,.25,16),np.zeros(1)]
    m,v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    ax = A @ X
    for epoch in range(1,101):
        w,b,u,c = params
        hidden = np.maximum(ax @ w+b,0)
        agg = A @ hidden
        delta = np.zeros(n)
        delta[train] = (expit(agg[train] @ u+c)-labels[train])*weights/weights.sum()
        dh = (A.T @ delta)[:,None]*u*(hidden>0)
        grads = [ax.T @ dh, dh.sum(0), agg.T @ delta, delta.sum(keepdims=True)]
        for p,g,first,second in zip(params,grads,m,v):
            first[:] = .9*first+.1*g
            second[:] = .999*second+.001*g*g
            p -= .01*(first/(1-.9**epoch))/(np.sqrt(second/(1-.999**epoch))+1e-8)
    def predict(data,S):
        return ((S @ np.maximum((S @ data) @ w+b,0)) @ u+c >= 0).astype(int)
    return predict
# %% Compare fixed models, training noise and label review
print("\n[05/06] Compare fixed models, training noise and label review")
# Simulated trusted audit of a preselected quarter of training records.
audit = rng.choice(train,len(train)//4,replace=False)
reviewed = noisy.copy()
reviewed[audit] = y[audit]
fixed = int(np.sum(reviewed!=noisy))
print('Audited',len(audit),'corrected',fixed)
rows = []
def evaluate(model, scenario, defense, pred):
    truth = y[test]
    tn,fp,fn,tp = confusion_matrix(truth,pred[test],labels=[0,1]).ravel()
    p,r,f,_ = precision_recall_fscore_support(truth,pred[test],average='binary',zero_division=0)
    rows.append([model,scenario,defense,p,r,f,tn,fp,fn,tp])

for mode,labels in [('clean',y),('poisoned',noisy),('reviewed',reviewed)]:
    lr = LogisticRegression(max_iter=1000).fit(X[train], labels[train])
    for model,predict in [('LR',lambda data,S: lr.predict(data)),
                          ('GCN',fit_gcn(labels,np.ones(len(train))))]:
        pred = predict(X,A)
        if mode=='clean':
            changed = predict(Z,B)
            # A trusted review leaves already-clean labels unchanged.
            for defense in ['off','on']:
                evaluate(model,'clean',defense,pred)
                evaluate(model,'changed',defense,changed)
        else:
            evaluate(model,'poisoned','on' if mode=='reviewed' else 'off',pred)
scores = pd.DataFrame(rows, columns='model scenario audit precision recall F1 TN FP FN TP'.split())
assert (scores[['TN','FP','FN','TP']].sum(axis=1)==len(test)).all()
print(scores.round(4).to_string(index=False))
scores.to_csv(out/'comparison.csv',index=False)
# %% Paired views and report
print("\n[06/06] Paired views and report")
import textwrap
import shutil
# Replace with verified team credits before submission.
credits = "Contributions pending confirmation from the six team members."
nodes = sorted(max(nx.connected_components(G),key=len))
view = sorted(np.random.default_rng(seed).choice(nodes,350,replace=False).tolist())
pos = nx.spring_layout(G.subgraph(view), seed=seed, iterations=60)
fig,axes = plt.subplots(1,2,figsize=(11,6))
for ax,graph,name in zip(axes,[G,H],['Original','After edge removal']):
    sub = graph.subgraph(view)
    nx.draw_networkx(sub,pos,ax=ax,with_labels=False,node_size=10,node_color='#007e89',
                     edge_color='#94a8bd',width=.6)
    ax.set_title(f'{name}  /  {sub.size()} visible edges')
fig.suptitle('Shared hashtags  |  same 350 accounts and coordinates',fontsize=16)
fig.tight_layout()
fig.savefig(out/'views.png',dpi=160)
plt.show()
pivot = scores.query("audit=='off'").pivot(index='model',columns='scenario',values='F1')
drift = pivot.sub(pivot.clean,axis=0).abs()
with PdfPages(out/'report.pdf') as pdf:
    page = plt.figure(figsize=(11,11))
    def line(ypos,s,size=11,color='#18324a',font='DejaVu Sans'):
        page.text(.055,ypos,s,fontsize=size,color=color,fontfamily=font,va='top')
    line(.96,'ANU    /    SOCIAL NETWORK COMPUTING                                    OFFLINE EXPERIMENT',11,'#007e89')
    line(.92,'How stable is graph-based bot detection?',25)
    line(.865,'Kaggle  /  goyaladi/twitter-bot-detection-dataset   •   seed 42   •   3,000 accounts   •   80/20 stratified split')
    line(.825,'One node per ID. An undirected edge means at least one shared, case-folded hashtag. Missing tags give\nno edges. Degree, clustering, PageRank, core number, mean neighbor degree and Louvain group size\nare standardized on training nodes. LR and a 16-unit GCN (100 Adam steps, rate 0.01) use the same inputs.')
    line(.75,'01    Network and test results',16,'#007e89')
    line(.71,summary.round(4).to_string(index=False),9,font='DejaVu Sans Mono')
    line(.64,scores.round(4).to_string(index=False),11,font='DejaVu Sans Mono')
    line(.37,'02    What changed?',16,'#007e89')
    line(.33,f'We removed {budget:,} random edges (5%) with models frozen. In a separate run we flipped 360 training labels\nand refit on the original graph. A simulated trusted review of 600 training labels repaired {fixed} errors.\nClean labels need no repairs, so review leaves the clean and changed conditions identical.')
    line(.25,f'Smaller absolute F1 shifts indicate greater stability here. For edge removal, LR shifted {drift.changed.LR:.3f} and GCN\nshifted {drift.changed.GCN:.3f}. For label flips, LR shifted {drift.poisoned.LR:.3f} and GCN shifted {drift.poisoned.GCN:.3f}. Compare FP and FN together.\nPredicting more bots can raise recall while falsely flagging more human accounts.')
    line(.17,'Shared interests can connect unrelated users. Isolates lack neighborhood evidence. Results near chance\non one split offer weak evidence for detection. A score increase after corruption may reflect sampling noise.\nThese are shared tags, not follows. A bot label does not establish malicious activity.')
    line(.09,textwrap.fill(credits,110),10,'#007e89')
    pdf.savefig(page)
    pdf.savefig(fig)
    plt.close(page)
shutil.make_archive('bot-results','zip',out)
