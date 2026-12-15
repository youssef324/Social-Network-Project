# %% Data quality and reproducible account sample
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
import hashlib
source = Path('bot_detection_data.csv')
digest = hashlib.sha256(source.read_bytes()).hexdigest()
print('Kaggle | goyaladi/twitter-bot-detection-dataset | SHA256', digest)
df = pd.read_csv(source)
required = {'User ID','Bot Label','Hashtags'}
if required.difference(df):
    raise ValueError(f"Missing columns {required.difference(df)}")
print('Raw shape', df.shape, 'duplicates', df.duplicated().sum(), 'missing', df.isna().sum())
df = df.drop_duplicates().copy()
ids = df['User ID'].astype('string').str.strip()
labels = pd.to_numeric(df['Bot Label'],errors='coerce')
if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():
    raise ValueError('Each record needs a unique nonempty User ID')
if not labels.isin([0,1]).all() or labels.nunique()!=2:
    raise ValueError('Expected both binary classes and no missing labels')
if len(df)<3000 or not df.Hashtags.dropna().map(lambda x:isinstance(x,str)).all():
    raise ValueError('Require 3000 rows and text or missing hashtags')
df['Bot Label']=labels.astype(int)
print('Validated classes',labels.value_counts().to_dict())
df = df.sample(3000, random_state=seed).reset_index(drop=True)
n = len(df)
y = df['Bot Label'].to_numpy(int)
if np.bincount(y,minlength=2).min()<2:
    raise ValueError('Too few sampled examples for stratification')
train, test = train_test_split(np.arange(n), test_size=.2, stratify=y, random_state=seed)
print('Sample counts', np.bincount(y))
# %% Shared tags and structural perturbation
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

# Add an equal budget of unique, previously absent undirected edges.
add_rng = np.random.default_rng(seed+1)
J = G.copy()
if not 0 < budget <= n*(n-1)//2-G.size():
    raise ValueError("Graph cannot support both perturbations")
while J.size()-G.size()<budget:
    a,b = map(int,add_rng.choice(n,2,replace=False))
    if not J.has_edge(a,b):
        J.add_edge(a,b)
assert J.size()==G.size()+budget and not nx.number_of_selfloops(J)
assert set(G.edges)<=set(J.edges) and set(H.edges)<=set(G.edges)
# %% Network statistics and Gephi exports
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


graphs = {'clean':G,'removed':H,'added':J,'poisoned':G}
raw = {k:features(graphs[k], 'changed' if k=='removed' else k)
       for k in ['clean','removed','added']}
raw['poisoned']=raw['clean']
scale = StandardScaler().fit(raw['clean'][0][train])
X,A = scale.transform(raw['clean'][0]),raw['clean'][1]
# %% Two-layer graph convolution with manual backpropagation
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
# %% Task 05 | Trusted review and paired evaluation
# Verify incident relations from trusted source tags, never test labels.
audit = rng.choice(train,len(train)//4,replace=False)
def repair(observed):
    repaired=observed.copy()
    tags_by_id = df.Hashtags.fillna('')
    for i in audit:
        expected=set()
        for tag in set(str(tags_by_id.iat[i]).casefold().replace('#','').split()):
            expected.update(groups[tag])
        expected.discard(i)
        actual=set(repaired[i])
        repaired.remove_edges_from((i,j) for j in actual-expected)
        repaired.add_edges_from((i,j) for j in sorted(expected-actual))
    return repaired

verified={}
repairs={}
for scenario,observed in graphs.items():
    checked=repair(observed)
    repairs[scenario]=len(set(checked.edges)^set(observed.edges))
    assert all(set(checked[i])==set(G[i]) for i in audit)
    verified[scenario]=features(checked,scenario+'_reviewed') if repairs[scenario] else raw[scenario]
    print(scenario,repairs[scenario],'edge corrections')
summary=pd.DataFrame(stats)
summary.to_csv(out/'graph.csv',index=False)
print(summary.to_string(index=False))
def fit_pair(target):
    lr=LogisticRegression(max_iter=1000).fit(X[train],target[train])
    return {'LR':lambda data,S:lr.predict(data),
            'GCN':fit_gcn(target,np.ones(len(train)))}

models=fit_pair(y)
rows=[]
for scenario in raw:
    original=noisy if scenario=='poisoned' else y
    for defense,inputs in [('before',raw),('after',verified)]:
        target=original.copy()
        if defense=='after':
            target[audit]=y[audit]
        assert np.array_equal(target[test],y[test])
        # Only label corruption calls for refitting. Structural tests freeze weights.
        predictors=fit_pair(target) if scenario=='poisoned' else models
        data,S=inputs[scenario]
        for model,predict in predictors.items():
            pred=predict(scale.transform(data),S)[test]
            tn,fp,fn,tp=confusion_matrix(y[test],pred,labels=[0,1]).ravel()
            p,r,f,_=precision_recall_fscore_support(y[test],pred,average='binary',zero_division=0)
            rows.append([model,scenario,defense,p,r,f,tn,fp,fn,tp,
                         repairs[scenario] if defense=='after' else 0,int((target!=original).sum())])
scores=pd.DataFrame(rows,columns='model scenario defense precision recall F1 TN FP FN TP edges_fixed labels_fixed'.split())
assert len(scores)==16 and not scores.duplicated(['model','scenario','defense']).any()
assert (scores[['TN','FP','FN','TP']].sum(axis=1)==len(test)).all()
pivot=scores.pivot(index=['model','defense'],columns='scenario',values='F1')
drift=pivot.drop(columns='clean').sub(pivot.clean,axis=0).abs()
drift['mean_abs_shift']=drift.mean(axis=1)
paired=scores.pivot(index=['model','scenario'],columns='defense',values='F1')
paired['delta']=paired.after-paired.before
for name,table in [('comparison',scores),('paired_f1',paired.reset_index()),('robustness',drift.reset_index())]:
    table.to_csv(out/(name+'.csv'),index=False)
    print(table.round(5).to_string(index=False))

def conclusion(phase):
    values=drift.xs(phase,level='defense').mean_abs_shift
    winner='Tie' if np.isclose(values.LR,values.GCN) else values.idxmin()+' more stable'
    return f'{phase.title()} review | {winner} (mean absolute F1 shift LR {values.LR:.4f}, GCN {values.GCN:.4f})'
for phase in ['before','after']:
    print(conclusion(phase))
# %% Results, contributions and reproducible exports
import zipfile
credits = {
    'Joey':'Project overview, dataset preparation, validation and graph construction',
    'Afroto':'Structural changes, label noise, network metrics and feature extraction',
    'Ali':'Adjacency normalization, GCN, backpropagation and Adam',
    'Omar':'Defense, logistic regression, experiment design and evaluation',
    'Wesso':'Interpretation, visualization, Gephi, exports and discussion'
}
citation='goyaladi | Twitter-Bot Detection Dataset | Kaggle'
url='https://www.kaggle.com/datasets/goyaladi/twitter-bot-detection-dataset'
(out/'source.txt').write_text(f'{citation}\n{url}\n{source.name}\nSHA256 {digest}\n',encoding='utf8')

view=sorted(np.random.default_rng(seed).choice(sorted(max(nx.connected_components(G),key=len)),350,replace=False).tolist())
pos=nx.spring_layout(G.subgraph(view),seed=seed,iterations=60)
fig,axes=plt.subplots(1,3,figsize=(13,5))
for ax,(name,graph) in zip(axes,list(graphs.items())[:3]):
    sub=graph.subgraph(view)
    nx.draw_networkx(sub,pos,ax=ax,with_labels=False,node_size=7,node_color='#077e81',
                     edge_color='#9eafc0',width=.65)
    ax.set_title(f'{name.title()} | {sub.size()} visible edges')
fig.suptitle('Same 350 accounts and positions across all three graphs')
fig.tight_layout()
fig.savefig(out/'views.png',dpi=160)
with PdfPages(out/'report.pdf') as pdf:
    page=plt.figure(figsize=(12,12))
    def line(ypos,s,size=11,color='#18324a',font='DejaVu Sans'):
        page.text(.05,ypos,s,fontsize=size,color=color,fontfamily=font,va='top')
    line(.96,'SOCIAL NETWORK COMPUTING     /     OFFLINE STUDY                                      SEED 42',12,'#007e89')
    line(.92,'How stable is graph-based bot detection?',24)
    line(.87,'3,000 accounts | 2,400 training | 600 test | 5% edges removed or added separately | 15% training labels flipped')
    line(.84,'01    Paired test results',16,'#007e89')
    line(.805,scores.round(4).to_string(index=False),10,font='DejaVu Sans Mono')
    line(.545,'02    Stability across the three perturbations',16,'#007e89')
    line(.505,conclusion('before')+'\n'+conclusion('after'))
    line(.45,'Each condition gets equal weight. Smaller shifts indicate stability. Clean F1 is close to 0.50 on a balanced test set.\nThe graph is transductive. Training uses only training labels. Shared hashtags indicate overlap, not follows or intent.')
    line(.397,'03    Why the results differ',16,'#007e89')
    def count(case,phase,col):
        return scores.query("model=='GCN' and scenario==@case and defense==@phase")[col].iloc[0]
    line(.36,f"Added links changed the GCN neighborhood averages. Missed bots went from {count('clean','before','FN')} to {count('added','before','FN')} before review.\nReview of 600 training accounts checked their incident links against trusted tags and restored their original labels.\nWith label noise, GCN false positives moved from {count('poisoned','before','FP')} to {count('poisoned','after','FP')} after review. Missed bots moved from {count('poisoned','before','FN')} to {count('poisoned','after','FN')}.\nAccurate record repairs need not improve F1. One sample, one seed and idealized trusted records limit generalization.")
    line(.268,'04    Team responsibilities',16,'#007e89')
    line(.23,'\n'.join(f'{k}  |  {v}' for k,v in credits.items()))
    line(.12,citation+'\n'+url+'\nSHA256 '+digest,9,'#007e89')
    line(.06,'LR uses six standardized graph features. The two-layer GCN uses 16 hidden units and 100 Adam steps at 0.01.',10)
    pdf.savefig(page)
    pdf.savefig(fig)
    plt.close(page)
plt.show()
plt.close(fig)
with zipfile.ZipFile('bot-results.zip','w',zipfile.ZIP_DEFLATED) as archive:
    names=['comparison.csv','paired_f1.csv','robustness.csv','graph.csv','views.png','report.pdf','source.txt']
    for name in names+[k+'.gexf' for k in summary.graph]:
        archive.write(out/name,name)
