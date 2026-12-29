"""Recompute the two nonlinear example embeddings from the shipped numeric CSV.
Use Python 3.12 with numpy, scikit-learn and umap-learn. Training is optional.
Example: python embeddings.py data/umap/01.csv output.csv
"""
from pathlib import Path
import numpy as np
def compute(x, method):
    if method=='tsne':
        from sklearn.manifold import TSNE
        return TSNE(n_components=2,perplexity=24,random_state=42,init='pca',max_iter=850,learning_rate='auto').fit_transform(x)
    if method=='umap':
        import umap
        import inspect
        opts = {}
        if 'compatibility_layout' in inspect.signature(umap.UMAP).parameters:
            opts['compatibility_layout'] = True
        return umap.UMAP(n_neighbors=18,min_dist=.22,n_components=2,random_state=42,n_jobs=1,**opts).fit_transform(x)
    raise ValueError(method)
if __name__=='__main__':
    import sys
    src,out=map(Path,sys.argv[1:3])
    if out.exists():raise FileExistsError('Use a new output file.')
    data=np.loadtxt(src,delimiter=',',skiprows=1,ndmin=2)
    label=src.read_text(encoding='utf-8-sig').splitlines()[0]
    method='umap' if 'UMAP' in label else 'tsne'
    data[:,-2:]=compute(data[:,1:7],method)
    np.savetxt(out,data,delimiter=',',header=label,comments='',fmt='%.9g')
