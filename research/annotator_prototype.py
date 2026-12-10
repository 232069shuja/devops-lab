"""Exploratory prototype for Option C (annotator-group bias). Not the final experiment: single split, LR only, no CIs."""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import sys; sys.path.insert(0,'.')
from common import load_data, split_data, MHS_IDENTITIES, LABEL
from bias_metrics import summarize

raw = pd.read_parquet('data/measuring_hate_speech.parquet')
ideo = raw.annotator_ideology.map(lambda x: 'liberal' if 'liberal' in str(x) else ('conservative' if 'conservative' in str(x) else 'other'))
raw['grp'] = ideo
raw['hate'] = (raw.hatespeech == 2).astype(int)
df = load_data('data/measuring_hate_speech.parquet')
tg = df.set_index('id')

# 1) label disagreement: hate rate by annotator ideology x comment target group
rows=[]
r = raw[['comment_id','annotator_id','grp','hate']].merge(df[['id']+MHS_IDENTITIES], left_on='comment_id', right_on='id')
for ident in MHS_IDENTITIES:
    s = r[r[ident]==1]
    L, C = s[s.grp=='liberal'].hate, s[s.grp=='conservative'].hate
    t = np.array([[L.sum(), len(L)-L.sum()],[C.sum(), len(C)-C.sum()]])
    p = stats.chi2_contingency(t)[1]
    rows.append((ident.replace('target_',''), len(L), len(C), L.mean(), C.mean(), C.mean()-L.mean(), p))
print(pd.DataFrame(rows, columns=['target','n_lib','n_cons','hate_lib','hate_cons','diff(c-l)','p']).round(3).to_string(index=False))

# 2) group-specific labels at comment level (>=1 rating from the group; majority, tie -> hate)
def glabel(name):
    g = raw[raw.grp==name].groupby('comment_id').hate.agg(['mean','size'])
    return (g['mean']>=0.5).astype(int).rename(name), g['size']
ll, nl = glabel('liberal'); lc, nc = glabel('conservative')
both = pd.concat([ll, lc], axis=1, join='inner')
print('\ncomments rated by both liberal & conservative annotators:', len(both), 'of', len(df))
print('label agreement lib vs cons:', (both.liberal==both.conservative).mean().round(3), ' kappa:',
      round(__import__('sklearn.metrics').metrics.cohen_kappa_score(both.liberal, both.conservative),3),
      ' hate rate lib/cons:', both.liberal.mean().round(3), both.conservative.mean().round(3))

# 3) prototype: LR trained on liberal-only vs conservative-only labels, same comments, evaluated vs aggregate label
d2 = df.set_index('id').join(both, how='inner').reset_index()
tr, va, te = split_data(d2, 42)
vec = TfidfVectorizer(stop_words='english', ngram_range=(1,2), min_df=3, sublinear_tf=True)
Xtr, Xte = vec.fit_transform(tr.comment_text), vec.transform(te.comment_text)
out={}
for name in ['liberal','conservative']:
    clf = LogisticRegression(class_weight='balanced', solver='liblinear').fit(Xtr, tr[name])
    te['p_'+name] = clf.predict_proba(Xte)[:,1]
for name in ['liberal','conservative']:
    s, per = summarize(te, 'p_'+name, LABEL, MHS_IDENTITIES, min_size=30)   # vs aggregate (all-annotator) label
    out[name+'-trained'] = s
    print(f"\n{name}-trained FPR by target group (vs aggregate label):")
    print(per.set_index('identity').fpr.round(3).to_dict())
print('\n', pd.DataFrame(out).round(4).to_string())
print('train/test sizes', len(tr), len(te))
