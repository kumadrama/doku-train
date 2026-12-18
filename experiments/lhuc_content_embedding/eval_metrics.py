"""Same fixed offline ranking and metric definitions for each arm."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
def rankdata(values):
    order=np.argsort(values,kind='stable')
    sorted_values=values[order]
    starts=np.r_[0,np.flatnonzero(sorted_values[1:]!=sorted_values[:-1])+1]
    ends=np.r_[starts[1:],len(values)]
    result=np.empty(len(values),dtype=float)
    result[order]=np.repeat((starts+1+ends)/2.0,ends-starts)
    return result

def auc(y,score):
    pos=y==1;neg=y==0
    if not pos.any() or not neg.any():return None
    return float((rankdata(score)[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*neg.sum()))

def binary(y,score,accounts):
    keep=(y==0)|(y==1);y=y[keep];score=score[keep];accounts=accounts[keep]
    order=np.argsort(accounts,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(accounts[order]))+1,len(order)]
    count=0;total=0.0
    for lo,hi in zip(starts[:-1],starts[1:]):
        group=order[lo:hi];value=auc(y[group],score[group])
        if value is not None:
            count+=len(group);total+=value*len(group)
    return {'auc':auc(y,score),'gauc':total/count if count else None,'valid_rows':len(y),'gauc_rows':count}

def error(y,p):
    if not len(y):return {'mae':None,'rmse':None,'rows':0}
    e=p-y
    return {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt((e*e).mean())),'rows':len(y)}

def ranking(requests,dramas,y,score):
    _,g=np.unique(requests,return_inverse=True);sizes=np.bincount(g)
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    ideal_order=np.lexsort((dramas,-y,g));actual=np.lexsort((dramas,-score,g))
    rank=np.arange(len(y))-np.repeat(starts,sizes);top=rank<3
    max_gain=np.bincount(g[ideal_order[top]],weights=y[ideal_order[top]]/np.log2(rank[top]+2),minlength=len(sizes))
    gain=np.bincount(g[actual[top]],weights=y[actual[top]]/np.log2(rank[top]+2),minlength=len(sizes))
    valid=(sizes>=2)&(y[ideal_order[starts]]>y[ideal_order[starts+sizes-1]])
    return {'requests':len(sizes),'ranked_requests':int(valid.sum()),
            'ndcg3':float((gain[valid]/max_gain[valid]).mean()) if valid.any() else None,
            'top1_seconds':float(y[actual[starts[valid]]].mean()) if valid.any() else None}

def summarize(path):
    table=pq.read_table(path)
    c={name:np.asarray(table[name]) for name in table.column_names}
    outer=c['watch_duration_ms'].astype(float)/1000
    inner=c['series_watch_duration_ms'].astype(float)/1000
    total=outer+inner
    expected=np.clip(c['pred_watch_seconds']+c['pred_inner_watch_seconds']*c['pred_immersive_click'],0,3000)
    score=4*np.log1p(expected/120)+np.log1p(c['pred_completion']/.13)-.25*np.log1p(c['pred_fast_swipe']/.46)
    masks={'all':np.ones(len(total),bool),'new_drama':~c['train_seen'],'missing_vector':~c['content_present'],
           'outline_fallback':c['content_present']&~c['outline_present'],'outline_present':c['outline_present']}
    result={}
    for name,k in masks.items():
        if not k.any():result[name]={'rows':0};continue
        result[name]={'rows':int(k.sum()),
           'completion':binary(c['completion'][k],c['pred_completion'][k],c['u_account_id'][k]),
           'fast_swipe':binary(1-c['non_fast_swipe'][k],c['pred_fast_swipe'][k],c['u_account_id'][k]),
           'immersive_click':binary(c['immersive_click'][k],c['pred_immersive_click'][k],c['u_account_id'][k]),
           'outer_seconds':error(outer[k],c['pred_watch_seconds'][k]),
           'inner_seconds':error(inner[k&(inner>0)],c['pred_inner_watch_seconds'][k&(inner>0)]),
           'total_seconds':error(total[k],expected[k]),
           'ranking':ranking(c['request_id'][k],c['i_drama_id'][k],total[k],score[k])}
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2))
