"""Isolated SageMaker paired content experiment; no model publication."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import itertools
import time

import boto3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tensorflow.compat.v1 as tf

from recommend_tf.train.comm import training_input
from recommend_tf.train.comm.artifact_upload import ArtifactUpload
from recommend_tf.train.comm.artifact_integrity import seal_run
from recommend_tf.train.comm.training_pipeline import run
from recommend_tf.train.comm.datasvr.published_dataset import PublishedDataset
from recommend_tf.train.comm.datasvr.prepared import column_batches,input_columns,tensor_columns,prepare
from recommend_tf.train.models.rerank import rerank_model,export_adapter
from recommend_tf.train.models.rerank.model_params import parameters
from eval_metrics import summarize

P=Path(__file__).resolve().parent
SELECT=json.loads((P/'selection.json').read_text())
DELIVERY=json.loads((P/'delivery.json').read_text())
BASE=json.loads((P/'base.json').read_text())
TEST_BASE=json.loads((P/'test-config-source.json').read_text())
HEADS=('watch_seconds','inner_watch_seconds','immersive_click','completion','fast_swipe')
SPLITS=('train','validation')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate_input():
    files=json.loads((P/'input-sha256.json').read_text())
    for file,digest in files.items():
        if sha(P/file)!=digest:raise ValueError('Input digest mismatch: '+file)
    if sha(P/'delivery.json')!=SELECT['delivery_sha256']:raise ValueError('Delivery mismatch')
    if not DELIVERY['strictly_before_validation'] or DELIVERY['point_in_time']:
        raise ValueError('Unexpected delivery mode')
    assert len(BASE['dataset_config']['split']['train_dates'])==28
    assert BASE['dataset_config']['split']['train_from']=='2026-11-18'
    assert BASE['dataset_config']['split']['train_to']=='2026-12-15'
    assert BASE['dataset_config']['split']['validation_dates']==['2026-12-16']

def checked_dataset(config,expected_file):
    data=PublishedDataset(config)
    if hashlib.sha256(data.manifest_bytes).hexdigest()!=sha(P/expected_file):
        raise ValueError('Published manifest changed')
    return data

def restrict_partitions():
    original=PublishedDataset.partitions
    def selected(self,split):
        parts=original(self,split)
        if split not in SPLITS:return parts
        allowed={key:row for key,row in SELECT['parts'].items() if row['split']==split}
        actual=[p for p in parts if p['uri'] in allowed]
        if {p['uri'] for p in actual}!=set(allowed):
            raise ValueError('Paired shards absent: '+split)
        for p in actual:
            r=allowed[p['uri']]
            if p['sha256']!=r['sha256'] or p['rows']!=r['rows']:
                raise ValueError('Paired shard content mismatch')
        if sum(p['rows'] for p in actual)!=SELECT['totals'][split]['rows']:
            raise ValueError('Paired split raw row mismatch')
        return actual
    PublishedDataset.partitions=selected

def check_prepared():
    original=training_input.prepare
    def checked(blocks,root,*args,**kwargs):
        result=original(blocks,root,*args,**kwargs)
        split=Path(root).name
        if split in SPLITS and result['rows']!=SELECT['totals'][split]['eligible_rows']:
            raise ValueError('Paired split eligible row mismatch: '+split)
        return result
    training_input.prepare=checked

def load_dictionary(name):
    path=P/(name+'.parquet')
    if sha(path)!=DELIVERY['dictionaries'][name]['sha256']:
        raise ValueError('Vector dictionary checksum')
    table=pq.read_table(path)
    ids=np.asarray(table['i_drama_id'],dtype=np.int64)
    vec=np.asarray(table['content_vector'].to_pylist(),dtype=np.float32)
    assert vec.shape==(len(ids),1024) and np.isfinite(vec).all()
    assert ids[0]==0 and (vec[0]==0).all() and (np.diff(ids)>0).all()
    outline=np.asarray(table['has_episode_outlines'],dtype=bool) if 'has_episode_outlines' in table.column_names else None
    return ids,vec,outline

def add_projection(config,arm,ids,vec):
    if arm=='A':return
    group='content_experiment'
    config['model']['input_features'][group]={'features':['i_drama_id'],'from':'item',
        'input_type':'scalar','combiner':'concat','projection_dim':16,'projection_input_dim':1024}
    config['model']['dnn_inputs'].append(group)
    original=rerank_model.scalar_features
    def augmented(features,mode,params):
        if group not in params.input_features:return original(features,mode,params)
        other=copy.copy(params)
        other.input_features={k:v for k,v in params.input_features.items() if k!=group}
        outputs=original(features,mode,other)
        raw=tf.cast(features['item']['i_drama_id'],tf.int64)
        keys=tf.constant(ids,dtype=tf.int64)
        matrix=tf.constant(vec,dtype=tf.float32)
        ix=tf.searchsorted(keys,raw,side='left')
        safe=tf.minimum(ix,len(ids)-1)
        valid=tf.logical_and(tf.logical_and(ix<len(ids),raw!=0),tf.equal(tf.gather(keys,safe),raw))
        mask=tf.cast(valid,tf.float32)[:,None]
        input_vector=tf.gather(matrix,safe)*mask
        with tf.variable_scope('content_projection',reuse=tf.AUTO_REUSE):
            projected=tf.layers.dense(input_vector,16,activation=tf.nn.relu,name='dense')*mask
        outputs[group]=tf.concat([projected,mask],axis=1)
        return outputs
    rerank_model.scalar_features=augmented

def prepare_test(config,runtime,root):
    c=copy.deepcopy(TEST_BASE['dataset_config'])
    c['split']['test_from']='2026-12-17'
    c['split']['test_to']='2026-12-17'
    c['split']['test_dates']=['2026-12-17']
    data=checked_dataset(c,'test-source-manifest.json')
    data.freeze(root/'test'/'source')
    cols=set(runtime['dtypes'])|{'impression_id','request_id','u_account_id'}
    defaults=config['dataset_config']['feature_default_values']
    def blocks():
        for values in data.iter_batches('test',cols):
            yield {name:values[name] for name in sorted(cols)}
    return prepare(blocks(),root/'prepared'/'test',defaults,
                   parameters(runtime['model'],dtypes=runtime['dtypes']),config['histories'],
                   config['item_filter'],runtime['prepared_identity'],
                   config['dataset_config']['execution']['cache_limit_bytes'],dtypes=runtime['dtypes'])

def score_test(runtime,root,selection,ids,outline):
    vocabs=json.loads((root/'training'/'feature-state.json').read_text())
    params=parameters(runtime['model'],vocabs,dtypes=runtime['dtypes'])
    audits=['impression_id','request_id','u_account_id','i_drama_id','watch_duration_ms',
            'series_watch_duration_ms','completion','non_fast_swipe','immersive_click']
    cols=sorted(set(input_columns(params,runtime['dtypes']))|set(audits))
    batches=column_batches(root/'prepared'/'test',runtime['prepared_identity'],cols,runtime['batch_size'])
    first=next(batches)
    target=root/'test'/'predictions.parquet'
    writer=None
    options=tf.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=1)
    try:
        with tf.Graph().as_default(),tf.Session(config=options) as sess:
            vals=tensor_columns(first,params,runtime['dtypes'])
            ph,heads=export_adapter.build(runtime['model'],vocabs,vals,tf.estimator.ModeKeys.PREDICT,dtypes=runtime['dtypes'])
            sess.run([tf.global_variables_initializer(),tf.tables_initializer()])
            tf.train.Saver().restore(sess,str(Path(selection['checkpoint'])/'model'))
            for batch in itertools.chain([first],batches):
                prediction=sess.run({name:heads[name] for name in HEADS},
                                    export_adapter.feed(ph,tensor_columns(batch,params,runtime['dtypes'])))
                d={k:batch[k] for k in audits}
                raw=np.asarray(d['i_drama_id'],np.int64)
                ix=np.searchsorted(ids,raw);safe=np.minimum(ix,len(ids)-1)
                valid=(ix<len(ids))&(ids[safe]==raw)&(raw!=0)
                d['content_present']=valid
                d['outline_present']=valid & outline[safe]
                d['train_seen']=np.isin(raw,TRAIN_IDS)
                for k,v in prediction.items():
                    x=v.reshape(-1)
                    if not np.isfinite(x).all():raise ValueError('nonfinite prediction')
                    d['pred_'+k]=x
                table=pa.table(d)
                if writer is None:writer=pq.ParquetWriter(target,table.schema,compression='zstd')
                writer.write_table(table)
    finally:
        if writer:writer.close()
    print('test score complete',target,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm',choices=('A','B','C'),required=True)
    parser.add_argument('--artifact-uri',required=True)
    parser.add_argument('--kms-key',required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    validate_input()
    tf.disable_eager_execution()
    restrict_partitions()
    check_prepared()
    config=copy.deepcopy(BASE)
    config['model_name']=BASE['model_name']+'_cu_pair_exp_'+args.arm.lower()
    work_dir=Path(os.environ.get('DOKU_EXP_WORK','/opt/ml/work'))
    config['dataset_config']['execution']['cache_dir']=str(work_dir/'cu-cache')
    config['dataset_config']['execution']['cache_limit_bytes']=32*1024**3
    config['dataset_config']['execution']['reader_workers']=2
    config['dataset_config']['execution']['s3_transfer_threads']=2
    ids,_,outline=load_dictionary('cu4plus9plus5')
    ids2,vec,_=load_dictionary('cu4plus9' if args.arm=='B' else 'cu4plus9plus5')
    assert np.array_equal(ids,ids2)
    add_projection(config,args.arm,ids,vec)
    d=checked_dataset(config['dataset_config'],'train-source-manifest.json')
    for split in SPLITS:print(split,len(d.partitions(split)),SELECT['totals'][split],flush=True)
    if args.smoke:
        # Read one source batch, construct the actual training graph and run forward.
        import tempfile
        from recommend_tf.train.comm.datasvr.prepared import digest
        cols=set(config['dtypes'])
        root=Path(tempfile.mkdtemp())/'prepared'
        first=next(d.iter_batches('train',cols))
        params=parameters(config['model'],dtypes=config['dtypes'])
        ident=digest({'smoke':args.arm})
        m=prepare([first],root/'train',config['dataset_config']['feature_default_values'],
                  params,config['histories'],config['item_filter'],ident,64*1024**2,dtypes=config['dtypes'])
        runtime={k:v for k,v in config.items() if k not in ('dataset_config','histories','item_filter','online_config','export_tasks','selection')}
        runtime.update(max_epochs=1,prepared_identity=ident)
        run(runtime,root,root.parent/'smoke-model',validate=False)
        print('SMOKE_READY',args.arm,m['rows'],flush=True)
        return
    root=work_dir/'cu-pair-run'
    uploader=ArtifactUpload(boto3.client('s3'),args.artifact_uri,args.kms_key)
    identity={'arm':args.arm,'delivery_sha256':sha(P/'delivery.json'),'selected_shards_sha256':sha(P/'selection.json'),
              'train_source_sha256':sha(P/'train-source-manifest.json'),'test_source_sha256':sha(P/'test-source-manifest.json'),
              'runner_sha256':sha(P/'train_experiment.py'),'projection_dim':16 if args.arm!='A' else None,
              'point_in_time':False,'created_at_ms':time.time_ns()//1_000_000}
    def sync(record=None):
        (root/'experiment-config.json').write_text(json.dumps(config,sort_keys=True))
        (root/'paired-lineage.json').write_text(json.dumps(identity,sort_keys=True))
        uploader(root)
    training_input.train(config,root,on_epoch=sync,model_parameters=parameters,splits=SPLITS)
    runtime=json.loads((root/'resolved-config.json').read_text())
    selection=json.loads((root/'training'/'selection.json').read_text())
    # Record the training drama set before scoring the independent date.
    global TRAIN_IDS
    pool=set()
    for f in (root/'prepared'/'train').glob('*.parquet'):
        pool.update(pq.read_table(f,columns=['i_drama_id'])['i_drama_id'].to_pylist())
    TRAIN_IDS=np.asarray(sorted(pool),dtype=np.int64)
    prepare_test(config,runtime,root)
    score_test(runtime,root,selection,ids,outline)
    (root/'test'/'metrics.json').write_text(json.dumps(summarize(root/'test'/'predictions.parquet'),indent=2))
    status={'status':'completed','arm':args.arm,'selected_epoch':selection['epoch'],
            'prediction_rows':pq.ParquetFile(root/'test'/'predictions.parquet').metadata.num_rows}
    (root/'experiment-status.json').write_text(json.dumps(status,sort_keys=True))
    seal_run(root,'experiment-status.json')
    sync()
    output=Path('/opt/ml/output/data');output.mkdir(parents=True,exist_ok=True)
    (output/'experiment-status.json').write_text(json.dumps(status,sort_keys=True))
    print('PAIR TRAIN COMPLETE',status,flush=True)

if __name__=='__main__':
    main()
