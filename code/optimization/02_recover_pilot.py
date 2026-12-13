# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 2.
# Run through ../run_pipeline.py; stages share experiment state.

INPUT=Path('/kaggle/input')
if PREVIOUS_OUTPUT:
    source=Path(PREVIOUS_OUTPUT)
else:
    zips=sorted(INPUT.rglob('Leaf_GAN_Results.zip'))
    roots=sorted({p.parent.parent for p in INPUT.rglob('selected_model.pkl') if (p.parent.parent/'dataset'/'real_train').is_dir() and (p.parent.parent/'dataset'/'real_reference').is_dir()})
    options=zips or roots
    if len(options)!=1:
        print('Matching previous results:',[str(p) for p in options]); print('Input root:',list(INPUT.iterdir()))
        raise RuntimeError('Attach the successful prior notebook output, or set PREVIOUS_OUTPUT to its ZIP/directory.')
    source=options[0]
assert source.exists(),f'Missing previous output: {source}'
if source.is_file():
    prior=ROOT/'prior_extracted'
    if prior.exists(): shutil.rmtree(prior)
    prior.mkdir()
    with zipfile.ZipFile(source) as z:
        # Extract only expected relative paths; reject path traversal and ambiguous roots.
        names=[n for n in z.namelist() if n.endswith('model/selected_model.pkl')]
        assert len(names)==1,'Expected one model/selected_model.pkl in previous ZIP.'
        prefix=names[0][:-len('model/selected_model.pkl')]
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(prefix): continue
            rel=Path(info.filename[len(prefix):]); dest=(prior/rel).resolve()
            if not rel.parts or rel.is_absolute() or not dest.is_relative_to(prior.resolve()): raise ValueError('Unsafe ZIP path')
            if rel.parts[0] not in {'dataset','evaluation','graphs','model'} and rel.name not in {'training_config.json','results_summary.txt','generation_manifest.csv','status.txt'}: continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as f, dest.open('wb') as g: shutil.copyfileobj(f,g)
else:
    prior=source
CKPT=prior/'model'/'selected_model.pkl'
TRAIN=prior/'dataset'/'real_train'; REF=prior/'dataset'/'real_reference'; OLD=prior/'dataset'/'synthetic'
def images(p): return sorted(q for q in p.rglob('*') if q.is_file() and q.suffix.lower() in {'.png','.jpg','.jpeg'}) if p.is_dir() else []
train_paths,ref_paths,old_paths=map(images,(TRAIN,REF,OLD))
assert CKPT.is_file() and CKPT.stat().st_size>1000000,'Trained checkpoint missing; attach full previous output.'
assert len(train_paths)==448 and len(ref_paths)==112,(len(train_paths),len(ref_paths),'Expected original 448/112 split; do not create a new split.')
prior_config=json.loads((prior/'training_config.json').read_text()) if (prior/'training_config.json').is_file() else {}
if prior_config:
    assert prior_config.get('main_checkpoint_kimg')==214,'This experiment expects the successful 214-kimg pilot.'
    assert prior_config.get('resolution')==256
if len(old_paths)!=105: print('Warning: expected 105 original accepted images; found',len(old_paths),'Historical comparison may be unavailable or differ.')
def file_hash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
checkpoint_hash=file_hash(CKPT)
# Keep actual pilot evidence, not fabricated historical metrics.
for rel in ['training_config.json','results_summary.txt','generation_manifest.csv','status.txt','evaluation/metrics.csv','evaluation/comparison.csv','evaluation/real_manifest.csv','evaluation/main_stats.jsonl','evaluation/smoke_stats.jsonl','evaluation/main_training_options.json','graphs/training_loss.png','graphs/real_vs_synthetic.png','graphs/PCA_distribution.png']:
    src=prior/rel
    if src.is_file():
        dst=EVIDENCE/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
print('Source:',source,'\nCheckpoint:',CKPT,'\nSHA256:',checkpoint_hash)
print('Exact split: train',len(train_paths),'reference',len(ref_paths),'previous synthetic',len(old_paths))
