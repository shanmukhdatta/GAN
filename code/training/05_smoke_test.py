# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 5.
# Run through ../run_pipeline.py; stages share experiment state.

from IPython.display import display,FileLink
TRAIN_START=time.time()
TRAIN_DEADLINE=min(TRAIN_START+TRAIN_HOURS*3600,START+(SESSION_TARGET_HOURS-EVAL_RESERVE_HOURS)*3600)
assert TRAIN_DEADLINE-TRAIN_START>1200,'Not enough session time left for training; restart or lower setup time.'
def snapshot_kimg(p): return int(p.stem.rsplit('-',1)[-1])
def latest_snapshot(root):
    snaps=[p for p in Path(root).rglob('network-snapshot-*.pkl') if p.stat().st_size>1000000 and snapshot_kimg(p)>0]
    return max(snaps,key=lambda p:(p.parent.name,snapshot_kimg(p))) if snaps else None

TRAIN_OUTCOMES={}

def train(kimg,resume,outdir,deadline,allow_partial=False):
    outdir.mkdir(parents=True,exist_ok=True)
    before=set(outdir.iterdir())
    args=[sys.executable,'-u',REPO/'train.py',f'--outdir={outdir}',f'--data={DATAZIP}',f'--gpus={GPU_COUNT}',f'--batch={BATCH_PER_GPU*GPU_COUNT}','--cfg=paper256',f'--gamma={GAMMA}',f'--kimg={int(kimg)}',f'--snap={SNAP_TICKS}','--aug=ada','--target=0.6',f'--augpipe={AUGPIPE}',f'--mirror={MIRROR}',f'--seed={SEED}','--metrics=none','--workers=2',f'--resume={resume}']
    run(args+['--dry-run'],cwd=REPO,timeout=120)
    env=dict(os.environ,LEAF_DEADLINE=str(deadline)); print('Training deadline:',time.ctime(deadline),flush=True)
    import threading
    p=subprocess.Popen(list(map(str,args)),cwd=REPO,env=env,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    def forward():
        for line in p.stdout: print(line,end='',flush=True)
    reader=threading.Thread(target=forward,daemon=True); reader.start()
    timed_out=False
    try: rc=p.wait(timeout=max(1,deadline-time.time()+300))
    except subprocess.TimeoutExpired:
        timed_out=True; os.killpg(p.pid,signal.SIGTERM)
        try: rc=p.wait(timeout=30)
        except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); rc=p.wait()
    except BaseException:
        os.killpg(p.pid,signal.SIGTERM); raise
    reader.join(timeout=10)
    new_runs=[x for x in outdir.iterdir() if x not in before and x.is_dir()]
    snap=latest_snapshot(new_runs[0]) if len(new_runs)==1 else None
    TRAIN_OUTCOMES[outdir.name]={'exit_code':rc,'watchdog':timed_out,'checkpoint':str(snap) if snap else None}
    if rc!=0 or snap is None:
        # Show the actual nested trainer log in the saved Kaggle version.
        logs=sorted((q for d in new_runs for q in d.rglob('log.txt')),key=lambda q:q.stat().st_mtime,reverse=True)
        if logs:
            print('\n--- LAST TRAINER LOG:',logs[0],'---',flush=True)
            print(logs[0].read_text(errors='replace')[-16000:],flush=True)
            shutil.copy2(logs[0],EVAL/f'{outdir.name}_failed_log.txt')
        if allow_partial and snap is not None:
            # Validate the atomic saved checkpoint before continuing. A failed main run is explicitly PARTIAL.
            with open(snap,'rb') as f: data=legacy.load_network_pkl(f)
            assert data['G_ema'].img_resolution==RES and data['G_ema'].c_dim==0
            del data
            print('WARNING: main run interrupted; recovering last completed checkpoint. Final report will be PARTIAL.',flush=True)
        else:
            raise RuntimeError(f'Training exited {rc}; watchdog={timed_out}; log={logs[0] if logs else None}; latest positive checkpoint={snap}')
    print('Completed checkpoint:',snap.name,'watchdog:',timed_out)
    return snap

def stats_of(p):
    records=[]
    f=p.parent/'stats.jsonl'
    for l in f.read_text().splitlines() if f.is_file() else []:
        try: records.append(json.loads(l))
        except ValueError: pass
    return records
smoke_dir=RUNS/'smoke'
smoke=latest_snapshot(smoke_dir)
if smoke is None:
    smoke=train(SMOKE_KIMG,source,smoke_dir,min(TRAIN_DEADLINE,time.time()+1800))
assert snapshot_kimg(smoke)>=SMOKE_KIMG,'Smoke test did not complete.'
print('SMOKE TEST PASSED: positive checkpoint saved at',smoke,flush=True)
