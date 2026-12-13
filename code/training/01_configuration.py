# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 1.
# Run through ../run_pipeline.py; stages share experiment state.

from pathlib import Path
import os, sys, subprocess, json, shutil, random, hashlib, csv, time, io, zipfile, signal, math
START = time.time()
DRIVE_URL = 'https://drive.google.com/drive/folders/1FB-CqkslxCJ1a8STSeRqi5re_3qSfA9b'
EXPECTED_IMAGES = 560
LOCAL_SOURCE = '/kaggle/input/datasets/bodashanmukhadatta/aerial-blight/Aerial_Blight' # optional private Kaggle folder or ZIP: /kaggle/input/... 
GROUP_CSV = ''    # optional filename,leaf_id mapping for ALL images
WORK = Path('/kaggle/working/aerial_blight_work')
REPO, RAW, RUNS = WORK/'stylegan2-ada-pytorch', WORK/'raw', WORK/'runs'
RESULT = WORK/'Leaf_GAN_Results'
TRAIN_DIR, TEST_DIR, SYN_DIR = [RESULT/'dataset'/x for x in ('real_train','real_reference','synthetic')]
EVAL, GRAPHS, MODEL = [RESULT/x for x in ('evaluation','graphs','model')]
DATAZIP = WORK/'train_256.zip'
for p in [WORK, RAW, RUNS, TRAIN_DIR, TEST_DIR, SYN_DIR, EVAL, GRAPHS, MODEL]: p.mkdir(parents=True,exist_ok=True)
RES=256; SEED=42; GPU_COUNT=1 # safest: one GPU; 0 = auto (up to 2)
PLUGIN_MODE='auto' # 'auto': try fused CUDA ops; 'reference': native PyTorch fallback
PATCH_REV='v3-ddp-plugin-fix'
REPO_COMMIT='d72cc7d041b42ec8e806021a205ed9349f87c6a4'
BATCH_PER_GPU=4; GAMMA=1.0; AUGPIPE='bg'; MIRROR=1
SOURCE='lsundog256'; RESUME_PKL=''; SELECT_PKL=''
SMOKE_KIMG=1; TRAIN_MAX_KIMG=500; TRAIN_HOURS=6; SESSION_TARGET_HOURS=9; EVAL_RESERVE_HOURS=1.5
SNAP_TICKS=2; N_IMAGES=500; N_CANDIDATES=600; GEN_BATCH=8; GEN_SEED=1000; TRUNCATION=0.7; MIN_STD=3.0
HOLDOUT=0.20; FEATURE_BATCH=16; FID_REPEATS=5; KID_REPEATS=20
os.environ['MAX_JOBS']='2'; os.environ['DNNLIB_CACHE_DIR']=str(WORK/'cache')
# Limit BLAS CPU threads: small-sample FID can otherwise be surprisingly slow.
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='2'
def run(args,cwd=None,timeout=None):
    print(' '.join(map(str,args)),flush=True); subprocess.run(list(map(str,args)),cwd=cwd,check=True,timeout=timeout)
assert PLUGIN_MODE in ('auto','reference')
assert 0<HOLDOUT<.5 and 300<=N_IMAGES<=N_CANDIDATES and RES==256
