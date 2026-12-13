# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 1.
# Run through ../run_pipeline.py; stages share experiment state.

from pathlib import Path
import os, sys, time, json, shutil, zipfile, hashlib, subprocess, importlib.util, random, traceback
START=time.time()
PREVIOUS_OUTPUT = '' # optional exact path to Leaf_GAN_Results.zip OR unpacked Leaf_GAN_Results folder; auto-discover if blank
TARGET=300
PSIS=(0.70,0.85,1.00,1.10)
ABLATION_N=200
POOL_N=1200
EXTRA_N=800 # additional candidates from second-ranked setting only if any group is short
SEED=42; ABLATION_SEED=1000; POOL_SEED=10000; EXTRA_SEED=20000
GEN_BATCH=8; FEATURE_BATCH=16; MIN_STD=3.0; MIN_THUMB_MAE=.008
MATCH_N_MAX=100; METRIC_REPEATS=5
INCLUDE_MODEL=True; INCLUDE_REAL_IMAGES=True
REPO_COMMIT='d72cc7d041b42ec8e806021a205ed9349f87c6a4'
ROOT=Path('/kaggle/working/aerial_blight_sampling_v2'); ROOT.mkdir(parents=True,exist_ok=True)
RESULT=ROOT/'submission'; SCRATCH=ROOT/'candidates'; REPO=ROOT/'stylegan2-ada-pytorch'
# Remove only this notebook's own generated folders on rerun.
for p in (RESULT,SCRATCH):
    if p.exists(): shutil.rmtree(p)
    p.mkdir(parents=True)
EVAL=RESULT/'evaluation'; GRAPHS=RESULT/'graphs'; SYN=RESULT/'dataset'/'synthetic'; EVIDENCE=RESULT/'previous_pilot_evidence'
for p in (EVAL,GRAPHS,SYN,EVIDENCE): p.mkdir(parents=True,exist_ok=True)
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[name]='2'
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from PIL import Image, ImageOps
from tqdm.auto import tqdm
from IPython.display import display, FileLink
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
assert torch.cuda.is_available(), 'Enable a Kaggle GPU accelerator before running.'
DEVICE=torch.device('cuda:0'); torch.set_num_threads(2)
print('GPU:',torch.cuda.get_device_name(0),'Torch:',torch.__version__)
print('No GAN training in this notebook.')
assert TARGET%3==0 and POOL_N>0 and EXTRA_N>0
