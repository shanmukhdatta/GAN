# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 3.
# Run through ../run_pipeline.py; stages share experiment state.

def cmd(args,timeout=300): subprocess.run([str(a) for a in args],check=True,timeout=timeout)
if not (REPO/'legacy.py').is_file(): cmd(['git','clone','--depth','1','https://github.com/NVlabs/stylegan2-ada-pytorch.git',REPO])
head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
if head!=REPO_COMMIT:
    cmd(['git','-C',REPO,'fetch','--depth','1','origin',REPO_COMMIT]); cmd(['git','-C',REPO,'checkout','--detach',REPO_COMMIT])
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==REPO_COMMIT
for pkg,mod in [('torch-fidelity','torch_fidelity'),('ninja','ninja')]:
    if importlib.util.find_spec(mod) is None: cmd([sys.executable,'-m','pip','install','-q','--no-deps',pkg])
sys.path.insert(0,str(REPO))
import legacy
from torch_utils.ops import upfirdn2d,bias_act,conv2d_gradfix
# Reference implementations still run on GPU, but do not compile extensions.
upfirdn2d._init=lambda:False; bias_act._init=lambda:False; conv2d_gradfix.enabled=False
with CKPT.open('rb') as f: bundle=legacy.load_network_pkl(f)
G=bundle['G_ema'].eval().requires_grad_(False).to(DEVICE); del bundle
assert G.img_resolution==256 and G.img_channels==3 and G.c_dim==0
@torch.inference_mode()
def generate(seeds,psi):
    z=torch.from_numpy(np.stack([np.random.RandomState(int(s)).randn(G.z_dim) for s in seeds])).float().to(DEVICE)
    c=torch.zeros((len(seeds),0),device=DEVICE)
    x=G(z,c,truncation_psi=float(psi),noise_mode='const')
    if not torch.isfinite(x).all().item(): raise RuntimeError('Non-finite GAN output')
    return (x.permute(0,2,3,1)*127.5+128).clamp(0,255).to(torch.uint8).cpu().numpy()
probe=generate([SEED],1.0); assert probe.shape==(1,256,256,3)
print('Trained EMA generator inference PASSED.')
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
FE=FeatureExtractorInceptionV3('inception-v3-compat',['2048']).eval().to(DEVICE)
@torch.inference_mode()
def extract_batch(arr):
    t=torch.from_numpy(np.ascontiguousarray(arr)).permute(0,3,1,2).contiguous().to(DEVICE)
    x=FE(t)[0].float().cpu().numpy()
    assert x.ndim==2 and x.shape[1]==2048 and np.isfinite(x).all()
    return x
assert extract_batch(probe).shape==(1,2048)
print('Inception feature inference PASSED.')
