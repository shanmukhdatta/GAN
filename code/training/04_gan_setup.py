# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 4.
# Run through ../run_pipeline.py; stages share experiment state.

if not (REPO/'train.py').is_file():
    run(['git','clone','--depth','1','https://github.com/NVlabs/stylegan2-ada-pytorch.git',REPO],timeout=300)
head=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
if head!=REPO_COMMIT:
    run(['git','-C',REPO,'fetch','--depth','1','origin',REPO_COMMIT],timeout=180)
    run(['git','-C',REPO,'checkout','--detach',REPO_COMMIT],timeout=60)
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==REPO_COMMIT
print('Pinned NVIDIA commit:',REPO_COMMIT)
# Fix the exact PyTorch 2.11 error observed in the Kaggle smoke log.
# Modern torch.utils.data.Sampler no longer takes a dataset in __init__.
sampler_path = REPO / 'torch_utils/misc.py'
sampler_text = sampler_path.read_text()
old_sampler = 'super().__init__(dataset)'
new_sampler = 'super().__init__()  # LEAF_MODERN_SAMPLER'
if old_sampler in sampler_text:
    assert sampler_text.count(old_sampler) == 1, 'Unexpected upstream sampler implementation.'
    sampler_text = sampler_text.replace(old_sampler, new_sampler, 1)
    sampler_path.write_text(sampler_text)
else:
    assert new_sampler in sampler_text or 'super().__init__()' in sampler_text, 'Inspect upstream InfiniteSampler constructor.'
print('InfiniteSampler compatibility patch ready.', flush=True)
# Test the actual repository sampler, including two independent ranks.
run([sys.executable, '-c', "import itertools; from torch_utils.misc import InfiniteSampler; d=list(range(32)); a=list(itertools.islice(InfiniteSampler(d,rank=0,num_replicas=2,seed=42),16)); b=list(itertools.islice(InfiniteSampler(d,rank=1,num_replicas=2,seed=42),16)); assert len(a)==len(b)==16 and all(0<=int(i)<32 for i in a+b); print('InfiniteSampler test: OK (two ranks)')"], cwd=REPO, timeout=60)
import torch, numpy as np, PIL
print('Torch:',torch.__version__,'CUDA:',torch.version.cuda,'NumPy:',np.__version__)
assert torch.cuda.is_available(), 'Enable Kaggle GPU and restart session.'
GPU_COUNT=GPU_COUNT or (2 if torch.cuda.device_count()>=2 else 1)
assert GPU_COUNT in (1,2) and torch.cuda.device_count()>=GPU_COUNT
for i in range(GPU_COUNT):
    p=torch.cuda.get_device_properties(i); print(i,p.name,round(p.total_memory/2**30,1),'GiB')
# Modern torch C++ extension loader returns the module object directly.
# The old code discards it and tries importlib.import_module(), which failed in the uploaded run.
p=REPO/'torch_utils/custom_ops.py'; t=p.read_text()
if 'LEAF_PLUGIN_RETURN' not in t:
    old='torch.utils.cpp_extension.load(name=module_name,'
    assert t.count(old)==2 and '        module = importlib.import_module(module_name)' in t
    t=t.replace(old,'module = torch.utils.cpp_extension.load(name=module_name,')
    t=t.replace('        module = importlib.import_module(module_name)','        assert module is not None  # LEAF_PLUGIN_RETURN')
    p.write_text(t)
# Use the upstream reference implementation when necessary; never retry failed compilation per operation.
for name in ('upfirdn2d','bias_act'):
    p=REPO/f'torch_utils/ops/{name}.py'; t=p.read_text()
    if 'LEAF_PLUGIN_POLICY' not in t:
        old='    global _inited, _plugin\n    if not _inited:\n'
        assert old in t
        t=t.replace(old,"    global _inited, _plugin\n    if os.environ.get('LEAF_FORCE_REFERENCE') == '1':\n        return False  # LEAF_PLUGIN_POLICY\n    if not _inited:\n",1)
        if name=='upfirdn2d':
            old="    if not _inited:\n        sources = ['upfirdn2d.cpp', 'upfirdn2d.cu']"
            assert old in t
            t=t.replace(old,"    if not _inited:\n        _inited = True\n        sources = ['upfirdn2d.cpp', 'upfirdn2d.cu']",1)
        p.write_text(t)
# Match the modern convolution fallback already observed in the uploaded logs.
# Suppress repeated obsolete-version warning only; do not suppress real exceptions.
p=REPO/'torch_utils/ops/conv2d_gradfix.py'; t=p.read_text()
if 'LEAF_NATIVE_CONV' not in t:
    old="    warnings.warn(f'conv2d_gradfix not supported on PyTorch {torch.__version__}. Falling back to torch.nn.functional.conv2d().')"
    assert old in t
    t=t.replace(old,'    # LEAF_NATIVE_CONV: modern PyTorch uses its native differentiable convolution.')
    p.write_text(t)
# Explicitly synchronize all model parameters and buffers after rank 0 loads the checkpoint.
# Keep the original DDP consistency assertion enabled (do not ignore noise_const).
p=REPO/'training/training_loop.py'; t=p.read_text()
if 'LEAF_SYNC_PRETRAINED' not in t:
    old='    # Print network summary tables.'
    assert old in t
    t=t.replace(old,"""    # LEAF_SYNC_PRETRAINED: DDP has broadcast_buffers=False. Sync once at initialization.
    if num_gpus > 1:
        with torch.no_grad():
            for model in (G, D, G_ema):
                for tensor in list(model.parameters()) + list(model.buffers()):
                    if tensor.numel():
                        torch.distributed.broadcast(tensor, src=0)
        if rank == 0: print('Initial pretrained parameters and buffers synchronized.', flush=True)

    # Print network summary tables.""",1)
    p.write_text(t)
# Target the actual GPU architecture; avoid compiling unnecessary architectures.
os.environ['TORCH_CUDA_ARCH_LIST']=';'.join(sorted({'.'.join(map(str,torch.cuda.get_device_capability(i))) for i in range(GPU_COUNT)}))
print('CUDA architecture list:',os.environ['TORCH_CUDA_ARCH_LIST'])

# Keep this patch local to the downloaded repository. It is idempotent.
patch=REPO/'torch_utils/ops/grid_sample_gradfix.py'
s=patch.read_text()
if 'LEAF_MODERN_GRID' not in s:
    a=s.index('def _should_use_custom_op():'); b=s.index('class _GridSample2dForward',a)
    s=s[:a]+"def _should_use_custom_op():\n    return enabled  # LEAF_MODERN_GRID\n\n"+s[b:]
    old="op = torch._C._jit_get_operation('aten::grid_sampler_2d_backward')"
    assert old in s and 'op(grad_output, input, grid, 0, 0, False)' in s, 'Upstream changed; inspect compatibility patch.'
    s=s.replace(old,'op = torch.ops.aten.grid_sampler_2d_backward.default')
    s=s.replace('op(grad_output, input, grid, 0, 0, False)','op(grad_output, input, grid, 0, 0, False, [True, True])')
    patch.write_text(s)
# Real CUDA double-gradient check for the patched op, in an isolated subprocess.
run([sys.executable,'-c',"import torch; from torch_utils.ops import grid_sample_gradfix as g; g.enabled=True; x=torch.randn(1,3,8,8,device='cuda',requires_grad=True); grid=torch.nn.functional.affine_grid(torch.eye(2,3,device='cuda')[None],x.shape,align_corners=False); y=g.grid_sample(x,grid); a=torch.autograd.grad(y.square().sum(),x,create_graph=True)[0]; b=torch.autograd.grad(a.square().sum(),x)[0]; assert torch.isfinite(b).all(); print('CUDA second-order gradient: OK')"],cwd=REPO)
# Try the actual fused ops (including double backward), with a bounded native fallback.
# Run this in an isolated subprocess, so the notebook's main process does not cache failed plugins.
probe = r"""
import torch
from torch_utils.ops import upfirdn2d, bias_act, conv2d_gradfix
conv2d_gradfix.enabled=True
x=torch.randn(2,4,12,12,device='cuda',requires_grad=True)
w=torch.randn(4,4,3,3,device='cuda',requires_grad=True)
b=torch.randn(4,device='cuda',requires_grad=True)
f=upfirdn2d.setup_filter([1,3,3,1],device=x.device)
y=conv2d_gradfix.conv2d(x,w,padding=1)
y=upfirdn2d.upfirdn2d(y,f,up=2,down=2,padding=1)
y=bias_act.bias_act(y,b,act='lrelu')
a=torch.autograd.grad(y.square().mean(),x,create_graph=True)[0]
g=torch.autograd.grad(a.square().mean(),(x,w),allow_unused=False)
assert all(torch.isfinite(z).all().item() for z in (y,a,*g))
torch.cuda.synchronize()
print('KERNEL_TEST_OK fused_upfirdn='+str(upfirdn2d._plugin is not None)+' fused_bias='+str(bias_act._plugin is not None),flush=True)
"""
def kernel_probe(force_reference):
    env=dict(os.environ,LEAF_FORCE_REFERENCE='1' if force_reference else '0')
    try:
        r=subprocess.run([sys.executable,'-u','-c',probe],cwd=REPO,env=env,capture_output=True,text=True,timeout=600 if not force_reference else 120)
        log=r.stdout+'\n'+r.stderr; ok=r.returncode==0 and 'KERNEL_TEST_OK' in log
    except subprocess.TimeoutExpired as e:
        log='Kernel probe timed out. '+str(e); ok=False
    (EVAL/('cuda_reference_probe.txt' if force_reference else 'cuda_fused_probe.txt')).write_text(log)
    print(log[-5000:],flush=True)
    return ok,log
fused_ok=False
if PLUGIN_MODE=='auto':
    ok,log=kernel_probe(False)
    fused_ok=ok and 'fused_upfirdn=True fused_bias=True' in log
if not fused_ok:
    print('Using native PyTorch reference ops: fused plugin not selected or probe did not pass.',flush=True)
    os.environ['LEAF_FORCE_REFERENCE']='1'
    ok,_=kernel_probe(True)
    assert ok,'Native CUDA operator preflight failed. Inspect evaluation/cuda_reference_probe.txt; do not start training.'
    KERNEL_BACKEND='native_reference'
else:
    os.environ['LEAF_FORCE_REFERENCE']='0'
    KERNEL_BACKEND='fused_cuda'
print('CUDA kernel preflight PASSED:',KERNEL_BACKEND,flush=True)

# Smaller 8x8 preview grids, 2-kimg maintenance ticks, cooperative time stop and atomic snapshots.
patch=REPO/'training/training_loop.py'; s=patch.read_text()
if 'LEAF_TIME_BUDGET' not in s:
    old='        # Check for abort.'
    assert old in s
    s=s.replace(old, """        # LEAF_TIME_BUDGET: rank 0 decides, all ranks save/exit consistently.
        deadline = float(os.environ.get('LEAF_DEADLINE', 'inf'))
        stop = torch.tensor([int(rank == 0 and time.time() >= deadline)], device=device)
        if num_gpus > 1:
            torch.distributed.broadcast(stop, src=0)
        if bool(stop.item()):
            done = True
            if rank == 0: print('Time budget reached; saving final snapshot.', flush=True)
        # Check for abort.""")
    s=s.replace('7680 // training_set.image_shape[2], 7, 32','2048 // training_set.image_shape[2], 4, 8')
    s=s.replace('4320 // training_set.image_shape[1], 4, 32','2048 // training_set.image_shape[1], 4, 8')
    s=s.replace('kimg_per_tick           = 4,','kimg_per_tick           = 2,')
    old="                with open(snapshot_pkl, 'wb') as f:\n                    pickle.dump(snapshot_data, f)"
    assert old in s
    s=s.replace(old,"                with open(snapshot_pkl + '.tmp', 'wb') as f:\n                    pickle.dump(snapshot_data, f)\n                os.replace(snapshot_pkl + '.tmp', snapshot_pkl)")
    patch.write_text(s)
SOURCE_URLS={
 'lsundog256':'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/lsundog-res256-paper256-kimg100000-noaug.pkl',
 'ffhq256':'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/transfer-learning-source-nets/ffhq-res256-mirror-paper256-noaug.pkl',
}
source=RESUME_PKL or SOURCE_URLS.get(SOURCE,SOURCE)
assert source.startswith('https://') or Path(source).is_file(), 'Checkpoint not found.'
sys.path.insert(0,str(REPO)) if str(REPO) not in sys.path else None
import dnnlib, legacy
from torch_utils import misc
if source.startswith('https://'):
    checkpoint_cache=WORK/'cache'; checkpoint_cache.mkdir(exist_ok=True)
    cached=checkpoint_cache/(hashlib.sha256(source.encode()).hexdigest()[:16]+'.pkl')
    if not cached.is_file():
        downloader="import requests,sys,os; url,p=sys.argv[1:]; r=requests.get(url,stream=True,timeout=(15,60)); r.raise_for_status(); f=open(p+'.tmp','wb'); [f.write(b) for b in r.iter_content(1048576) if b]; f.close(); os.replace(p+'.tmp',p)"
        run([sys.executable,'-c',downloader,source,cached],timeout=600)
    source=str(cached)
with open(source,'rb') as f: pretrained=legacy.load_network_pkl(f)
for key in ['G','D','G_ema']:
    net=pretrained[key]
    assert net.img_resolution==RES and net.img_channels==3 and net.c_dim==0,(key,net.img_resolution,net.c_dim)
print('Checkpoint verified:',source)
# Check matching tensor names and shapes for paper256, avoiding accidental partial weight copies.
from training.networks import Generator, Discriminator
expected_G=Generator(z_dim=512,c_dim=0,w_dim=512,img_resolution=RES,img_channels=3,mapping_kwargs={'num_layers':8},synthesis_kwargs={'channel_base':16384,'channel_max':512})
expected_D=Discriminator(c_dim=0,img_resolution=RES,img_channels=3,channel_base=16384,channel_max=512)
for key,expected in [('G',expected_G),('D',expected_D),('G_ema',expected_G)]:
    actual=dict(misc.named_params_and_buffers(pretrained[key])); target=dict(misc.named_params_and_buffers(expected))
    bad=[n for n,t in target.items() if n not in actual or actual[n].shape!=t.shape]
    assert not bad, f'{key} architecture mismatch: {bad[:10]}'
del pretrained,net,expected_G,expected_D,actual,target,expected
print('Generator and discriminator tensor shapes match paper256.')
