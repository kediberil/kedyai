"""Compare CUDA training paths on identical batches without editing a checkpoint."""
import argparse
import statistics
import torch
from torch.utils.data import DataLoader, TensorDataset
from kedyai.model import KedyConfig, KedyLLM
from kedyai.train import build_optimizer


def measure(fused, steps):
    torch.manual_seed(42)
    cfg = KedyConfig.from_preset("nano", vocab_size=4096)
    model = KedyLLM(cfg).cuda().train()
    opt = build_optimizer(model, 0.0002)
    for group in opt.param_groups:
        group["fused"] = fused
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokens = torch.randint(0,4096,(8*steps,257))
    batches = DataLoader(TensorDataset(tokens[:,:-1],tokens[:,1:]),batch_size=8,pin_memory=fused)
    times=[]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(4):
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for x,y in batches:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=dtype):
                _,loss=model(x.cuda(non_blocking=fused),y.cuda(non_blocking=fused))
            if not fused:
                loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        end.record()
        end.synchronize()
        assert torch.isfinite(loss)
        if epoch:
            times.append(8*256*steps*1000/start.elapsed_time(end))
    rate=statistics.median(times)
    print(f"fused={fused} {dtype} {rate:.0f} tokens/s, peak {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")
    return rate


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=20)
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA etkin PyTorch ve NVIDIA GPU gerekli")
    print(torch.__version__,torch.cuda.get_device_name())
    baseline=measure(False,args.steps)
    optimized=measure(True,args.steps)
    print(f"ratio={optimized/baseline:.3f}")
