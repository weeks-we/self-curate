"""Streaming CountSketch on the gradient device, with immutable warmup Adam moments.

CountSketch is an explicit engineering approximation to the paper's dense Rademacher projection.
Adam transform follows official NICE code (epsilon INSIDE sqrt, no bias correction).
"""
def project(parameters,dimension,seed,epsilon,*,moments=None,betas=(.9,.999),chunk=4194304):
    import torch,math
    if dimension<1 or dimension&(dimension-1):raise ValueError('GPU CountSketch dimension must be a power of two')
    device=parameters[0][1].device
    # Strict mode selects deterministic CUDA scatter kernels, or raises if unsupported.
    # Keep large gradient coordinates on GPU; never transfer every coordinate to CPU.
    torch.use_deterministic_algorithms(True)
    raw=torch.zeros(dimension,device=device,dtype=torch.float64);adam=torch.zeros_like(raw)
    norm2=torch.zeros((),device=device,dtype=torch.float64);offset=0
    def logical(x,n):return (x>>n)&((1<<(64-n))-1)
    def signed(x):return x if x<2**63 else x-2**64
    for name,p in parameters:
        if p.grad is None:
            offset+=p.numel();continue
        flat=p.grad.detach().reshape(-1)
        state=None if moments is None else moments.get(name)
        if moments is not None and (state is None or state['exp_avg'].shape!=p.shape or state['exp_avg_sq'].shape!=p.shape):
            raise ValueError('Missing or mismatched warmup moments: '+name)
        for start in range(0,p.numel(),chunk):
            g=flat[start:start+chunk].to(torch.float64)
            norm2+=g.square().sum()
            idx=torch.arange(offset+start,offset+start+g.numel(),device=device,dtype=torch.int64)
            bits=idx+signed((seed+0x9E3779B97F4A7C15)%(2**64))
            bits=(bits^logical(bits,30))*signed(0xBF58476D1CE4E5B9)
            bits=(bits^logical(bits,27))*signed(0x94D049BB133111EB)
            bits=bits^logical(bits,31)
            buckets=bits&(dimension-1);signs=torch.where(bits>=0,1.,-1.)
            if state is None:m=torch.zeros_like(g);v=torch.zeros_like(g)
            else:
                m=state['exp_avg'].reshape(-1)[start:start+g.numel()].to(device=device,dtype=torch.float64)
                v=state['exp_avg_sq'].reshape(-1)[start:start+g.numel()].to(device=device,dtype=torch.float64)
            transformed=(betas[0]*m+(1-betas[0])*g)/torch.sqrt(betas[1]*v+(1-betas[1])*g.square()+epsilon)
            raw.scatter_add_(0,buckets,g*signs);adam.scatter_add_(0,buckets,transformed*signs)
        offset+=p.numel()
    norm=math.sqrt(float(norm2))
    if not math.isfinite(norm):raise ValueError('Nonfinite gradient norm')
    if not torch.isfinite(raw).all() or not torch.isfinite(adam).all():raise ValueError('Nonfinite sketch')
    return raw.cpu().numpy(),adam.cpu().numpy(),norm
