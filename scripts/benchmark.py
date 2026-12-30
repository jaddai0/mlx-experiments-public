"""Small paired operation tests on generated data. Run on an idle Metal device."""
from time import perf_counter
start = perf_counter()
import json
import os
import statistics as stats

import mlx.core as mx
import mlx.optimizers as optim
from mlx_experiments import adamw_ema, lora_merge, qk_norm_rope, moss_ops


def bench(label, baseline, candidate, rounds=10):
    def timed(fn):
        mx.synchronize()
        t = perf_counter()
        y = fn()
        if y is None:
            raise RuntimeError(f'{label} did not dispatch')
        mx.eval(y)
        mx.synchronize()
        return 1000*(perf_counter()-t), y

    left, a = timed(baseline)
    right, b = timed(candidate)
    errors = [float(mx.max(mx.abs(x.astype(mx.float32)-y.astype(mx.float32))).item())
              for x,y in zip(a,b,strict=True)]
    assert all(mx.isfinite(v).all().item() for v in (*a,*b))
    paired = []
    for i in range(rounds):
        calls = (baseline,candidate) if i%2==0 else (candidate,baseline)
        row = [timed(f)[0] for f in calls]
        paired.append(row if i%2==0 else row[::-1])
    return dict(label=label, first_call_ms=[left, right], max_absolute_errors=errors,
                warm_median_ms=list(map(stats.median,zip(*paired))), warm_pairs_ms=paired)


def main():
    if mx.default_device()!=mx.gpu or not mx.metal.is_available():
        raise RuntimeError('Metal required')
    mx.random.seed(10)
    os.environ['MFLUX_LORA_MERGE']='1'
    w = mx.random.normal((1024,1024)).astype(mx.bfloat16)
    a = mx.random.normal((1024,17))*.03
    b = mx.random.normal((17,1024))*.03
    q = mx.random.normal((1,512,2048)).astype(mx.bfloat16)
    k = mx.random.normal(q.shape).astype(q.dtype)
    norm = mx.ones((128,),q.dtype)
    phase = mx.random.normal((1,512,64))
    rope = mx.concatenate([mx.sin(phase),mx.cos(phase)],axis=-1)
    params = {'w':w.astype(mx.float32)}
    grad = {'w':mx.random.normal(w.shape)}
    opt = optim.AdamW(learning_rate=1e-4,bias_correction=True)
    opt.init(params)
    mx.eval(w,a,b,q,k,norm,rope,params,grad,opt.state)
    def step(fused):
        # Fresh state per call. Time the same state construction in both arms.
        o = optim.AdamW(learning_rate=1e-4,bias_correction=True)
        o.init(params)
        if fused:
            res = adamw_ema.try_update(o,grad,params,params.copy(),decay=.99,max_norm=1.)
            p,ema = res.parameters['w'],res.ema['w']
        else:
            p = o.apply_gradients(optim.clip_grad_norm(grad,1.)[0],params)['w']
            ema = .99*params['w']+.01*p
        return p,ema,o.state['w']['m'],o.state['w']['v']
    def rotate(mode):
        return qk_norm_rope.qk_norm_rope(q,k,norm,norm,rope,heads=16,eps=1e-6,backend=mode)
    def gate():
        h,g = mx.split(q,2,axis=-1)
        return ((4*mx.tanh(g/4))*mx.sigmoid(g)*(25*mx.tanh(h/25)),)
    setup = perf_counter()-start
    trials = [
        bench('AdamW including initialization',lambda:step(False),lambda:step(True)),
        bench('FP32 frozen merge',lambda:(w.astype(mx.float32)+.5*(b.T@a.T),),
              lambda:(lora_merge.try_merge(w,a,b,.5,mx.float32,saturate=False),)),
        bench('QK ops versus Metal',lambda:rotate('ops'),lambda:rotate('metal')),
        bench('SITU',gate,lambda:(moss_ops.situ(q),)),
    ]
    print(json.dumps(dict(device=mx.device_info()['device_name'],mlx=mx.__version__,
                          setup_s=setup,total_s=perf_counter()-start,trials=trials),indent=2))


if __name__=='__main__':
    main()
