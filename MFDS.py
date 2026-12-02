"""Basic MFDS-PINN implementation for nondimensional two-dimensional wakes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from torch import nn


def grad(q, x):
    """Differentiate one scalar per independent batch sample."""
    return torch.autograd.grad(q.sum(), x, create_graph=True, retain_graph=True)[0]


def lhs_sample(n, low, high, rng):
    u = (rng.random((n, len(low))) + np.arange(n)[:, None]) / n
    return low + np.column_stack([u[rng.permutation(n), j] for j in range(len(low))]) * (high - low)


class CausalSelfAttention(nn.Module):
    """Explicit attention operations support higher-order automatic differentiation."""
    def __init__(self, d_model=16, n_heads=2, masked=True):
        super().__init__()
        if d_model % n_heads:
            raise ValueError('Embedding dimension must be divisible by the number of heads.')
        self.n_heads, self.head_dim, self.masked = n_heads, d_model // n_heads, masked
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if self.masked:
            mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(mask, float('-inf'))
        return self.proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d))


class DecoderBlock(nn.Module):
    """Residual attention and feed-forward block, with post-normalization."""
    def __init__(self, d_model=16, n_heads=2, ff_width=128, masked=True):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, masked)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_width), nn.GELU(), nn.Linear(ff_width, d_model))

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.ff(x))


class WindowedMFDS(nn.Module):
    """Shared-coordinate windows; only the final token represents the target state."""
    def __init__(self, input_min, input_max, dt, *, window_size=12, thermal=True,
                 geometry='circle', radius=0.5, center=(0., 0.), sigma=0.5,
                 d_model=16, n_heads=2, num_layers=2, ff_width=128,
                 out_width=256, frequencies=64, masked=True):
        super().__init__()
        if dt <= 0 or window_size < 1 or radius <= 0:
            raise ValueError('dt, window size and obstacle radius must be positive.')
        lo, hi = torch.as_tensor(input_min, dtype=torch.float32), torch.as_tensor(input_max, dtype=torch.float32)
        if lo.shape != (3,) or hi.shape != (3,) or not torch.all(hi > lo):
            raise ValueError('Coordinate bounds must have three strictly increasing ranges.')
        self.register_buffer('input_min', lo)
        self.register_buffer('input_max', hi)
        self.register_buffer('fourier_matrix', torch.randn(frequencies, 3) * sigma)
        self.register_buffer('offsets', torch.arange(1-window_size, 1, dtype=torch.float32) * dt)
        self.register_buffer('center', torch.tensor(center, dtype=torch.float32))
        self.thermal, self.geometry, self.radius = thermal, geometry, radius
        self.fourier_linear = nn.Linear(2 * frequencies, d_model)
        self.pos_linear = nn.Linear(3, d_model)
        self.geo_linear = nn.Linear(3, d_model) if geometry != 'none' else None
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, ff_width, masked) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(d_model, out_width), nn.Tanh(),
                                  nn.Linear(out_width, out_width), nn.Tanh(),
                                  nn.Linear(out_width, out_width), nn.Tanh(),
                                  nn.Linear(out_width, 6 if thermal else 5))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def embed(self, windows):
        z = (windows - self.input_min) / (self.input_max - self.input_min)
        phase = 2 * math.pi * (z @ self.fourier_matrix.T)
        h = self.fourier_linear(torch.cat((phase.sin(), phase.cos()), -1)) + self.pos_linear(z)
        if self.geo_linear is not None:
            xy = windows[..., :2] - self.center
            # Geometry is evaluated in physical nondimensional coordinates, not min-max coordinates.
            radial = (xy.square().sum(-1, keepdim=True) + 1e-12).sqrt()
            r = radial if self.geometry == 'circle' else xy.abs().amax(-1, keepdim=True)
            decay = (-2 * (r - self.radius).clamp_min(0)).exp()
            h = h + self.geo_linear(torch.cat((decay, decay * xy / radial), -1))
        return h

    def forward(self, xyt):
        # Build every token from the same differentiable target coordinates.
        xy = xyt[:, None, :2].expand(-1, self.offsets.numel(), -1)
        t = xyt[:, None, 2:3] + self.offsets[None, :, None]
        h = self.embed(torch.cat((xy, t), -1))
        for block in self.blocks:
            h = block(h)
        return self.head(h[:, -1])


def mixed_fields(model, xyt):
    raw = model(xyt)
    psi, p = raw[:, 0:1], raw[:, 1:2]
    gp = grad(psi, xyt)
    u, v = gp[:, 1:2], -gp[:, 0:1]
    if model.thermal:
        theta, s11, s22, s12 = raw[:, 2:].split(1, -1)
        fields = torch.cat((u, v, p, theta), -1)
    else:
        theta = None
        s11, s22, s12 = raw[:, 2:].split(1, -1)
        fields = torch.cat((u, v, p), -1)
    return fields, (u, v, p, theta, s11, s22, s12)


def residuals(model, xyt, reynolds, prandtl, richardson):
    _, (u, v, p, theta, s11, s22, s12) = mixed_fields(model, xyt)
    ux, uy, ut = grad(u, xyt).split(1, -1)
    vx, vy, vt = grad(v, xyt).split(1, -1)
    g11, g22, g12 = grad(s11, xyt), grad(s22, xyt), grad(s12, xyt)
    ru = ut + u * ux + v * uy - g11[:, 0:1] - g12[:, 1:2]
    rv = vt + u * vx + v * vy - g12[:, 0:1] - g22[:, 1:2]
    if theta is not None:
        rv = rv - richardson * theta
    res = [ru, rv, s11 + p - 2 * ux / reynolds,
           s22 + p - 2 * vy / reynolds, s12 - (uy + vx) / reynolds,
           p + 0.5 * (s11 + s22)]
    if theta is not None:
        tx, ty, tt = grad(theta, xyt).split(1, -1)
        res.append(tt + u * tx + v * ty - (grad(tx, xyt)[:, 0:1] + grad(ty, xyt)[:, 1:2]) / (reynolds * prandtl))
    return torch.cat(res, -1)


def load_data(path, thermal):
    """Read MAT or NPZ rows [x,y,t,p,u,v,(theta)] in any row order."""
    if Path(path).suffix.lower() == '.mat':
        data = sio.loadmat(path)
    else:
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
    full = np.asarray(data['full'], dtype=np.float32)
    ncol = 7 if thermal else 6
    if full.ndim != 2 or full.shape[1] != ncol or not np.isfinite(full).all():
        raise ValueError(f'full must be a finite N x {ncol} array.')
    # Group by spatial coordinate and time, without relying on MATLAB row layout.
    xy, inv = np.unique(full[:, :2], axis=0, return_inverse=True)
    times, ti = np.unique(full[:, 2], return_inverse=True)
    order = np.lexsort((ti, inv))
    if len(full) != len(xy) * len(times) or not np.array_equal(ti[order], np.tile(np.arange(len(times)), len(xy))) or not np.array_equal(inv[order], np.repeat(np.arange(len(xy)), len(times))):
        raise ValueError('A complete common spatial grid at each snapshot is required.')
    fields = full[order][:, [4, 5, 3] + ([6] if thermal else [])].reshape(len(xy), len(times), -1)
    return xy, times, fields, data


def fluid_mask(xy, geometry, radius, center):
    q = xy - np.asarray(center)
    if geometry == 'none':
        return np.ones(len(xy), dtype=bool)
    r = np.linalg.norm(q, axis=1) if geometry == 'circle' else np.max(np.abs(q), axis=1)
    return r > radius


def sample_pde(xy, times, n, geometry, radius, center, rng):
    low, high = xy.min(0), xy.max(0)
    blocks = []
    for t in times:
        points = lhs_sample(n, low, high, rng)
        # Replace points that fall inside the solid. The accepted set is not an exact LHS.
        bad = ~fluid_mask(points, geometry, radius, center)
        while bad.any():
            points[bad] = rng.uniform(low, high, size=(bad.sum(), 2))
            bad = ~fluid_mask(points, geometry, radius, center)
        blocks.append(np.column_stack((points, np.full(n, t))))
    return np.concatenate(blocks).astype(np.float32)


def boundary_loss(model, rows, device):
    """Rows: x,y,t,field,derivative,target. Fields: u,v,p,theta; derivative: 0=value,1=dx,2=dy."""
    coords = torch.as_tensor(rows[:, :3], device=device).requires_grad_(True)
    fields, _ = mixed_fields(model, coords)
    errors = []
    for f in np.unique(rows[:, 3]).astype(int):
        for d in np.unique(rows[rows[:, 3] == f, 4]).astype(int):
            pick = torch.as_tensor((rows[:, 3] == f) & (rows[:, 4] == d), device=device)
            q = fields[:, f:f+1]
            if d:
                q = grad(q, coords)[:, d-1:d]
            target = torch.as_tensor(rows[pick.cpu().numpy(), 5:6], device=device)
            errors.append((q[pick] - target).square().sum())
    return sum(errors) / len(rows)


def relative_errors(truth, pred):
    err = pred.astype(np.float64) - truth.astype(np.float64)
    truth = truth.astype(np.float64)
    d1, d2 = np.abs(truth).sum(0), np.linalg.norm(truth, axis=0)
    if (d1 == 0).any() or (d2 == 0).any():
        raise ValueError('Relative error undefined for an identically zero reference field.')
    a, b = np.abs(err).sum(0) / d1, np.linalg.norm(err, axis=0) / d2
    return a, b


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    thermal = not args.isothermal
    xy, times, values, data = load_data(args.data, thermal)
    valid = fluid_mask(xy, args.geometry, args.radius, args.center)
    xy, values = xy[valid], values[valid]
    if len(times) < args.window_size + 1 or not np.allclose(np.diff(times), np.diff(times)[0], rtol=1e-4, atol=1e-6):
        raise ValueError('Uniform snapshots and at least one full training window plus the test snapshot are required.')
    dt = float(times[1] - times[0])
    eligible = times[args.window_size-1:]
    train_times = eligible[:-1]
    if args.sensor_source == 'provided':
        rows = np.asarray(data['supervised'], dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != (7 if thermal else 6) or not np.isfinite(rows).all():
            raise ValueError('Invalid supervised array.')
        coords = rows[:, :3]
        keep = np.isin(coords[:, 2], train_times) & fluid_mask(coords[:, :2], args.geometry, args.radius, args.center)
        train_x, train_y = coords[keep], rows[keep][:, [4,5,3] + ([6] if thermal else [])]
        sensors, counts = np.unique(train_x[:, :2], axis=0, return_counts=True)
        if not len(sensors) or not np.all(counts == len(train_times)) or len(np.unique(train_x, axis=0)) != len(train_x):
            raise ValueError('Provided sensors must be fixed and observed once at every eligible training time.')
    else:
        candidate = np.arange(len(xy))
        if args.observation_window:
            x0,x1,y0,y1 = args.observation_window
            candidate = candidate[(xy[:,0]>=x0)&(xy[:,0]<=x1)&(xy[:,1]>=y0)&(xy[:,1]<=y1)]
        if len(candidate) < args.sensors:
            raise ValueError('Not enough fluid points in the observation window.')
        ids = rng.choice(candidate, args.sensors, replace=False)
        sensors = xy[ids]
        train_x = np.column_stack((np.repeat(sensors, len(train_times), axis=0), np.tile(train_times, len(ids))))
        train_y = values[ids, args.window_size-1:-1].reshape(len(train_x), -1)
    assert len(train_x) and np.all(train_x[:,2] < times[-1])
    pde = sample_pde(xy, eligible, args.pde_points, args.geometry, args.radius, args.center, rng)
    bc = None
    if 'boundary' in data:
        bc = np.asarray(data['boundary'], dtype=np.float32)
        if bc.ndim != 2 or bc.shape[1] != 6 or not np.isfinite(bc).all():
            raise ValueError('boundary must be a finite N x 6 array.')
        if not np.isin(bc[:,3], np.arange(4 if thermal else 3)).all() or not np.isin(bc[:,4], [0,1,2]).all():
            raise ValueError('Invalid boundary field or derivative index.')
        bc = bc[np.isin(bc[:,2], eligible)]
        if not len(bc) or not np.all(np.isin(eligible, bc[:,2])):
            raise ValueError('Boundary constraints must cover all eligible target times, including the final time.')
    elif not args.no_bc:
        raise ValueError('Supply boundary rows, or explicitly select --no-bc for a local wake demonstration.')
    if args.no_bc:
        bc = None
    lo = np.r_[xy.min(0), times[0]]
    hi = np.r_[xy.max(0), times[-1]]
    model = WindowedMFDS(lo, hi, dt, thermal=thermal, geometry=args.geometry, radius=args.radius,
                         center=args.center, window_size=args.window_size, sigma=args.sigma).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Four cosine cycles with relative lengths 1:2:4:8, as in the proof figure.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(1, args.steps//15), T_mult=2, eta_min=1e-6)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config = {**vars(args), 'dt':dt, 'parameters':count, 'eligible_times':eligible.tolist(), 'actual_sensors':len(sensors), 'boundary_enabled':bc is not None, 'input_min':lo.tolist(), 'input_max':hi.tolist()}
    (out/'config.json').write_text(json.dumps(config, indent=2))
    np.save(out/'sensor_xy.npy', sensors)
    def batch(n, size):
        return rng.choice(n, min(n,size), replace=False)
    print(f'Parameters: {count}; sensors: {len(sensors)}; device: {device}')
    with (out/'loss.csv').open('w') as log:
        log.write('step,lr,total,pde,bc,data\n')
        for step in range(args.steps):
            ix = batch(len(train_x), args.batch_size)
            gx = torch.as_tensor(pde[batch(len(pde), args.batch_size)], device=device).requires_grad_(True)
            dx = torch.as_tensor(train_x[ix], device=device).requires_grad_(True)
            dy = torch.as_tensor(train_y[ix], device=device)
            pred, _ = mixed_fields(model, dx)
            ld = (pred-dy).square().sum(-1).mean()
            lg = residuals(model, gx, args.reynolds, args.prandtl, args.richardson).square().sum(-1).mean()
            lb = boundary_loss(model, bc[batch(len(bc), args.batch_size)], device) if bc is not None else lg.new_zeros(())
            loss = lg + 5*lb + 10*ld
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss at step {step+1}.')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            lr = opt.param_groups[0]['lr']
            scheduler.step()
            log.write(f'{step+1},{lr},{loss.item()},{lg.item()},{lb.item()},{ld.item()}\n')
            if (step+1) % args.log_interval == 0 or step == 0:
                print(f'Step {step+1}: loss={loss.item():.6g}')
    # Fixed final checkpoint; full-field labels never select the model.
    torch.save({'model':model.state_dict(), 'config':config}, out/'model.pt')
    model.eval()
    test_x = np.column_stack((xy, np.full(len(xy), times[-1], dtype=np.float32)))
    pred = []
    for chunk in np.array_split(test_x, math.ceil(len(test_x)/args.batch_size)):
        with torch.enable_grad():
            x = torch.as_tensor(chunk, device=device).requires_grad_(True)
            f, _ = mixed_fields(model, x)
            pred.append(f.detach().cpu().numpy())
    pred = np.concatenate(pred)
    truth = values[:,-1]
    a,b = relative_errors(truth,pred)
    names = ['u','v','p'] + (['theta'] if thermal else [])
    metrics = {'time':float(times[-1]), 'rMAE':dict(zip(names,a.tolist())), 'rRMSE':dict(zip(names,b.tolist())), 'aggregate_rMAE':float(a.mean()), 'aggregate_rRMSE':float(b.mean())}
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(out/'final_snapshot.npz', xyt=test_x, truth=truth, prediction=pred, fields=names)
    print(json.dumps(metrics, indent=2))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--output-dir', default='runs/basic')
    p.add_argument('--device', default='')
    p.add_argument('--seed', type=int, default=43)
    p.add_argument('--isothermal', action='store_true')
    p.add_argument('--reynolds', type=float, default=100.)
    p.add_argument('--prandtl', type=float, default=.71)
    p.add_argument('--richardson', type=float, default=1.)
    p.add_argument('--geometry', choices=['circle','square','none'], default='circle')
    p.add_argument('--radius', type=float, default=.5)
    p.add_argument('--center', type=float, nargs=2, default=[0.,0.])
    p.add_argument('--sigma', type=float, default=.5)
    p.add_argument('--window-size', type=int, default=12)
    p.add_argument('--sensors', type=int, default=20)
    p.add_argument('--sensor-source', choices=['sample','provided'], default='sample')
    p.add_argument('--observation-window', type=float, nargs=4, metavar=('XMIN','XMAX','YMIN','YMAX'))
    p.add_argument('--pde-points', type=int, default=8000, help='Fixed collocation points per eligible target time.')
    p.add_argument('--batch-size', type=int, default=1250)
    p.add_argument('--steps', type=int, default=150000, help='Number of optimizer updates, not full-data epochs.')
    p.add_argument('--log-interval', type=int, default=100)
    p.add_argument('--no-bc', action='store_true', help='Explicitly omit boundary constraints for a local wake demonstration.')
    a = p.parse_args()
    if min(a.steps,a.batch_size,a.pde_points,a.sensors,a.log_interval,a.window_size) < 1 or min(a.reynolds,a.prandtl,a.radius) <= 0 or a.sigma < 0:
        p.error('Invalid non-positive training or physical parameter.')
    return a


if __name__ == '__main__':
    train(parse_args())
