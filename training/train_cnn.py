"""Train a small LeNet-style CNN on MNIST with plain numpy (im2col + Adam).

    input 28x28x1
    conv1 5x5, 8 filters, valid, ReLU   -> 24x24x8
    maxpool 2x2                         -> 12x12x8
    conv2 5x5, 16 filters, valid, ReLU  ->  8x8x16
    maxpool 2x2                         ->  4x4x16  (flattened: 256)
    dense 64, ReLU
    dense 10, softmax

Usage:
    pip install numpy
    python train_cnn.py <folder with the 4 raw MNIST idx files> [epochs]

Writes ../model/cnn.json. Tensors are NHWC; flatten order is (y, x, channel).
"""
import numpy as np, json, base64, time, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'model')


def idx(path):
    b = open(path, 'rb').read()
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], 'big') for i in range(nd)]
    return np.frombuffer(b, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)


if len(sys.argv) < 2:
    sys.exit(__doc__)
data = sys.argv[1]
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 15
rng = np.random.default_rng(1)
Xtr = idx(os.path.join(data, 'train-images-idx3-ubyte')).astype(np.float32) / 255.0
ytr = idx(os.path.join(data, 'train-labels-idx1-ubyte')).astype(np.int64)
Xte = idx(os.path.join(data, 't10k-images-idx3-ubyte')).astype(np.float32) / 255.0
yte = idx(os.path.join(data, 't10k-labels-idx1-ubyte')).astype(np.int64)

# ---------------- augmentation (same as the MLP script) ----------------
yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
grid = np.stack([xx.ravel() - 13.5, yy.ravel() - 13.5], 0)


def augment(imgs):
    n = imgs.shape[0]
    ang = rng.uniform(-0.26, 0.26, n)
    sc = rng.uniform(0.82, 1.15, n)
    shx = rng.uniform(-0.25, 0.25, n)
    tx = rng.uniform(-2.5, 2.5, n); ty = rng.uniform(-2.5, 2.5, n)
    c, s = np.cos(ang), np.sin(ang)
    a = c / sc; b = (-s + shx * c) / sc
    cc = s / sc; dd = (c + shx * s) / sc
    gx, gy = grid[0][None], grid[1][None]
    sx = a[:, None] * gx + b[:, None] * gy + 13.5 - tx[:, None]
    sy = cc[:, None] * gx + dd[:, None] * gy + 13.5 - ty[:, None]
    x0 = np.floor(sx).astype(np.int32); y0 = np.floor(sy).astype(np.int32)
    fx = sx - x0; fy = sy - y0
    pad = np.pad(imgs, ((0, 0), (1, 2), (1, 2)))
    ii = np.arange(n)[:, None]

    def at(yi, xi):
        return pad[ii, np.clip(yi + 1, 0, 30), np.clip(xi + 1, 0, 30)]
    out = (at(y0, x0) * (1 - fx) * (1 - fy) + at(y0, x0 + 1) * fx * (1 - fy)
           + at(y0 + 1, x0) * (1 - fx) * fy + at(y0 + 1, x0 + 1) * fx * fy).reshape(n, 28, 28)
    m = rng.random(n) < 0.3
    if m.any():
        o = out[m]
        p = np.pad(o, ((0, 0), (1, 1), (1, 1)))
        dil = np.maximum.reduce([p[:, 1 + dy:29 + dy, 1 + dx:29 + dx]
                                 for dy in (-1, 0, 1) for dx in (-1, 0, 1) if abs(dy) + abs(dx) <= 1])
        out[m] = np.maximum(o, dil * 0.85)
    return np.clip(out, 0, 1)


# ---------------- layers ----------------
K = 5


def im2col(X):
    """X: N,H,W,C -> N,Ho,Wo,K*K*C (valid conv), column index = (dy*K+dx)*C + c"""
    N, H, W, C = X.shape
    Ho, Wo = H - K + 1, W - K + 1
    cols = np.empty((N, Ho, Wo, K * K, C), np.float32)
    for dy in range(K):
        for dx in range(K):
            cols[:, :, :, dy * K + dx, :] = X[:, dy:dy + Ho, dx:dx + Wo, :]
    return cols.reshape(N, Ho, Wo, K * K * C)


def col2im(dcols, shape):
    N, H, W, C = shape
    Ho, Wo = H - K + 1, W - K + 1
    dcols = dcols.reshape(N, Ho, Wo, K * K, C)
    dX = np.zeros(shape, np.float32)
    for dy in range(K):
        for dx in range(K):
            dX[:, dy:dy + Ho, dx:dx + Wo, :] += dcols[:, :, :, dy * K + dx, :]
    return dX


def pool_fwd(X):
    N, H, W, C = X.shape
    Xr = X.reshape(N, H // 2, 2, W // 2, 2, C)
    out = Xr.max(axis=(2, 4))
    mask = Xr == out[:, :, None, :, None, :]
    return out, mask


def pool_bwd(dout, mask):
    d = mask * dout[:, :, None, :, None, :]
    N, h, _, w, _, C = d.shape
    return d.reshape(N, h * 2, w * 2, C)


def he(fan_in, shape):
    return rng.normal(0, np.sqrt(2 / fan_in), shape).astype(np.float32)


P = {
    'c1W': he(25, (25, 8)), 'c1b': np.zeros(8, np.float32),
    'c2W': he(200, (200, 16)), 'c2b': np.zeros(16, np.float32),
    'f1W': he(256, (256, 64)), 'f1b': np.zeros(64, np.float32),
    'f2W': he(64, (64, 10)), 'f2b': np.zeros(10, np.float32),
}
M = {k: np.zeros_like(v) for k, v in P.items()}
V = {k: np.zeros_like(v) for k, v in P.items()}


def forward(X, keep=False):
    X = X[..., None]                                        # N,28,28,1
    col1 = im2col(X)                                        # N,24,24,25
    a1 = np.maximum(col1 @ P['c1W'] + P['c1b'], 0)          # N,24,24,8
    p1, m1 = pool_fwd(a1)                                   # N,12,12,8
    col2 = im2col(p1)                                       # N,8,8,200
    a2 = np.maximum(col2 @ P['c2W'] + P['c2b'], 0)          # N,8,8,16
    p2, m2 = pool_fwd(a2)                                   # N,4,4,16
    flat = p2.reshape(len(X), -1)                           # N,256
    h = np.maximum(flat @ P['f1W'] + P['f1b'], 0)           # N,64
    z = h @ P['f2W'] + P['f2b']                             # N,10
    cache = (col1, a1, m1, p1, col2, a2, m2, flat, h) if keep else None
    return z, cache


def predict(X, bs=1000):
    return np.concatenate([forward(X[i:i + bs])[0] for i in range(0, len(X), bs)]).argmax(1)


bs, lr0, wd, t = 128, 2e-3, 1e-4, 0
N = len(Xtr)
for ep in range(EPOCHS):
    t0 = time.time()
    lr = lr0 * 0.5 * (1 + np.cos(np.pi * ep / EPOCHS))
    perm = rng.permutation(N)
    for i in range(0, N, bs):
        bi = perm[i:i + bs]
        X = augment(Xtr[bi]); y = ytr[bi]; n = len(y)
        z, (col1, a1, m1, p1, col2, a2, m2, flat, h) = forward(X, keep=True)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = p; g[np.arange(n), y] -= 1; g /= n
        G = {}
        G['f2W'] = h.T @ g; G['f2b'] = g.sum(0)
        g = (g @ P['f2W'].T) * (h > 0)
        G['f1W'] = flat.T @ g; G['f1b'] = g.sum(0)
        g = (g @ P['f1W'].T).reshape(n, 4, 4, 16)
        g = pool_bwd(g, m2) * (a2 > 0)                      # N,8,8,16
        g2 = g.reshape(-1, 16)
        G['c2W'] = col2.reshape(-1, 200).T @ g2; G['c2b'] = g2.sum(0)
        g = col2im((g2 @ P['c2W'].T).reshape(n, 8, 8, 200), p1.shape)
        g = pool_bwd(g, m1) * (a1 > 0)                      # N,24,24,8
        g1 = g.reshape(-1, 8)
        G['c1W'] = col1.reshape(-1, 25).T @ g1; G['c1b'] = g1.sum(0)
        t += 1
        for k in P:
            gk = G[k] + (wd * P[k] if k.endswith('W') else 0)
            M[k] = 0.9 * M[k] + 0.1 * gk
            V[k] = 0.999 * V[k] + 0.001 * gk * gk
            P[k] -= lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
    acc = (predict(Xte) == yte).mean()
    print(f'epoch {ep + 1:2d}  lr {lr:.5f}  test acc {acc:.4f}  ({time.time() - t0:.1f}s)', flush=True)

acc = float((predict(Xte) == yte).mean())
aug = float((predict(augment(Xte)) == yte).mean())
print('final test acc', acc, ' augmented test acc', aug)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype='<f4').tobytes()).decode()


model = {
    'type': 'cnn',
    'testAccuracy': round(acc, 4),
    'kernel': K,
    'layers': [
        {'name': 'conv1', 'type': 'conv', 'activation': 'relu', 'inChannels': 1, 'filters': 8,
         'weights': b64(P['c1W']), 'bias': b64(P['c1b'])},
        {'name': 'pool1', 'type': 'maxpool', 'size': 2},
        {'name': 'conv2', 'type': 'conv', 'activation': 'relu', 'inChannels': 8, 'filters': 16,
         'weights': b64(P['c2W']), 'bias': b64(P['c2b'])},
        {'name': 'pool2', 'type': 'maxpool', 'size': 2},
        {'name': 'dense1', 'type': 'dense', 'activation': 'relu', 'inputs': 256, 'outputs': 64,
         'weights': b64(P['f1W']), 'bias': b64(P['f1b'])},
        {'name': 'output', 'type': 'dense', 'activation': 'linear', 'inputs': 64, 'outputs': 10,
         'weights': b64(P['f2W']), 'bias': b64(P['f2b'])},
    ],
    'note': 'float32 LE base64. conv weights are [(dy*K+dx)*inChannels + c][filter]; tensors NHWC; flatten (y, x, c).',
}
json.dump(model, open(os.path.join(OUT, 'cnn.json'), 'w'))
ref = os.environ.get('CNN_REFERENCE')
if ref:  # optional: logits for 20 test digits, used to check the JavaScript implementation
    json.dump({'logits': forward(Xte[:20])[0].tolist(),
               'pixels': [base64.b64encode((Xte[j] * 255).round().astype(np.uint8).tobytes()).decode() for j in range(20)]},
              open(ref, 'w'))
print('saved model to', os.path.abspath(os.path.join(OUT, 'cnn.json')))
