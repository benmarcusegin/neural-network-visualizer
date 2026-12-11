"""Train a 784-128-64-10 MLP on MNIST with numpy, with affine augmentation
so it copes with mouse/touch drawings. Exports weights for the browser.

Usage:
    pip install numpy
    python train.py <folder with the 4 raw MNIST idx files> [epochs]

Get the raw files with `npm pack mnist-data` (they are in package/data/)
or from any MNIST mirror. Writes ../model/model.json and ../model/samples.json.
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
rng = np.random.default_rng(0)
Xtr = idx(os.path.join(data, 'train-images-idx3-ubyte')).astype(np.float32) / 255.0
ytr = idx(os.path.join(data, 'train-labels-idx1-ubyte')).astype(np.int64)
Xte = idx(os.path.join(data, 't10k-images-idx3-ubyte')).astype(np.float32).reshape(-1, 784) / 255.0
yte = idx(os.path.join(data, 't10k-labels-idx1-ubyte')).astype(np.int64)

# ---------- augmentation: random affine warp with bilinear sampling ----------
yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
grid = np.stack([xx.ravel() - 13.5, yy.ravel() - 13.5], 0)  # 2 x 784, centred

def augment(imgs):
    n = imgs.shape[0]
    ang = rng.uniform(-0.26, 0.26, n)            # ~±15 degrees
    sc = rng.uniform(0.82, 1.15, n)
    shx = rng.uniform(-0.25, 0.25, n)
    tx = rng.uniform(-2.5, 2.5, n); ty = rng.uniform(-2.5, 2.5, n)
    c, s = np.cos(ang), np.sin(ang)
    # inverse map: output coord -> source coord
    a = c / sc; b = (-s + shx * c) / sc
    cc = s / sc; dd = (c + shx * s) / sc
    gx, gy = grid[0][None], grid[1][None]
    sx = a[:, None] * gx + b[:, None] * gy + 13.5 - tx[:, None]
    sy = cc[:, None] * gx + dd[:, None] * gy + 13.5 - ty[:, None]
    x0 = np.floor(sx).astype(np.int32); y0 = np.floor(sy).astype(np.int32)
    fx = sx - x0; fy = sy - y0
    pad = np.pad(imgs, ((0, 0), (1, 2), (1, 2)))  # so indices -1..28 are valid
    idx = np.arange(n)[:, None]
    def at(yi, xi):
        yi = np.clip(yi + 1, 0, 30); xi = np.clip(xi + 1, 0, 30)
        return pad[idx, yi, xi]
    out = (at(y0, x0) * (1 - fx) * (1 - fy) + at(y0, x0 + 1) * fx * (1 - fy)
           + at(y0 + 1, x0) * (1 - fx) * fy + at(y0 + 1, x0 + 1) * fx * fy)
    out = out.reshape(n, 28, 28)
    # random stroke thickness change (dilate) on ~30% of samples
    m = rng.random(n) < 0.3
    if m.any():
        o = out[m]
        p = np.pad(o, ((0, 0), (1, 1), (1, 1)))
        dil = np.maximum.reduce([p[:, 1 + dy:29 + dy, 1 + dx:29 + dx]
                                 for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                                 if abs(dy) + abs(dx) <= 1])
        out[m] = np.maximum(o, dil * 0.85)
    return np.clip(out, 0, 1).reshape(n, 784)

# ---------- model ----------
sizes = [784, 128, 64, 10]
W = [rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1])).astype(np.float32) for i in range(3)]
B = [np.zeros(sizes[i + 1], np.float32) for i in range(3)]
params = W + B
mom = [np.zeros_like(p) for p in params]; vel = [np.zeros_like(p) for p in params]

def forward(X):
    h1 = np.maximum(X @ W[0] + B[0], 0)
    h2 = np.maximum(h1 @ W[1] + B[1], 0)
    z = h2 @ W[2] + B[2]
    return h1, h2, z

def accuracy(X, y):
    return (forward(X)[2].argmax(1) == y).mean()

EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
bs, lr0, wd, t = 128, 1e-3, 1e-4, 0
b1, b2, eps = 0.9, 0.999, 1e-8
N = len(Xtr)
for ep in range(EPOCHS):
    t0 = time.time()
    lr = lr0 * 0.5 * (1 + np.cos(np.pi * ep / EPOCHS))  # cosine decay
    perm = rng.permutation(N)
    for i in range(0, N, bs):
        bi = perm[i:i + bs]
        X = augment(Xtr[bi]); y = ytr[bi]
        h1, h2, z = forward(X)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = p; g[np.arange(len(y)), y] -= 1; g /= len(y)
        gW2 = h2.T @ g; gB2 = g.sum(0)
        g = (g @ W[2].T) * (h2 > 0)
        gW1 = h1.T @ g; gB1 = g.sum(0)
        g = (g @ W[1].T) * (h1 > 0)
        gW0 = X.T @ g; gB0 = g.sum(0)
        grads = [gW0 + wd * W[0], gW1 + wd * W[1], gW2 + wd * W[2], gB0, gB1, gB2]
        t += 1
        for k, (pk, gk) in enumerate(zip(params, grads)):
            mom[k] = b1 * mom[k] + (1 - b1) * gk
            vel[k] = b2 * vel[k] + (1 - b2) * gk * gk
            mh = mom[k] / (1 - b1 ** t); vh = vel[k] / (1 - b2 ** t)
            pk -= lr * mh / (np.sqrt(vh) + eps)
    print(f'epoch {ep + 1:2d}  lr {lr:.5f}  test acc {accuracy(Xte, yte):.4f}  ({time.time() - t0:.1f}s)', flush=True)

acc = float(accuracy(Xte, yte))
aug_acc = float(accuracy(augment(Xte.reshape(-1, 28, 28)), yte))
print('final test acc', acc, ' augmented test acc', aug_acc)

# ---------- export ----------
def b64(a): return base64.b64encode(np.ascontiguousarray(a, dtype='<f4').tobytes()).decode()
layers = []
names = ['dense_0', 'dense_1', 'dense_2']
acts = ['relu', 'relu', 'linear']
for i in range(3):
    layers.append({'name': names[i], 'activation': acts[i], 'inputs': sizes[i], 'outputs': sizes[i + 1],
                   'weights': b64(W[i]), 'bias': b64(B[i])})
model = {'architecture': sizes, 'testAccuracy': round(acc, 4), 'layers': layers,
         'note': 'weights are float32 little-endian, base64; W[i] is row-major [inputs][outputs]'}
json.dump(model, open(os.path.join(OUT, 'model.json'), 'w'))
# a few test digits for the "random sample" button (uint8, base64)
samples = []
for digit in range(10):
    ids = np.where(yte == digit)[0][:12]
    for j in ids:
        samples.append({'label': int(digit), 'pixels': base64.b64encode((Xte[j] * 255).round().astype(np.uint8).tobytes()).decode()})
json.dump(samples, open(os.path.join(OUT, 'samples.json'), 'w'))
print('saved model to', os.path.abspath(OUT))
