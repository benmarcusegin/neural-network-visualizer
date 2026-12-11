# Neural Network Visualizer

Draw a digit and watch two neural networks classify it live in 3D, or watch a real language model write an answer token by token. Switch with the tabs at the top (or press `m` between the two digit networks):

| Mode | Architecture | Parameters | MNIST test accuracy |
|---|---|---|---|
| **Dense network** | 784 → 128 (ReLU) → 64 (ReLU) → 10 | 109,386 | 98.7% |
| **Convolutional network** | conv 5×5×8 → max pool → conv 5×5×16 → max pool → dense 64 → 10 | 20,522 | 99.2% |

The CNN view is laid out like the classic museum exhibits: each conv/pool layer is a block of stacked feature maps that shrinks as it goes deeper, then a dense row, then the 10 output tiles. A side panel shows the 8 learned filters and every feature map in 2D.

Everything runs in the browser: plain JavaScript inference, Three.js for 3D, no build step and no CDN. Link straight to the CNN view with `index.html#cnn`.

## Run it locally (VS Code + Live Server)

1. Open this folder in VS Code (**File → Open Folder…**).
2. Install the **Live Server** extension (by Ritwick Dey) if you don't have it.
3. Right-click `index.html` → **Open with Live Server** (or click **Go Live** in the status bar).

It must be served over HTTP. Opening `index.html` by double-clicking (`file://`) blocks the model from loading.

## How to use it

| Action | How |
|---|---|
| Draw | Click and drag on the grid; right-click drag erases |
| Load a real MNIST digit | Buttons 0–9 next to the pad, **Random sample**, or keys `0`–`9` / `r` |
| Clear | **Clear** button, `c` or `Esc` |
| 3D view | Left-drag rotates, right-drag pans, scroll zooms |
| Inspect | Hover any pixel, neuron or feature-map cell to see its value |
| Switch network | Toggle at the top, or `m` |

Lines show the strongest signals (activation × weight) flowing into the next layer: green excites, red inhibits. The slider sets how many are drawn. With nothing drawn, the view shows the network's largest weights.

In CNN mode, hovering a cell draws its **receptive field**, the exact cells in the previous layer that feed it: a 5×5 window for conv 1, 5×5 across all 8 maps for conv 2, and the 2×2 window for a max-pool cell (the winning cell is bright). **Map spacing** pulls the stacked feature maps apart so you can see each one.

## Language model in slow motion (`llm.html`)

The third tab runs a real open-source chat model, **SmolLM2-135M-Instruct** by Hugging Face (Apache 2.0), entirely in your browser, and lets you watch it build an answer one token at a time:

- **Play / pause / step / rewind** through the answer at your own speed (Space, ← →).
- **The 3D tower** shows the token climbing through the layers. Each level shows what the model would answer *if it stopped there* (a technique called the "logit lens"), so you can see the right word emerge, e.g. "Paris" taking the lead around layer 20.
- **Next-token candidates** show the top 10 options with their probabilities. Click one to **force** it and watch the answer change course.
- **Attention** shows which earlier words the model looked at, for all layers or one layer, with beams in 3D.
- **The story** explains each step in plain English, computed from that step's numbers.
- **Settings:** temperature (randomness), seed, answer length, and the bigger SmolLM2-360M model.

The model (270 MB) downloads from Hugging Face the first time and is then saved in the browser (Cache API), so later visits load in seconds. The network is implemented from scratch in `js/llm/model.js` (RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU) with a small WebAssembly SIMD kernel for the matrix math, and verified against Hugging Face Transformers to within about 0.00002 on every logit. Running it locally needs Live Server (or any local web server); `file://` won't work. To self-host the weights instead, put `config.json`, `tokenizer.json` and `model.safetensors` in a folder and open `llm.html?model=path/to/folder/`.

## Step-by-step walkthrough

Click **▶ Explain step by step** (or **Why?** next to the prediction) for a guided tour through the active network: 5 steps for the dense network, 8 for the CNN. At each step the 3D view zooms to that layer and dims the rest, and the card explains what happened **to your input**. Every number and claim is computed from the live activations and weights. Examples:

- how your drawing was cropped, scaled and centred, and how many pixels have ink
- which hidden neuron fired hardest, with its weight "stencil" overlaid on your ink
- which conv filter reacted most, what shape it detects (matched against edge, stroke and spot templates) and where on your digit
- the 14×14 patch the strongest conv-2 cell looks at, outlined on your input
- the logits, how softmax turns the gap into probabilities, and which neurons pushed for the winner vs. the runner-up
- a verdict with known look-alike pairs (4 vs 9, 3 vs 5…), correctness for MNIST samples, and whether the other network agrees

Keep drawing while it is open and the text updates live. Use ← → to step, **Auto-play** to advance every 9 seconds, and Esc to close.

## Project structure

```
index.html            page layout
css/styles.css        styling
js/main.js            UI wiring: drawing pad, panels, controls
js/network.js         dense network: loads weights, runs the forward pass
js/cnn.js             convolutional network: forward pass (conv, max pool, dense)
js/preprocess.js      turns a drawing into an MNIST-style 28×28 input
js/explain.js         computes the walkthrough text and charts from the live activations
llm.html, css/llm.css language-model page
js/llm/model.js       SmolLM2 (Llama architecture) forward pass with all internals exposed
js/llm/tokenizer.js   byte-level BPE tokenizer (reads Hugging Face tokenizer.json)
js/llm/kernels.*      WebAssembly SIMD matrix kernel (bfloat16 weights) + its source
js/llm/worker.js      runs the model in a background thread, caches the download
js/llm/tower-scene.js 3D layer tower, logit lens and attention beams
js/llm/narrate.js     plain-English explanation of each step
js/llm/app.js         page controller: prompt, playback, forcing, panels
js/tour.js            walkthrough card UI and mini charts
js/base-scene.js      shared 3D plumbing: camera, controls, hover, fitting
js/scene.js           3D view of the dense network
js/cnn-scene.js       3D view of the CNN (feature-map blocks, receptive fields)
lib/                  Three.js (MIT) + OrbitControls, bundled locally
model/model.json      dense network weights (float32, base64)
model/cnn.json        CNN weights (float32, base64)
model/samples.json    120 MNIST test digits for the sample buttons
training/train.py     numpy training script for the dense network
training/train_cnn.py numpy training script for the CNN (im2col + Adam)
```

## How drawings are prepared

MNIST digits are size-normalized to a 20×20 box and centered by center of mass in a 28×28 field. `preprocess.js` does the same to your drawing (crop, scale, center by mass), which matters more for accuracy than the model itself.

## Retraining

```bash
pip install numpy
python training/train.py     <folder with the 4 raw MNIST idx files> 30   # dense, ~2 min
python training/train_cnn.py <folder with the 4 raw MNIST idx files> 15   # CNN,   ~5 min
```

Both run on a laptop CPU and overwrite the files in `model/`. It uses random rotation, scale, shear, shift and stroke-thickness augmentation so the network copes with mouse drawings.

## Hosting

The folder is a static site, so any static host works: GitHub Pages, Netlify (drag and drop the folder) or Vercel.
