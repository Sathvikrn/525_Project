# Content guide: adding models, pages and visuals to the learning site

The website (`python run_site.py`) is a learning journey in three stages: **Beginner → Intermediate → Advanced**.
Like the model plug-ins, its pages are **drop-in**: add a file, refresh, and it's on the site. This guide is the
set of rules for doing that without breaking anything.

> **Golden rule:** model code goes in the model's plug-in folder, words go in YAML, and animations go in
> `web/src/visuals/`. The shared pipeline (data, split, normalisation, missing-sensor engine, training loops, FL
> engine, metrics) is never edited for a single model or page.

---

## 1. Quick reference

| I want to… | Do this | Rebuild frontend? |
|---|---|---|
| Fix a typo or rewrite a paragraph | Edit the page's YAML file (find it below) and refresh | No |
| Add a new page | Add a YAML file to `content/<stage>/` | No |
| Add a new model | Plug-in folder with `plugin.py` + `lesson.yaml` ([§4](#4-adding-a-model)) | No |
| Add a new visual or animation | React component + one registry line ([§6](#6-adding-a-visual)) | **Yes** |
| Change the title, creators or intro | `site.yaml` | No |
| Check everything | `python scripts/check_content.py` then `python -m pytest tests/test_site.py -q` | n/a |

Content and results are read on every request, so **refreshing the browser** is enough after editing YAML or
training a new run. Only changes under `web/src/` need `cd web && npm run build`.

## 2. Where every page lives

| Stage | Group | Page id | File |
|---|---|---|---|
| Beginner | Foundations | `machine-learning` | `content/beginner/machine-learning.yaml` |
| Beginner | Models | `cnn1d` | `src/models/plugins/cnn1d/lesson.yaml` |
| Beginner | Models | `snn` | `src/models/plugins/snn/lesson.yaml` |
| Beginner | Models | `cnn_lstm` | `src/models/plugins/cnn_lstm/lesson.yaml` |
| Beginner | Models | `tcn` | `src/models/plugins/tcn/lesson.yaml` |
| Beginner | Federated Learning | `federated-learning` | `content/beginner/federated-learning.yaml` |
| Intermediate | Maths of the Models | `maths-foundations` | `content/intermediate/maths-foundations.yaml` |
| Intermediate | Maths of the Models | `maths-<model>` | that model's `lesson.yaml` |
| Intermediate | Maths of the Models | `maths-federated` | `content/intermediate/maths-federated.yaml` |
| Intermediate | Comparison | `compare-*` | `content/intermediate/compare-*.yaml` |
| Intermediate | What if… | `whatif-*` | `content/intermediate/whatif-*.yaml` |
| Advanced | Launchpad | `advanced-*` | `content/advanced/*.yaml` |

`python scripts/check_content.py` prints the live list with each page's file.

### Ordering
Pages are sorted by stage, then by `order`. The convention leaves gaps so new pages slot in:

| Stage | Range | Used for |
|---|---|---|
| Beginner | 10 | machine learning overview |
| Beginner | 20–59 | one topic per model (cnn1d 20, snn 30, cnn_lstm 40, tcn 50; a new model takes e.g. 55) |
| Beginner | 60+ | federated learning and other non-model topics |
| Intermediate | 10–99 | **Maths of the Models** (foundations 10, models 20–59 in the same order as Beginner, federated 60) |
| Intermediate | 100–199 | **Comparison** (data 110, inference 120, models 130, representations 140) |
| Intermediate | 200–299 | **What if…** (missing sensors 210, missing clients 220, bad clients 230) |
| Advanced | 10+ | launchpad 10, experiment builder 20, contribute 30 |

The journey is **strictly linear**: a page unlocks when the reader scrolls to the end of the one before it. Adding
a page earlier in the order will lock it for readers who already passed that point (pages they visited stay open).

## 3. The page format

Every page, whether in `content/` or a plug-in's `lesson.yaml`, uses the same fields:

```yaml
id: my-page              # unique; lowercase letters, digits, - or _; becomes the URL /learn/my-page
section: intermediate    # beginner | intermediate | advanced   (from site.yaml)
group: What if…          # sub-heading shown on the main menu
order: 240               # position within the stage (see the table above)
title: What if the watch is worn on the other wrist?
subtitle: Optional one-liner under the title.
layout: blocks           # "blocks" (default) or "topic"
blocks: [...]            # for layout: blocks
```

### 3a. `layout: topic` (the Beginner outline)
Use this for every Beginner topic page. The site renders the sections in this fixed order:

```yaml
layout: topic
pros: [ "...", "..." ]          # Pros and cons cards
cons: [ "..." ]
description: |                  # "How it works": plain language, no formulas
  ...
visual: { name: ..., tour: [...], code: [...] }   # the animation
details: |                      # "Where it's used and its limits"
  ...
visual_description: |           # "About the visual"
  ...
```

### 3b. `layout: blocks` (everything else)
A list of blocks rendered top to bottom:

| `type` | Fields | Notes |
|---|---|---|
| `text` | `md` | Markdown with `$inline$` and `$$display$$` maths |
| `callout` | `md`, `tone`, `title?` | `tone`: `info`, `tip`, `warning`, `simulated` (use **simulated** whenever data is made up) |
| `pros_cons` | `pros`, `cons` | lists of strings |
| `visual` | `name`, `title?`, `caption?`, `props?`, `tour?`, `code?` | see 3c |
| `formula` | `tex`, `title?`, `md?`, `variables?`, `code?`, `visual?` | see 3d |

### 3c. Visuals: `tour` (ⓘ button) and `code` (<-> button)
**Every visual must have a tour and code references.**

```yaml
- type: visual
  name: snn-neuron                 # a name from web/src/visuals/registry.ts
  caption: Optional text under the visual.
  props: { toggles: true }         # optional settings the component understands
  tour:                            # ⓘ: steps that spotlight parts of the visual
    - { target: spikes, title: Input spikes, text: "Yellow dots are spikes arriving..." }
    - { text: A step without a target shows the card centred. }
  code:                            # <->: real code, fetched live from the repository
    - { label: LIF dynamics, path: src/models/plugins/snn/plugin.py, symbol: SNN._run }
```

- `target` must match a `data-tour="..."` element inside the visual. The checker lists each visual's targets
  when one is wrong.
- `code.path` is a repo-relative file. `symbol` is `function`, `Class` or `Class.method` for Python, the name of a
  `// #region name` block for TypeScript, or omitted for the whole file. The **"This visual (React)"** tab is added
  automatically. Prefer pointing at the *model* code that the visual explains.

### 3d. Formulas
```yaml
- type: formula
  title: Leaky integrate-and-fire neuron
  tex: |
    \v{u}{U[t]} = \v{beta}{\beta}\,U[t-1] + \v{w}{W}\,S^{in}[t] - S^{out}[t-1]\,\theta
  md: Optional explanation under the formula.
  variables:
    - { symbol: 'U[t]', id: u, meaning: Membrane potential, kind: computed, range: '0 … 1.5' }
    - { symbol: '\beta', id: beta, meaning: Decay per step, kind: hyperparameter, range: '0.95 (ours)' }
    - { symbol: 'W', id: w, meaning: Synaptic weights, kind: learned }
  code:
    - { label: LIF update, path: src/models/plugins/snn/plugin.py, symbol: SNN._run }
  visual: { name: lif-sim, tour: [...] }     # optional interactive "Try it" under the formula
```

- Wrap a symbol in `\v{id}{...}` to link it to the variable row with the same `id`. Hovering either one
  highlights both.
- `kind` is one of: `input`, `learned`, `hyperparameter` (shown as "set by us"), `computed`, `output`, `constant`.
- `range` gives typical values; say which value *we* use.

### 3e. YAML pitfalls (the checker catches these)
- Inside `{ ... }`, quote any text that contains `,` or `: `. Otherwise YAML silently splits the sentence into a
  bogus key, and the checker reports `unexpected key(s)`.
- Write TeX in single quotes (`'\beta'`) or a `|` block so backslashes stay literal. In double quotes, write `\\`.
- Use `|` for multi-line Markdown.

## 4. Adding a model

1. Copy `src/models/plugins/_template/` to `src/models/plugins/<model_id>/` (folder name = `MODEL_ID`).
2. **`plugin.py`**: implement the contract (input `[B,100,6]`, output logits `[B,7]`). See `TEAMMATES.md`.
   Optional `visualization_payload()` gives your model a "Look inside" panel on the inference page automatically.
3. **`lesson.yaml`**: a `pages:` list with at least
   - a Beginner page (`section: beginner`, `group: Models`, `layout: topic`, `order` 20–59), and
   - a maths page (`id: maths-<model_id>`, `section: intermediate`, `group: Maths of the Models`, same order).
   If you leave out `id`, it defaults to `<model_id>-<section>`.
4. `python scripts/check_plugins.py && python scripts/check_content.py && python -m pytest -q`
5. Train 3 seeds (`python train_centralized.py --model <model_id> --seed 42`, then 43 and 44) and refresh the site.
   The model appears in every Comparison visual, the inference page and the experiment builder.

A `lesson.yaml` may exist **before** `plugin.py`, as it does for the reserved `cnn1d` and `tcn` slots: the lesson is
live, and the model joins the comparisons once its code lands.

## 5. Adding a non-model page
Create `content/<stage>/<name>.yaml` with the fields from §3, pick an `order` from the table in §2, run the checker
and refresh. File names starting with `_` are ignored, which is handy for drafts.

## 6. Adding a visual
1. Create `web/src/visuals/MyVisual.tsx` with a default export receiving `VisualProps`:
   ```tsx
   import { VisualProps } from "./types";
   export default function MyVisual({ tourTarget, myOption }: VisualProps) {
     return <div><svg data-tour="input">…</svg><div data-tour="output">…</div></div>;
   }
   ```
   - Give every explainable part a literal `data-tour="name"` attribute, which the checker reads statically.
   - Animate *changes* rather than swapping figures: use the animated `BarChart` / `LineChart` from `kit.tsx` or
     `framer-motion`, and keep elements keyed so they tween to new values.
   - Pause looping animations when `tourTarget` is set and when off-screen (`useInView`), and use CSS variables
     (`var(--accent)`, `var(--c1)`… from `styles.css`) so light and dark mode both work.
   - Data-backed visuals fetch from `/api/...` (see `server/data_api.py`); never hard-code results.
2. Register it with **one line** in `web/src/visuals/registry.ts`:
   `"my-visual": { title: "…", source: "web/src/visuals/MyVisual.tsx", component: lazy(() => import("./MyVisual")) },`
3. `cd web && npm run build` (needs Node.js 20+), then commit `web/dist/` so others don't need Node.

## 7. Conventions for honest content
- Results shown as fact must come from `artifacts/` via the API. Anything illustrative uses a `simulated` callout
  and the `simulated` badge.
- **What-if pages switch to real data automatically**: federated runs whose variant starts with `dropout`
  (e.g. `dropout30`) or `badclients` (e.g. `badclients2`) appear in the *Real results* tab of the FL what-if visual.
- Say which value *our* code uses for every hyper-parameter mentioned.
- When a claim depends on current results (e.g. "the CNN-LSTM is more accurate"), point readers to the live visual
  rather than quoting exact numbers that will change.
