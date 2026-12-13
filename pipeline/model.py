"""Two text encoders and one hurdle head over the five rating levels; side inputs from metadata and mined rules."""
import math
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import data
import patterns

ENCODERS = ('specter2', 'qwen')
SPECTER = ('allenai/specter2_base', '3447645e1def9117997203454fa4495937bfbd83')
ADAPTER = ('allenai/specter2_regression', 'a9d105def7a081c8f7c5a88ab4145646901c6003')
QWEN = ('Qwen/Qwen3-Embedding-0.6B', '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')
SEEDS = (20261021, 20261022)
BATCH, MICRO, MAX_LEN = 32, 16, 128
# Training length and gradient clipping per encoder, chosen by select_settings.py on all 2,494 labelled papers
# (see frozen/settings.json). None means no clipping.
SETTINGS = {'specter2': dict(epochs=4, clip=None), 'qwen': dict(epochs=2, clip=None)}
VENUES = ['cav', 'iclp', 'kr', 'lics', 'lpnmr']


def base_inputs(frame):
    """Venue one-hot, scaled year, and title / abstract availability and scaled log length (10 numbers)."""
    f = data.features(frame)
    venue = np.array([[v == k for k in VENUES] for v in f.venue], np.float32)
    year = ((f.year.to_numpy(float) - 2020) / 5)[:, None]
    rest = np.c_[f.title_available, f.title_log_words / 3, f.abstract_available, f.abstract_log_words / 5]
    return np.c_[venue, year, rest].astype(np.float32)


def side_inputs(items, base, y, group, fit_rows, query_items, query_base):
    """Side inputs (10 base + 6 rule features) for the training rows `fit_rows` and for the query papers.

    Rules are mined on fit_rows only; training rows get cross-fitted rule features (patterns.rule_features). Returns a
    full-length array (rows outside fit_rows are zero and unused) and the query array.
    """
    fr, fq = patterns.rule_features([items[i] for i in fit_rows], y[fit_rows], group[fit_rows], query_items)
    side = np.zeros((len(base), base.shape[1] + fr.shape[1]), np.float32)
    side[fit_rows] = np.c_[base[fit_rows], fr]
    return side, np.c_[query_base, fq].astype(np.float32)


class Hurdle(nn.Module):
    """P(y>1) from one head; ratings 2..5 given y>1 from a cumulative-link head."""

    def __init__(self, dim):
        super().__init__()
        make = lambda: nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Dropout(.1), nn.Linear(64, 1))
        self.read, self.level = make(), make()
        self.base = nn.Parameter(torch.tensor(0.))
        self.steps = nn.Parameter(torch.zeros(2))

    def forward(self, x, side):
        h = torch.cat((10 * x, side), 1)
        z = self.level(h)
        cuts = torch.cat((self.base.view(1), self.base + torch.cumsum(F.softplus(self.steps) + .001, 0)))
        s = torch.sigmoid(z - cuts[None, :])                       # P(y >= 3, 4, 5 | y > 1)
        q = torch.cat((1 - s[:, :1], s[:, :-1] - s[:, 1:], s[:, -1:]), 1).clamp_min(1e-6)
        return self.read(h).squeeze(1), q / q.sum(1, keepdim=True)

    def nll(self, x, side, y):
        """Negative log-likelihood of the five-level distribution."""
        logit, q = self(x, side)
        read = F.binary_cross_entropy_with_logits(logit, (y > 1).float(), reduction='sum')
        pos = y > 1
        return read - torch.log(q[pos, y[pos] - 2]).sum()

    def proba(self, x, side):
        logit, q = self(x, side)
        r = torch.sigmoid(logit)[:, None]
        return torch.cat((1 - r, r * q), 1)


class LoRA(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.a = nn.Parameter(torch.empty(r, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


def encoder(name):
    """Return (model, titles -> unit vectors, adapter parameters, top-layer parameters, vector width)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    if name == 'specter2':
        from adapters import AutoAdapterModel
        base = snapshot_download(SPECTER[0], revision=SPECTER[1])
        model = AutoAdapterModel.from_pretrained(base, attn_implementation='eager')
        model.load_adapter(snapshot_download(ADAPTER[0], revision=ADAPTER[1]), load_as='preference', set_active=True)
        model.requires_grad_(False)
        model.train_adapter('preference')
        for j in (10, 11):
            model.bert.encoder.layer[j].requires_grad_(True)
        model, tok = model.cuda().eval(), AutoTokenizer.from_pretrained(base)

        def embed(titles):
            batch = tok([t + tok.sep_token for t in titles], padding=True, truncation=True, max_length=MAX_LEN,
                        return_tensors='pt').to('cuda')
            return F.normalize(model(**batch).last_hidden_state[:, 0].float(), dim=1)

        adapter = [p for n, p in model.named_parameters() if p.requires_grad and '.adapters.preference.' in n]
        top = [p for n, p in model.named_parameters() if p.requires_grad and '.adapters.preference.' not in n]
        return model, embed, adapter, top, 768
    path = snapshot_download(QWEN[0], revision=QWEN[1])
    tok = AutoTokenizer.from_pretrained(path, padding_side='left')
    model = AutoModel.from_pretrained(path, torch_dtype=torch.float32, attn_implementation='sdpa')
    model.requires_grad_(False)
    for layer in model.layers[-2:]:
        layer.requires_grad_(True)
    for layer in model.layers:
        layer.self_attn.q_proj = LoRA(layer.self_attn.q_proj)
        layer.self_attn.v_proj = LoRA(layer.self_attn.v_proj)
    model = model.cuda().eval()

    def embed(titles):
        batch = tok(titles, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt').to('cuda')
        return F.normalize(model(**batch, use_cache=False).last_hidden_state[:, -1].float(), dim=1)

    adapter = [p for n, p in model.named_parameters() if n.endswith('.a') or n.endswith('.b')]
    top = [p for n, p in model.named_parameters() if p.requires_grad and not (n.endswith('.a') or n.endswith('.b'))]
    return model, embed, adapter, top, 1024


def fit(name, titles, side, y, ref, seed, queries, epochs, clip, every_epoch=False):
    """Train on rows `ref` for `epochs` passes; return rating distributions for every (titles, side) pair in `queries`.

    With every_epoch=True the queries are scored after each pass and a list over passes is returned. Scoring does not
    touch the random streams, so pass k of a longer run equals a run of k passes.
    """
    torch.manual_seed(seed)
    model, embed, adapter, top, dim = encoder(name)
    torch.manual_seed(seed)
    head = Hurdle(dim + side.shape[1]).cuda()
    params = list(head.parameters()) + adapter + top
    opt = torch.optim.AdamW([{'params': list(head.parameters()), 'lr': 1e-3}, {'params': adapter, 'lr': 5e-5},
                             {'params': top, 'lr': 1e-5}], weight_decay=.01, foreach=False)
    torch.manual_seed(seed + 1000)
    rng = np.random.default_rng(seed)

    def score():
        head.eval()
        out = []
        with torch.no_grad():
            for text, extra in queries:
                parts = []
                for s in range(0, len(text), 128):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        x = embed(text[s:s + 128])
                    parts.append(head.proba(x.float(), torch.tensor(extra[s:s + 128], device='cuda')).float().cpu().numpy())
                p = np.concatenate(parts).astype(float)
                out.append(p / p.sum(1, keepdims=True))
        return out

    history = []
    for _ in range(epochs):
        order = rng.permutation(ref)
        head.train()
        for s in range(0, len(order), BATCH):
            logical = order[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            for m in range(0, len(logical), MICRO):
                ix = logical[m:m + MICRO]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    x = embed([titles[i] for i in ix])
                loss = head.nll(x, torch.tensor(side[ix], device='cuda'), torch.tensor(y[ix], device='cuda'))
                assert torch.isfinite(loss)
                (loss / len(logical)).backward()
            torch.nn.utils.clip_grad_norm_(params, clip if clip else float('inf'))
            opt.step()
        if every_epoch:
            history.append(score())
    result = history if every_epoch else score()
    del model, head, opt, params, adapter, top, embed
    torch.cuda.empty_cache()
    return result
