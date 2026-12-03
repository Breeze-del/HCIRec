"""History-calibrated hyperbolic interval recommendation (curvature -1)."""
import torch
from torch import nn
from torch.nn import functional as F

from common.abstract_recommender import GeneralRecommender


def inner(x, y):
    return (x[..., 1:] * y[..., 1:]).sum(-1) - x[..., 0] * y[..., 0]


def lift(base, displacement):
    """Parallel transport (0, displacement) from the origin and exponentiate."""
    length = displacement.norm(dim=-1, keepdim=True)
    time = (base[..., 1:] * displacement).sum(-1, keepdim=True)
    spatial = displacement + time * base[..., 1:] / (1 + base[..., :1])
    scale = torch.where(length < 1e-6, 1 + length.square() / 6,
                        length.sinh() / length.clamp_min(1e-12))
    return length.cosh() * base + scale * torch.cat((time, spatial), -1)


class HCIRec(GeneralRecommender):
    def __init__(self, config, dataloader):
        super().__init__(config, dataloader)
        d = config['embedding_size']
        self.layers = config['n_ui_layers']
        self.beta = config['order_weight']
        self.reg = config['reg_weight']
        self.chunk = config['item_chunk_size']
        self.ids = nn.Embedding(self.n_users + self.n_items, d)
        nn.init.normal_(self.ids.weight, std=0.01)
        features = (self.v_feat, self.t_feat)
        if any(x is None or x.ndim != 2 or len(x) != self.n_items for x in features):
            raise ValueError("Both frozen feature matrices must have one row per catalog item.")
        for name, feature in zip(('v_feat', 't_feat'), features):
            delattr(self, name)
            self.register_buffer(name, feature, persistent=False)
        self.projections = nn.ModuleList(nn.Linear(x.size(1), d, bias=False) for x in features)
        self.prior = nn.Linear(d, 1)
        self.mixture = nn.Linear(d, 3)
        self.raw_tau = nn.Parameter(torch.zeros(2))
        self._eval_items = None
        matrix = dataloader.inter_matrix('csr')
        matrix.sum_duplicates()
        users, items = matrix.nonzero()
        u = torch.as_tensor(users, device=self.device, dtype=torch.long)
        i = torch.as_tensor(items, device=self.device, dtype=torch.long)
        count = u.bincount(minlength=self.n_users)
        self.register_buffer('count', count, persistent=False)
        hist = torch.sparse_coo_tensor(torch.stack((u, i)), torch.ones_like(u, dtype=torch.float),
                                       (self.n_users, self.n_items)).coalesce()
        for name, x in zip(('visual', 'textual'), features):
            self.register_buffer(name + '_sum', torch.sparse.mm(hist, x), persistent=False)
        n = self.ids.num_embeddings
        nodes = torch.arange(n, device=u.device)
        other = i + self.n_users
        row, col = torch.cat((u, other, nodes)), torch.cat((other, u, nodes))
        deg = row.bincount(minlength=n).double().rsqrt()
        graph = torch.sparse_coo_tensor(torch.stack((row, col)), deg[row] * deg[col], (n, n))
        self.register_buffer('graph', graph.coalesce(), persistent=False)
        if self.beta:
            self._build_pools(config['knn_k'])

    @torch.no_grad()
    def _build_pools(self, k):
        """Rank the union of raw-content top-k lists within each modality."""
        k = min(k, self.n_items - 1)
        if k < 1:
            raise ValueError('Order supervision requires a positive k and at least two items.')
        raw = [F.normalize(x) for x in (self.v_feat, self.t_feat)]
        pools, ranks, sizes = [], [], []
        for start in range(0, self.n_items, 128):
            ids = torch.arange(start, min(start + 128, self.n_items), device=self.device)
            sim = [x[ids] @ x.T for x in raw]
            for scores in sim:
                scores.scatter_(1, ids[:, None], -torch.inf)
            candidates = torch.cat([s.topk(k).indices for s in sim], 1).sort().values
            valid = torch.ones_like(candidates, dtype=torch.bool)
            valid[:, 1:] = candidates[:, 1:] != candidates[:, :-1]
            ranked = []
            for scores in sim:
                values = scores.gather(1, candidates).masked_fill(~valid, -torch.inf)
                # Equal cosine similarities receive the same rank.
                rank = (values[:, None, :] > values[:, :, None]).sum(-1)
                ranked.append(rank.masked_fill(~valid, -1))
            pools.append(candidates)
            ranks.append(torch.stack(ranked, 1))
            sizes.append(valid.sum(1))
        for name, blocks in [('pool', pools), ('ranks', ranks), ('pool_size', sizes)]:
            self.register_buffer(name, torch.cat(blocks), persistent=False)

    def _anchors(self):
        h = self.ids.weight.double()
        origin = torch.zeros_like(h[:, :1])
        base = torch.cat((origin + 1, torch.zeros_like(h)), 1)
        points = lift(base, h)
        for _ in range(self.layers):
            points = torch.sparse.mm(self.graph, points)
            points = points / (-inner(points, points)).clamp_min(1e-15).sqrt()[:, None]
        return points.split([self.n_users, self.n_items])

    def _endpoints(self, anchors, ids):
        projected = [layer(x[ids]) for layer, x in
                     zip(self.projections, (self.v_feat, self.t_feat))]
        points = [lift(anchors[ids], x.double()) for x in projected]
        return points, [F.normalize(x, dim=-1) for x in projected]

    def _interval(self, anchors, ids):
        (v, t), content = self._endpoints(anchors, ids)
        midpoint = v + t
        midpoint = midpoint / (-inner(midpoint, midpoint)).clamp_min(1e-15).sqrt()[..., None]
        delta = (t - v) / 2
        squared = inner(delta, delta).clamp_min(0)
        # ||(t-v)/2||_L = sinh(half-length); bypass the direction at zero.
        active = squared > 1e-24
        safe = torch.where(active, squared, torch.ones_like(squared)).sqrt()
        direction = torch.where(active[..., None], delta / safe[..., None], 0.0)
        return midpoint, direction, torch.where(active, safe, 0.0), *content

    def _history(self, users, positive=None):
        count = self.count[users]
        result = []
        for layer, x, total in zip(self.projections, (self.v_feat, self.t_feat),
                                   (self.visual_sum, self.textual_sum)):
            summed = total[users]
            size = count
            if positive is not None:
                summed = summed - x[positive]
                size = count - 1
            mean = summed / size.clamp_min(1)[:, None]
            result.append(F.normalize(layer(mean), dim=-1) * (size > 0)[:, None])
        return result

    def _score(self, user, history, interval, catalog=False):
        mid, direction, sinh_l, cv, ct = interval
        spatial = user[:, 1:].to(self.prior.weight.dtype)
        prior = self.prior(spatial).squeeze(-1)
        weights = self.mixture(spatial).softmax(-1).unbind(-1)
        if catalog:
            signed = torch.cat((-user[:, :1], user[:, 1:]), -1)
            a, b = -(signed @ mid.T), signed @ direction.T
            qv, qt = history[0] @ cv.T, history[1] @ ct.T
            prior = prior[:, None]
            weights = [w[:, None] for w in weights]
        else:
            a, b = -inner(user, mid), inner(user, direction)
            qv, qt = (history[0] * cv).sum(-1), (history[1] * ct).sum(-1)
        tau_v, tau_t = F.softplus(self.raw_tau).unbind()
        r = torch.sigmoid(prior + tau_v * qv - tau_t * qt)
        a = a.clamp_min(1)
        c = (a.square() - b.square()).clamp_min(1).sqrt()
        center = a * (1 + sinh_l.square()).sqrt()
        kv = (center + b * sinh_l).clamp_min(1).reciprocal()
        kt = (center - b * sinh_l).clamp_min(1).reciprocal()
        km = a.reciprocal()
        half = sinh_l.asinh()
        avg = torch.atan(c * sinh_l / a) / (half.clamp_min(1e-15) * c)
        avg = torch.where(sinh_l > 0, avg, km)
        we, wm, wi = weights
        return (we * (r * kv + (1-r) * kt) + wm * km + wi * avg).log()

    def _order_loss(self, anchors, ids):
        rv, rt = self.ranks[ids].unbind(1)
        dv = rv[:, None, :] - rv[:, :, None]
        dt = rt[:, :, None] - rt[:, None, :]
        valid = (dv > 0) & (dt > 0) & (rv[:, :, None] >= 0) & (rv[:, None, :] >= 0)
        keep = valid.flatten(1).any(1)
        if not keep.any():
            return anchors.new_zeros(())
        ids, valid = ids[keep], valid[keep]
        draw = torch.multinomial(valid.flatten(1).float(), 1).squeeze(1)
        width = valid.size(1)
        j, k = draw // width, draw % width
        batch = torch.arange(len(ids), device=ids.device)
        gap = torch.minimum(dv[keep][batch,j,k], dt[keep][batch,j,k])
        weight = gap.double() / (self.pool_size[ids] - 1).clamp_min(1)
        neighbors = self.pool[ids]
        triples = torch.stack((ids, neighbors[batch,j], neighbors[batch,k]), 1)
        points, _ = self._endpoints(anchors.detach(), triples)
        differences = []
        for p in points:
            gi_j = -(-inner(p[:,0], p[:,1])).clamp_min(1).log()
            gi_k = -(-inner(p[:,0], p[:,2])).clamp_min(1).log()
            differences.append(gi_j - gi_k)
        loss = F.softplus(-differences[0]) + F.softplus(differences[1])
        return (weight * loss).sum() / weight.sum()

    def calculate_loss(self, interaction):
        users, pos, neg = interaction[:3]
        user_anchor, item_anchor = self._anchors()
        history = self._history(users, pos)
        su = user_anchor[users]
        positive = self._score(su, history, self._interval(item_anchor, pos))
        negative = self._score(su, history, self._interval(item_anchor, neg))
        loss = F.softplus(negative-positive).mean()
        if self.beta:
            loss = loss + self.beta * self._order_loss(item_anchor, pos)
        penalty = sum(p.square().sum() for p in self.parameters() if p is not self.raw_tau)
        penalty = penalty + F.softplus(self.raw_tau).square().sum()
        return loss + self.reg * penalty

    def train(self, mode=True):
        if mode:
            self._eval_items = None
        return super().train(mode)

    def predict(self, interaction):
        users, items = interaction[:2]
        ua, ia = self._anchors()
        return self._score(ua[users], self._history(users), self._interval(ia, items))

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        users = interaction[0]
        if self._eval_items is None:
            ua, ia = self._anchors()
            ids = torch.arange(self.n_items, device=ia.device)
            self._eval_items = ua, [self._interval(ia, block) for block in ids.split(self.chunk)]
        ua, intervals = self._eval_items
        history = self._history(users)
        return torch.cat([self._score(ua[users], history, interval, catalog=True).float()
                          for interval in intervals], dim=1)
