import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """纯文本/节点特征基线（完全不使用图结构）"""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x, **kwargs):
        return self.net(x)


class NaiveNeighborConcatMLP(nn.Module):
    """
    Motivation 基线：模拟现有 LLM4Graph 直接拼接 1-hop 邻居文本/特征的做法。
    在异配图上，1-hop 邻居特征会严重污染自身语义。
    """

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x, adj_orig, **kwargs):
        x_neigh = torch.sparse.mm(adj_orig, x)
        return self.net(torch.cat([x, x_neigh], dim=-1))


class GCN(nn.Module):
    """经典同配 GNN 基线"""

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, adj_orig, **kwargs):
        h = torch.sparse.mm(adj_orig, self.lin1(x))
        h = F.dropout(F.relu(self.norm(h)), p=self.dropout, training=self.training)
        return torch.sparse.mm(adj_orig, self.lin2(h))


class GPRGNN(nn.Module):
    """经典异配 GNN 基线"""

    def __init__(self, in_dim, hidden_dim, out_dim, K=4, alpha=0.1, dropout=0.3):
        super().__init__()
        self.K = K
        self.mlp = MLP(in_dim, hidden_dim, out_dim, dropout=dropout)
        init_gamma = alpha * (1 - alpha) ** np.arange(K + 1)
        init_gamma[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(torch.tensor(init_gamma, dtype=torch.float32))

    def forward(self, x, adj_orig, **kwargs):
        h = self.mlp(x)
        out = self.gamma[0] * h
        for k in range(1, self.K + 1):
            h = torch.sparse.mm(adj_orig, h)
            out = out + self.gamma[k] * h
        return out


class SpectralSemanticLayer(nn.Module):
    """
    v7 定稿版 4 路谱域-语义路由层（支持消融开关）：
      - use_orig: 是否启用原图通道
      - use_hp: 是否启用原图高频差分通道 (I - A)h
      - use_sem: 是否启用语义 k-NN 低通通道
      - use_routing: True=节点级动态 Softmax 路由, False=静态均分融合
      - use_residual: 是否启用层内残差连接
    """

    def __init__(
        self,
        hidden_dim,
        dropout=0.5,
        use_orig=True,
        use_sem=True,
        use_hp=True,
        use_residual=True,
        use_routing=True,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_orig = use_orig
        self.use_sem = use_sem
        self.use_hp = use_hp
        self.use_residual = use_residual
        self.use_routing = use_routing

        self.lin_id = nn.Linear(hidden_dim, hidden_dim)
        self.norm_id = nn.LayerNorm(hidden_dim)
        num_views = 1

        if use_orig:
            self.lin_lp = nn.Linear(hidden_dim, hidden_dim)
            self.norm_lp = nn.LayerNorm(hidden_dim)
            num_views += 1
            if use_hp:
                self.lin_hp = nn.Linear(hidden_dim, hidden_dim)
                self.norm_hp = nn.LayerNorm(hidden_dim)
                num_views += 1

        if use_sem:
            self.lin_sem = nn.Linear(hidden_dim, hidden_dim)
            self.norm_sem = nn.LayerNorm(hidden_dim)
            num_views += 1

        if use_routing:
            self.router = nn.Linear(hidden_dim * num_views, num_views)
        else:
            self.router = None

        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, adj_orig=None, adj_sem=None):
        views = [F.relu(self.norm_id(self.lin_id(h)))]

        if self.use_orig:
            if adj_orig is None:
                raise ValueError("adj_orig is required when use_orig=True")
            h_agg = torch.sparse.mm(adj_orig, h)
            views.append(F.relu(self.norm_lp(self.lin_lp(h_agg))))
            if self.use_hp:
                views.append(F.relu(self.norm_hp(self.lin_hp(h - h_agg))))

        if self.use_sem:
            if adj_sem is None:
                raise ValueError("adj_sem is required when use_sem=True")
            h_sem = torch.sparse.mm(adj_sem, h)
            views.append(F.relu(self.norm_sem(self.lin_sem(h_sem))))

        views_stack = torch.stack(views, dim=1)  # [N, V, d]
        if self.use_routing:
            gates = F.softmax(self.router(torch.cat(views, dim=-1)), dim=-1).unsqueeze(
                -1
            )
        else:
            gates = torch.full(
                (h.size(0), len(views), 1),
                1.0 / len(views),
                device=h.device,
                dtype=h.dtype,
            )

        fused = (gates * views_stack).sum(dim=1)
        dropped = F.dropout(fused, p=self.dropout, training=self.training)
        h_out = (
            self.out_norm(h + dropped) if self.use_residual else self.out_norm(dropped)
        )
        return h_out, gates.squeeze(-1)


class SemanticRoutedGNN(nn.Module):
    """
    v7 定稿版 2 层谱域-语义自适应路由 GNN（[h0, h] 拼接 + 消融开关）
    """

    def __init__(
        self,
        in_dim,
        hidden_dim,
        out_dim,
        num_layers=2,
        dropout=0.5,
        use_orig=True,
        use_sem=True,
        use_hp=True,
        use_residual=True,
        use_routing=True,
    ):
        super().__init__()
        self.dropout = dropout
        self.use_residual = use_residual
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList(
            [
                SpectralSemanticLayer(
                    hidden_dim,
                    dropout=dropout,
                    use_orig=use_orig,
                    use_sem=use_sem,
                    use_hp=use_hp,
                    use_residual=use_residual,
                    use_routing=use_routing,
                )
                for _ in range(num_layers)
            ]
        )
        cls_in_dim = hidden_dim * 2 if use_residual else hidden_dim
        self.cls = nn.Linear(cls_in_dim, out_dim)
        self.last_gate_mean = None

    def forward(self, x, adj_orig=None, adj_sem=None, **kwargs):
        h0 = self.enc(x)
        h = h0
        gate_means = []

        for layer in self.layers:
            h, gates = layer(h, adj_orig=adj_orig, adj_sem=adj_sem)
            if not self.training:
                gate_means.append(gates.mean(dim=0))

        if not self.training and gate_means:
            self.last_gate_mean = (
                torch.stack(gate_means, dim=0).mean(dim=0).detach().cpu().tolist()
            )

        out = torch.cat([h0, h], dim=-1) if self.use_residual else h
        return self.cls(out)


class H2GCN(nn.Module):
    """
    H2GCN (NeurIPS 2020):
        1. 自我特征与邻域特征分离 (Ego- & Neighbor-embedding separation)
        2. 显式拼接 1-hop 与 2-hop 高阶邻域
        3. 拼接各轮中间表示后统一分类
    """

    def __init__(self, in_dim, hidden_dim, out_dim, num_rounds=2, dropout=0.5):
        super().__init__()
        self.num_rounds = num_rounds
        self.dropout = dropout
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        # Round 0: d; Round 1: 2d; Round 2: 4d -> 总维度 d * (2^(R+1) - 1)
        total_dim = hidden_dim * (2 ** (num_rounds + 1) - 1)
        self.cls = nn.Linear(total_dim, out_dim)

    def forward(self, x, adj_orig=None, **kwargs):
        if adj_orig is None:
            raise ValueError("adj_orig is required for H2GCN")

        r0 = self.enc(x)
        reps = [r0]
        r_curr = r0
        for _ in range(self.num_rounds):
            r_1hop = torch.sparse.mm(adj_orig, r_curr)
            r_2hop = torch.sparse.mm(adj_orig, r_1hop)
            r_curr = torch.cat([r_1hop, r_2hop], dim=-1)
            reps.append(r_curr)

        h_final = torch.cat(reps, dim=-1)
        h_final = F.dropout(h_final, p=self.dropout, training=self.training)
        return self.cls(h_final)


class FAGCN(nn.Module):
    """
    FAGCN (AAAI 2021): Frequency Adaptation Graph Convolutional Network
        利用带符号边注意力 alpha_ij = tanh(a^T [h_i || h_j]) 自适应融合低频与高频信号。
        使用分解式注意力计算 (att_src + att_dst)，避免在百万边大图上拼接 [h_i, h_j] 导致内存暴涨。
    """

    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, eps=0.3, dropout=0.5):
        super().__init__()
        self.num_layers = num_layers
        self.eps = eps
        self.dropout = dropout

        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.att_src = nn.ParameterList(
            [nn.Parameter(torch.empty(hidden_dim)) for _ in range(num_layers)]
        )
        self.att_dst = nn.ParameterList(
            [nn.Parameter(torch.empty(hidden_dim)) for _ in range(num_layers)]
        )
        for p_src, p_dst in zip(self.att_src, self.att_dst):
            nn.init.xavier_uniform_(p_src.unsqueeze(0))
            nn.init.xavier_uniform_(p_dst.unsqueeze(0))

        self.cls = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, adj_orig=None, **kwargs):
        if adj_orig is None:
            raise ValueError("adj_orig is required for FAGCN")

        adj = adj_orig.coalesce()
        row, col = adj.indices()
        deg_norm = adj.values()  # 已经是对称归一化权重 1 / sqrt(d_i * d_j)

        h0 = self.enc(x)
        h = h0
        for layer in range(self.num_layers):
            # 等价于 tanh(Linear(cat([h[row], h[col]])))，但省一半内存
            e_src = (h * self.att_src[layer]).sum(dim=-1)
            e_dst = (h * self.att_dst[layer]).sum(dim=-1)
            alpha = torch.tanh(e_src[row] + e_dst[col])

            msg = (alpha * deg_norm).unsqueeze(-1) * h[col]
            agg = torch.zeros_like(h)
            agg.index_add_(0, row, msg)

            h = self.eps * h0 + agg
            h = F.dropout(h, p=self.dropout, training=self.training)

        return self.cls(h)


class ACMGCN(nn.Module):
    """
    ACM-GCN (NeurIPS 2022): Adaptive Channel Mixing GNN
      每层同时计算低通 (A H)、高通 ((I - A) H) 和自身通道 (H)，
      并通过节点级自适应权重动态混合三个通道。
    """

    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # Layer 1
        self.lin_lp1 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_hp1 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_id1 = nn.Linear(hidden_dim, hidden_dim)
        self.att1 = nn.Linear(hidden_dim * 3, 3)
        self.norm1 = nn.LayerNorm(hidden_dim)

        # Layer 2
        self.lin_lp2 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_hp2 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_id2 = nn.Linear(hidden_dim, hidden_dim)
        self.att2 = nn.Linear(hidden_dim * 3, 3)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.cls = nn.Linear(hidden_dim, out_dim)

    def _acm_layer(self, h, adj_orig, lin_lp, lin_hp, lin_id, att, norm):
        h_agg = torch.sparse.mm(adj_orig, h)
        h_lp = F.relu(lin_lp(h_agg))
        h_hp = F.relu(lin_hp(h - h_agg))
        h_id = F.relu(lin_id(h))

        alpha = F.softmax(att(torch.cat([h_lp, h_hp, h_id], dim=-1)), dim=-1)
        out = alpha[:, 0:1] * h_lp + alpha[:, 1:2] * h_hp + alpha[:, 2:3] * h_id
        return F.dropout(norm(out), p=self.dropout, training=self.training)

    def forward(self, x, adj_orig=None, **kwargs):
        if adj_orig is None:
            raise ValueError("adj_orig is required for ACMGCN")
        h = self.enc(x)
        h = self._acm_layer(
            h, adj_orig, self.lin_lp1, self.lin_hp1, self.lin_id1, self.att1, self.norm1
        )
        h = self._acm_layer(
            h, adj_orig, self.lin_lp2, self.lin_hp2, self.lin_id2, self.att2, self.norm2
        )
        return self.cls(h)


class Polynormer(nn.Module):
    """
    Polynormer (ICLR 2024): Polynomial-Expressive Linear Graph Transformer
      结合局部图卷积与全局 O(N) 线性多项式注意力 (h * GlobalAttn(h))，
      避免 O(N^2) 显存爆炸，适合大规模异配图。
    """

    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.local_lins = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.local_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )

        # 全局线性多项式注意力层
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.beta = nn.Linear(hidden_dim, 1)
        self.global_norm = nn.LayerNorm(hidden_dim)

        self.cls = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, adj_orig=None, **kwargs):
        if adj_orig is None:
            raise ValueError("adj_orig is required for Polynormer")

        # 1. 局部消息传递阶段（带残差）
        h = self.enc(x)
        for lin, norm in zip(self.local_lins, self.local_norms):
            h_neigh = torch.sparse.mm(adj_orig, h)
            h = h + F.dropout(
                F.relu(norm(lin(h_neigh))), p=self.dropout, training=self.training
            )

        # 2. 全局 O(N) 线性多项式注意力阶段
        q = torch.sigmoid(self.q_proj(h))
        k = torch.sigmoid(self.k_proj(h))
        v = self.v_proj(h)

        # 利用结合律先算 K^T V: [d, d]，避免 [N, N] 矩阵
        kv = torch.matmul(k.T, v)
        k_sum = k.sum(dim=0, keepdim=True) + 1e-6
        denom = (q * k_sum).sum(dim=-1, keepdim=True) + 1e-6
        attn_out = torch.matmul(q, kv) / denom

        # 多项式交互 + 门控融合
        beta = torch.sigmoid(self.beta(h))
        h_global = self.global_norm(h * attn_out)
        h = (1.0 - beta) * h + beta * F.dropout(
            F.relu(h_global), p=self.dropout, training=self.training
        )
        return self.cls(h)


class ResidualSemanticLayer(nn.Module):
    """Three-way structural softmax plus an independent semantic residual.

    Reuses all structural and semantic projections of the original layer.
    The fourth logged coefficient is a sigmoid gate, not a softmax weight.
    """
    def __init__(self, base, hidden_dim, mode, gate_bias):
        super().__init__()
        for name in ('lin_id', 'norm_id', 'lin_lp', 'norm_lp',
                     'lin_hp', 'norm_hp', 'lin_sem', 'norm_sem', 'out_norm'):
            setattr(self, name, getattr(base, name))
        self.dropout = base.dropout
        self.router = nn.Linear(3 * hidden_dim, 3)
        self.mode = mode
        if mode == 'v2_node':
            self.sem_gate = nn.Linear(2 * hidden_dim, 1)
            nn.init.zeros_(self.sem_gate.weight)
            nn.init.constant_(self.sem_gate.bias, gate_bias)
        elif mode == 'v2_global':
            self.sem_logit = nn.Parameter(torch.tensor(float(gate_bias)))
        else:
            raise ValueError(mode)

    def forward(self, h, adj_orig=None, adj_sem=None):
        if adj_orig is None or adj_sem is None:
            raise ValueError('V2 needs both adjacency matrices')
        agg = torch.sparse.mm(adj_orig, h)
        views = [
            F.relu(self.norm_id(self.lin_id(h))),
            F.relu(self.norm_lp(self.lin_lp(agg))),
            F.relu(self.norm_hp(self.lin_hp(h - agg))),
        ]
        weights = F.softmax(self.router(torch.cat(views, dim=-1)), dim=-1)
        structural = (weights.unsqueeze(-1) * torch.stack(views, dim=1)).sum(1)
        semantic = F.relu(self.norm_sem(self.lin_sem(torch.sparse.mm(adj_sem, h))))
        if self.mode == 'v2_node':
            gate = torch.sigmoid(self.sem_gate(torch.cat([structural, semantic], dim=-1)))
        else:
            gate = torch.sigmoid(self.sem_logit).expand(h.size(0), 1)
        fused = structural + gate * semantic
        out = self.out_norm(h + F.dropout(fused, p=self.dropout, training=self.training))
        return out, torch.cat([weights, gate], dim=-1)
