import torch, torch.nn as nn
from configs.blocks_config import *


class SeqEmbedding(nn.Module):
	def __init__(self, config: ModelConfig):
		super().__init__()
		self.C = 3
		self.emb = nn.ModuleList([nn.Embedding(config.vocab_seq_size + 2, config.hidden_dim) for i in range(self.C)])
		self.mask_id = [config.vocab_seq_size + 1 for i in range(self.C)]
		self.pos = nn.Embedding(config.max_len + 2, config.hidden_dim)
		self.ln = nn.LayerNorm(config.hidden_dim)

	def forward(self, x_ids, p=0.15):
		if x_ids.shape[1] == 3:
			x_ids = x_ids.permute(0, 2, 1).contiguous()
		B, L, C = x_ids.shape
		mask_bool = (torch.rand(B, L, self.C, device=x_ids.device) < p)
		labels = x_ids.clone()
		rand = torch.rand(B, L, self.C, device=x_ids.device)
		for k in range(self.C):
			Vk = self.emb[k].num_embeddings - 2
			cond = mask_bool[..., k] & (rand[..., k] < 0.85)
			x_ids[..., k][cond] = self.mask_id[k]
			cond = mask_bool[..., k] & (rand[..., k] >= 0.85)
			if cond.any():
				x_ids[..., k][cond] = torch.randint(0, Vk, (int(cond.sum().item()),), device=x_ids.device)
		tok = 0
		for k in range(self.C):
			tok_k = self.emb[k](x_ids[..., k])
			tok = tok_k if k == 0 else tok + tok_k
		tok = tok / (self.C ** 0.5)
		tok = self.ln(tok)
		return tok, labels, mask_bool


class TabEmbedding(nn.Module):
	def __init__(self, config: ModelConfig):
		super().__init__()
		self.K = len(config.vocab_tab_sizes)
		self.tab_emb = nn.ModuleList([nn.Embedding(v + 2, config.hidden_dim) for v in config.vocab_tab_sizes])
		self.field_bias = nn.Parameter(torch.zeros(self.K, config.hidden_dim))
		self.ln = nn.LayerNorm(config.hidden_dim)

	def forward(self, tab_ids):
		reps = []
		for j in range(self.K):
			e = self.tab_emb[j](tab_ids[:, j]) + self.field_bias[j]
			reps.append(e)
		T = torch.stack(reps, dim=1)
		t = T.mean(dim=1, keepdim=True)
		t = self.ln(t)
		return t


class Encoder(nn.Module):
	def __init__(self, config: ModelConfig):
		super().__init__()
		self.config = config
		layer = nn.TransformerEncoderLayer(d_model=config.hidden_dim, nhead=config.nhead,
										   dim_feedforward=config.ffn_mult * config.hidden_dim, dropout=config.dropout,
										   batch_first=True, norm_first=True)
		self.enc = nn.TransformerEncoder(layer, config.num_layers)
		self.norm = nn.LayerNorm(config.hidden_dim)

	def forward(self, x):
		h = self.enc(x)
		return self.norm(h)


class MLMHead(nn.Module):
	def __init__(self, config: ModelConfig):
		super().__init__()
		self.heads = nn.ModuleList(
			[nn.Linear(config.hidden_dim, config.vocab_seq_size + 2, bias=False) for i in range(3)])

	def forward(self, h_time):
		return [head(h_time) for head in self.heads]


class BinaryHead(nn.Module):
	def __init__(self, config: ModelConfig, use_tab=True):
		super().__init__()
		self.use_tab = use_tab
		in_dim = config.hidden_dim * (2 if use_tab else 1)
		self.mlp = nn.Linear(in_dim, 1)

	def forward(self, h_cls, h_tab=None):
		if self.use_tab and h_tab is not None:
			z = torch.cat([h_cls, h_tab], dim=-1)
		else:
			z = h_cls
		return self.mlp(z)


class Model(nn.Module):
	def __init__(self, config: ModelConfig):
		super().__init__()
		self.seq_emb = SeqEmbedding(config=config)
		self.tab_emb = TabEmbedding(config=config)
		self.pos = nn.Embedding(config.max_len + 2, config.hidden_dim)
		self.cls = nn.Parameter(torch.zeros(1, 1, config.hidden_dim))
		nn.init.trunc_normal_(self.cls, std=0.02)
		self.encoder = Encoder(config=config)
		self.mlm_head = MLMHead(config=config)
		self.binary_heads = nn.ModuleList([BinaryHead(config=config, use_tab=True) for _ in range(config.num_labels)])
		self._tie_weights()

	def _tie_weights(self):
		self.mlm_head.heads[0].weight = self.seq_emb.emb[0].weight
		self.mlm_head.heads[1].weight = self.seq_emb.emb[1].weight
		self.mlm_head.heads[2].weight = self.seq_emb.emb[2].weight

	def _freeze_binary_heads(self):
		for name, param in self.binary_heads.named_parameters():
			param.requires_grad = False

	def forward_encoder(self, seq_ids, tab_ids, mlm_p: float):
		h_time, labels, mask_bool = self.seq_emb(seq_ids, p=mlm_p)
		B, L, H = h_time.shape
		h_tab = self.tab_emb(tab_ids)
		cls = self.cls.expand(B, 1, H)
		pos = self.pos(torch.arange(0, L + 2, device=h_time.device)).unsqueeze(0)
		x = torch.cat([cls, h_time, h_tab], dim=1) + pos
		h = self.encoder(x)
		return h, (h_time, labels, mask_bool, L)

	def get_features(self, seq_ids, tab_ids):
		h, _ = self.forward_encoder(seq_ids, tab_ids, mlm_p=0)
		h_cls = h[:, 0, :]
		h_tab_enc = h[:, -1, :]
		return h_cls, h_tab_enc

	def forward(self, seq_ids, tab_ids, task='mlm'):
		if task == 'mlm':
			h, pack = self.forward_encoder(seq_ids, tab_ids, mlm_p=0.15)
			h_time_out = h[:, 1:1 + pack[-1], :]
			logits_list = self.mlm_head(h_time_out)
			return logits_list, pack[1], pack[2]
		else:
			h_cls, h_tab_enc = self.get_features(seq_ids, tab_ids)
			logits = [head(h_cls, h_tab_enc) for head in self.binary_heads]
			return logits
