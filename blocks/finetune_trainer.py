import sys
import time
import torch
import numpy as np
import pandas as pd
from loss import FocalLoss
from configs.config import *
from sklearn.metrics import roc_auc_score
from torch.nn.utils import clip_grad_norm_
from transformers import get_cosine_schedule_with_warmup


class MultiLabelTrainer:
	def __init__(self, model, val_loader, label_id, label_name, train_config, train_loader=None,
				 device=f'cuda:{DEVICE}', threshold=0.5):
		self.model = model.to(device)
		self.train_loader = train_loader
		self.val_loader = val_loader
		self.device = device
		self.train_config = train_config
		self.label_id = label_id
		self.label_name = label_name
		self.th = threshold
		self.th_per_class = None
		self.best_vloss = float("inf")
		self.loss_fn = FocalLoss(pos_weight=None, gamma=2.0).to(self.device)

	@staticmethod
	def _meter(C):
		z = torch.zeros(C, dtype=torch.long)
		return {'tp': z.clone(), 'fp': z.clone(), 'fn': z.clone(), 'n': 0}

	@staticmethod
	def _compute_micro_macro(meter, logits_list=None, targets=None):
		tp = meter["tp"].double()
		fp = meter["fp"].double()
		fn = meter["fn"].double()
		TP = tp.sum()
		FP = fp.sum()
		FN = fn.sum()
		prec = TP / (TP + FP + 1e-8)
		rec = TP / (TP + FN + 1e-8)
		f1 = 2 * prec * rec / (prec + rec + 1e-8)
		prec_c = tp / (tp + fp + 1e-8)
		rec_c = tp / (tp + fn + 1e-8)
		f1_c = 2 * prec_c * rec_c / (prec_c + rec_c + 1e-8)
		auc_c = []
		micro_auc = float('nan')
		if logits_list is not None and targets is not None:
			probs = torch.sigmoid(torch.cat(logits_list, dim=0)).cpu().numpy()
			labels = torch.cat(targets, dim=0).cpu().numpy()
			if len(np.unique(labels)) > 1:
				micro_auc = roc_auc_score(labels, probs)
			auc_c = []
			for i in range(len(logits_list)):
				if len(np.unique(targets[i].cpu().numpy())) > 1:
					auc_c.append(roc_auc_score(targets[i].cpu().numpy(), torch.sigmoid(logits_list[i]).cpu().numpy()))
				else:
					auc_c.append(float('nan'))
			auc_c = np.array(auc_c)
		return float(prec), float(rec), float(f1), float(prec_c.mean()), float(rec_c.mean()), float(
			f1_c.mean()), micro_auc, np.nanmean(auc_c)

	def train_heads_separately(self):
		for name, p in self.model.named_parameters():
			if name.startswith('encoder') or name.startswith('binary_heads'):
				p.requires_grad = True
			else:
				p.requires_grad = False

		print(f"[SEP HEADS] start (epochs={self.train_config.num_epochs})", flush=True)
		sys.stdout.flush()
		best_auc_per_head = 0.6

		head = self.model.binary_heads[self.label_id]
		for p in head.parameters():
			p.requires_grad = True

		opt = torch.optim.AdamW([{'params': self.model.encoder.parameters(), 'lr': 8e-6},
								 {'params': head.parameters(), 'lr': 8e-4}],
								weight_decay=self.train_config.weight_decay)
		sched = get_cosine_schedule_with_warmup(opt, self.train_config.warmup_steps, self.train_config.total_steps)

		print(f"[HEAD {self.label_id} - {self.label_name}] training", flush=True)
		self.model.train(True)

		for ep in range(1, self.train_config.num_epochs + 1):
			running_loss = 0.0
			window_meter = self._meter(1)
			t0 = time.time()
			for step, batch in enumerate(self.train_loader):
				h_cls, h_tab_enc = self.model.get_features(batch['features'].to(self.device),
														   batch['tabular_features'].to(self.device))
				y = batch['labels'].to(self.device).float()
				with torch.cuda.amp.autocast(enabled=self.device.startswith("cuda"), dtype=torch.float32):
					logits = head(h_cls, h_tab_enc).squeeze()
					loss = self.loss_fn(logits, y)
				opt.zero_grad(set_to_none=True)
				loss.backward()
				clip_grad_norm_(head.parameters(), 1)
				opt.step()
				sched.step()
				running_loss += float(loss.item())
				self._update_running_metrics_single(logits.detach(), y, window_meter)
				if (step + 1) % 50 == 0:
					mi_p, mi_r, mi_f1, ma_p, ma_r, ma_f1, mi_auc, ma_auc = self._compute_micro_macro(
						window_meter, [torch.cat(window_meter["logits"], dim=0)],
						[torch.cat(window_meter["targets"], dim=0)])
					print(f"[HEAD {self.label_id} - {self.label_name}][epoch {ep}][TRAIN] step {(step + 1)} "
						  f"P/R/F1 {mi_p:.3f}/{mi_r:.3f}/{mi_f1:.3f}  "
						  f"AUC {mi_auc:.3f}  ", flush=True)
					running_loss = 0.0
					window_meter = self._meter(1)
					t1 = time.time()
					vloss, best_th, auc, f1 = self._evaluate_quick_single(self.label_id, self.val_loader)
					print(
						f"[HEAD {self.label_id} - {self.label_name}][EVAL] step {(step + 1)} (F1={f1:.3f},\
						 vloss={vloss:.4f}, auc={auc:.3f})",
						flush=True)
					t_end = time.time()
					print(f"Eval time: {t_end - t1:.1f}s")
					if auc > best_auc_per_head:
						best_auc_per_head = auc
						checkpoint_path = f"checkpoints/heads/head_{self.label_name}.pt"
						torch.save(head.state_dict(), checkpoint_path)
						print(
							f"[HEAD {self.label_id}] saved best checkpoint to {checkpoint_path} \
							(P/R/F1={mi_p:.3f}/{mi_r:.3f}/{mi_f1:.3f}, vloss={vloss:.4f}, auc={auc:.3f})",
							flush=True)
			vloss, best_th, auc, f1 = self._evaluate_quick_single(self.label_id, self.val_loader)
			if best_th is not None:
				if self.th_per_class is None:
					self.th_per_class = torch.full((UNIQUE_TARGETS,), 0.5, device=self.device)
				self.th_per_class[self.label_id] = best_th
			print(
				f"[HEAD {self.label_id}] epoch {ep} quick_val_loss={vloss:.4f}  \
				th={best_th if best_th is not None else 'None'}  auc={auc:.3f}  f1={f1:.4f}",
				flush=True)
		for p in head.parameters():
			p.requires_grad = False
		self.th = float(self.th_per_class.mean())
		for p in self.model.parameters():
			p.requires_grad = True

	@torch.no_grad()
	def _evaluate_quick_single(self, label_id, val_loader):
		self.model.eval()
		loss_sum = 0.0
		n_steps = 0
		seen = 0
		logits_buf, y_buf = [], []
		for b_ix, batch in enumerate(val_loader):
			h_cls, h_tab_enc = self.model.get_features(batch['features'].to(self.device),
													   batch['tabular_features'].to(self.device))
			y = batch["labels"].to(self.device).float()
			with torch.cuda.amp.autocast(enabled=self.device.startswith("cuda"), dtype=torch.float32):
				logits = self.model.binary_heads[label_id](h_cls, h_tab_enc).squeeze()
				loss = self.loss_fn(logits, y)
			loss_sum += float(loss.item())
			n_steps += 1
			logits_buf.append(logits.detach().cpu())
			y_buf.append(y.cpu())
			seen += y.size(0)

		vloss = loss_sum / max(1, n_steps)
		best_th = self._best_threshold_single(logits_buf, y_buf)
		probs = torch.sigmoid(torch.cat(logits_buf, 0)).numpy()
		labels = torch.cat(y_buf, 0).numpy()
		auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else float('nan')
		P = torch.sigmoid(torch.cat(logits_buf, 0))
		T = torch.cat(y_buf, 0).float()
		pred = (P >= best_th).float()
		tp = (pred * T).sum().item()
		fp = (pred * (1 - T)).sum().item()
		fn = ((1 - pred) * T).sum().item()
		prec = tp / (tp + fp + 1e-8)
		rec = tp / (tp + fn + 1e-8)
		f1 = 2 * prec * rec / (prec + rec + 1e-8)
		print(f"[HEAD {label_id}] val samples: {len(labels)}, positive samples: {int((labels > 0.5).sum())}")
		return vloss, best_th, auc, f1

	@staticmethod
	def _best_threshold_single(logits_list, y_list):
		P = torch.sigmoid(torch.cat(logits_list, 0))
		T = torch.cat(y_list, 0).float()
		coarse = torch.linspace(0.01, 0.99, 33, device=P.device)
		best_f1, best_th = -1.0, 0.5
		for th in coarse:
			pred = (P >= th).float()
			tp = (pred * T).sum()
			fp = (pred * (1 - T)).sum()
			fn = ((1 - pred) * T).sum()
			f1 = (2 * tp) / (2 * tp + fp + fn + 1e-8)
			f1 = float(f1)
			if f1 > best_f1:
				best_f1, best_th = f1, float(th)
		lo = max(0.01, best_th - 0.1)
		hi = min(0.99, best_th + 0.1)
		fine = torch.linspace(lo, hi, 41, device=P.device)
		for th in fine:
			pred = (P >= th).float()
			tp = (pred * T).sum()
			fp = (pred * (1 - T)).sum()
			fn = ((1 - pred) * T).sum()
			f1 = (2 * tp) / (2 * tp + fp + fn + 1e-8)
			f1 = float(f1)
			if f1 > best_f1:
				best_f1, best_th = f1, float(th)
		return best_th

	def _update_running_metrics_single(self, logits, y, meter):
		probs = torch.sigmoid(logits)
		th = self.th
		p = (probs >= th).to(torch.long)
		t = (y > 0.5).to(torch.long)
		meter["tp"] += (p & t).sum().cpu()
		meter["fp"] += (p & (1 - t)).sum().cpu()
		meter["fn"] += ((1 - p) & t).sum().cpu()
		meter["n"] += y.size(0)
		meter.setdefault("logits", []).append(logits.detach().cpu())
		meter.setdefault("targets", []).append(y.cpu())

	@torch.no_grad()
	def predict_dataset_labels(self, val_loader, label_id):
		self.model.eval()
		predictions, subs_ids, probs, trues = [], [], [], []
		for b_ix, batch in enumerate(val_loader):
			sub = int(batch['subs_id'][0])
			subs_ids.append(sub)
			trues.append(int(batch['labels'][0]))
			batch = {k: v.to(self.device) for k, v in batch.items() if k != 'subs_id'}
			with torch.cuda.amp.autocast(enabled=self.device.startswith("cuda"), dtype=torch.float32):
				logits_list = self.model(batch["features"].to(self.device), batch["tabular_features"].to(self.device),
										 task="cls")
			P = torch.sigmoid(logits_list[label_id])
			th_per_class = self.th_per_class.cpu() if self.th_per_class is not None else torch.full((UNIQUE_TARGETS,),
																									0.5)
			pred = (P >= th_per_class.to(P.device)).long()
			predictions.append(pred.cpu().numpy()[:, label_id][0])
			probs.append(P.detach().cpu().numpy()[0][0])
			if b_ix % 1000 == 0:
				print(f"[PREDICT] Processed {b_ix + 1} batches")
		print(len(predictions))
		pred_df = pd.DataFrame(predictions, columns=[f"label_{label_id}"])
		pred_df['subs_id'] = subs_ids
		pred_df['prob'] = probs
		pred_df['trues'] = trues
		return pred_df
