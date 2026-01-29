from configs.config import DEVICE
import time
from collections import defaultdict
from torch.nn.utils import clip_grad_norm_
import math
from transformers import get_cosine_schedule_with_warmup
from scripts.utils.utils import *


class MLMTrainer:
	def __init__(self, base_model, train_loader, val_loader, train_config, device=f'cuda:{DEVICE}', grad_accum=0):
		self.model = base_model.to(device)
		self.train_config = train_config
		self.device = device
		self.grad_accum = grad_accum
		self.train_loader = train_loader
		self.val_loader = val_loader

		groups = param_groups(self.model, weight_decay=self.train_config.weight_decay)
		self.opt = torch.optim.AdamW(groups, lr=self.train_config.lr)
		self.sched = get_cosine_schedule_with_warmup(self.opt, self.train_config.warmup_steps,
													 self.train_config.total_steps)

	def train_epoch(self, epoch):
		self.model.train(True)
		running_loss = 0.0
		last_log_step = 0
		best_acc = 0
		t0 = time.time()
		for b_ix, batch in enumerate(self.train_loader):
			batch = {k: v.to(self.device) for k, v in batch.items() if k != "subs_id"}
			with torch.cuda.amp.autocast(enabled=(self.device.startswith("cuda")), dtype=torch.float32):
				logits_list, labels, mask_bool = self.model(batch["features"], batch["tabular_features"], task='mlm')
				loss, acc, acc_by_ch = mlm_loss_and_acc(logits_list, labels, mask_bool)
			self.opt.zero_grad()
			loss.backward()
			clip_grad_norm_(self.model.parameters(), 1)
			self.opt.step()
			self.sched.step()
			running_loss += float(loss.item())
			if (b_ix + 1) % 2000 == 0:
				print(f"STEP {(b_ix + 1)}, time for 2000 steps {time.time() - t0:.1f}s")
				t0 = time.time()
			if (b_ix + 1) % 10_000 == 0:
				t0 = time.time()
				avg = running_loss / ((b_ix + 1) - last_log_step)
				last_log_step = (b_ix + 1)
				msg = f"[MLM][epoch {epoch}] step {(b_ix + 1)} avg_loss {avg:.4f} acc {acc * 100:.2f}% \
						ch={','.join(f'{a * 100:.1f}' for a in acc_by_ch)}  dt={time.time() - t0:.1f}s"
				print(msg)
				running_loss = 0.0
				acc = self.evaluate(epoch)
				print(f"time for evaluation: {time.time() - t0:.1f}s")
				if acc > best_acc:
					best_acc = acc
					checkpoint_path = f"pretrain_best_smaller.pt"
					torch.save(self.model.state_dict(), checkpoint_path)
					print(f"[MLM][epoch {epoch}] Saved best checkpoint to {checkpoint_path} best_acc {acc * 100:.2f}%",
						  flush=True)
			with torch.cuda.device(DEVICE):
				torch.cuda.empty_cache()

	@torch.no_grad()
	def evaluate(self, epoch):
		self.model.eval()
		loss_sum = 0.0
		n_steps = 0
		corr = 0
		tot = 0
		corr_ch = defaultdict(int)
		tot_ch = defaultdict(int)
		acc_micro = 0
		for b_ix, batch in enumerate(self.val_loader):
			batch = {k: v.to(self.device) for k, v in batch.items() if k != "subs_id"}
			with torch.cuda.amp.autocast(enabled=self.device.startswith("cuda"), dtype=torch.float32):
				logits_list, labels, mask_bool = self.model(batch["features"], batch["tabular_features"], task='mlm')
				loss, acc, acc_by_ch = mlm_loss_and_acc(logits_list, labels, mask_bool)
			loss_sum += float(loss.item())
			n_steps += 1
			corr += int(acc * 1e6)
			tot += int(1e6)
			for k, a in enumerate(acc_by_ch):
				if not math.isnan(a):
					corr_ch[k] += int(a * 1e6)
					tot_ch[k] += int(1e6)
			acc_micro = corr / max(1, tot)
			acc_by = [(corr_ch[k] / max(1, tot_ch[k])) for k in sorted(corr_ch.keys())]
			if (b_ix + 1) % 5000 == 0:
				msg = (f"[MLM][epoch {epoch}] val_loss {loss_sum / max(1, n_steps):.4f} \
						acc {acc_micro * 100:.2f}%  ch={','.join(f'{a * 100:.1f}' for a in acc_by)}")
				print(msg)
		return acc_micro

	def fit(self):
		for e in range(1, self.train_config.num_epochs + 1):
			self.train_epoch(e)
			self.evaluate(e)
