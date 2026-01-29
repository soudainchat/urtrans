import torch
import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset, DataLoader


class PerLabelBalancedDataset(Dataset):
	def __init__(self, parquet_path, label_name):
		table = pq.read_table(parquet_path, columns=['features', 'tabular_features', label_name, 'subs_id'])
		df = table.to_pandas()

		self.features = torch.tensor(df['features'].tolist(), dtype=torch.long)
		self.tabular = torch.tensor(df['tabular_features'].tolist(), dtype=torch.long)
		self.labels = torch.tensor(df[label_name].values, dtype=torch.long)
		self.subs_id = torch.tensor(df['subs_id'].astype(int).values, dtype=torch.long)

		print(f"[Dataset] {parquet_path}: {len(self)} samples, "
			  f"pos ratio = {self.labels.mean():.4f}")

	def __len__(self):
		return len(self.labels)

	def __getitem__(self, idx):
		return {
			'features': self.features[idx],
			'tabular_features': self.tabular[idx],
			'labels': self.labels[idx],
			'subs_id': self.subs_id[idx],
		}

def collate_fn(batch):
	seqs = [torch.tensor(b["features"], dtype=torch.long) for b in batch]
	tabs = [torch.tensor(b["tabular_features"], dtype=torch.long) for b in batch]
	labels = [torch.tensor(b["labels"], dtype=torch.long) for b in batch]
	subs = [b["subs_id"] for b in batch]

	seqs = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
	tabs = torch.stack(tabs)
	labels = torch.stack(labels)

	return {
		"features": seqs,
		"tabular_features": tabs,
		"labels": labels,
		"subs_id": subs
	}

def worker_init_fn(worker_id):
	np.random.seed(np.random.get_state()[1][0] + worker_id)

def get_balanced_dataloader(parquet_path, label_name, batch_size=512, num_workers=8, shuffle=True):
	dataset = PerLabelBalancedDataset(parquet_path, label_name)
	return DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		num_workers=num_workers,
		pin_memory=True,
		drop_last=False,
		collate_fn=collate_fn
	)
