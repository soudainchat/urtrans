from configs.config import *


class ModelConfig:
	hidden_dim: int = HIDDEN_DIM
	num_layers: int = NUM_LAYERS
	num_labels: int = UNIQUE_TARGETS
	vocab_seq_size: int = VOCAB_SEQ_SIZE
	vocab_tab_sizes: list[int] = VOCAB_TAB_SIZES
	nhead: int = NHEAD
	max_len: int = 200
	ffn_mult: int = 2
	dropout: float = 0.1


class MLMConfig:
	lr: float = 3e-4
	batch_size: int = BATCH_SIZE
	batch_size_eval: int = BATCH_SIZE_EVAL
	num_epochs: int = NUM_EPOCHS_MLM
	weight_decay: float = 1e-2
	total_steps: int = 56390
	warmup_steps: int = 1000


class FTConfig:
	lr: float = 3e-4
	batch_size: int = 512
	batch_size_eval: int = BATCH_SIZE_EVAL
	num_epochs: int = NUM_EPOCHS_FT
	weight_decay: float = 1e-2
	total_steps: int = 56390
	warmup_steps: int = 1000
