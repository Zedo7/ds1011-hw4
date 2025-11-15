import os
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from transformers import T5TokenizerFast
import torch

PAD_IDX = 0


class T5Dataset(Dataset):
    def __init__(self, data_folder, split):
        """
        Data processing for the T5 model.

        Notes:
        - Uses 'google-t5/t5-small' tokenizer for both encoder and decoder.
        - For T5, the decoder start token is PAD (id=0). We expose it as bos_id.
        - Behavior differs on test split (no SQL targets).
        """
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        self.encoder_ids, self.decoder_targets, self.raw_x, self.raw_y = self.process_data(
            data_folder, split, self.tokenizer
        )
        # T5 uses PAD (0) as decoder_start_token_id
        self.bos_id = self.tokenizer.pad_token_id

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f"{split}.nl")
        x_lines = load_lines(nl_path)

        if split != "test":
            sql_path = os.path.join(data_folder, f"{split}.sql")
            y_lines = load_lines(sql_path)
            assert len(x_lines) == len(y_lines), "NL and SQL counts must match"
        else:
            y_lines = None

        enc_ids = []
        dec_targets = [] if split != "test" else None

        for i, x in enumerate(x_lines):
            # Prefix helps T5 stay in SQL “mode”
            prefixed_input = f"translate English to SQL: {x}"
            enc = tokenizer.encode(
                prefixed_input, add_special_tokens=True, truncation=True, max_length=512
            )
            enc_ids.append(torch.tensor(enc, dtype=torch.long))

            if y_lines is not None:
                y = y_lines[i]
                tgt = tokenizer.encode(
                    y, add_special_tokens=True, truncation=True, max_length=512
                )
                dec_targets.append(torch.tensor(tgt, dtype=torch.long))

        return enc_ids, dec_targets, x_lines, y_lines

    def __len__(self):
        return len(self.encoder_ids)

    def __getitem__(self, idx):
        if self.split == "test":
            return self.encoder_ids[idx], self.bos_id, self.raw_x[idx]
        else:
            return (
                self.encoder_ids[idx],
                self.decoder_targets[idx],
                self.bos_id,
                self.raw_x[idx],
                self.raw_y[idx],
            )


def normal_collate_fn(batch):
    """
    Dynamic padding for train/dev.

    Returns:
        enc_pad:        (B, T)
        enc_mask:       (B, T)   1 = non-pad, 0 = pad
        dec_in_pad:     (B, T')  right-shifted targets with BOS at t=0
        tgt_pad:        (B, T')  original targets
        init_dec:       (B, 1)   BOS token for generation convenience
    """
    enc_list, tgt_list, bos_list = [], [], []
    for item in batch:
        enc, tgt, bos_id, *_ = item
        enc_list.append(enc)
        tgt_list.append(tgt)
        bos_list.append(bos_id)

    # Encoder pad + mask
    enc_pad = pad_sequence(enc_list, batch_first=True, padding_value=PAD_IDX)
    enc_mask = (enc_pad != PAD_IDX).long()

    # Build decoder inputs (shifted right with BOS) and targets
    shifted_inputs, targets = [], []
    bos_token = bos_list[0]  # same across the batch for T5

    for tgt in tgt_list:
        dec_in = torch.cat([torch.tensor([bos_token], dtype=torch.long), tgt[:-1]], dim=0)
        shifted_inputs.append(dec_in)
        targets.append(tgt)

    dec_in_pad = pad_sequence(shifted_inputs, batch_first=True, padding_value=PAD_IDX)
    tgt_pad = pad_sequence(targets, batch_first=True, padding_value=PAD_IDX)

    # Initial decoder input (B,1) for convenience (not required when using labels=)
    init_dec = torch.tensor([bos_token] * len(batch), dtype=torch.long).unsqueeze(1)

    return enc_pad, enc_mask, dec_in_pad, tgt_pad, init_dec


def test_collate_fn(batch):
    """
    Dynamic padding for test-time inference.

    Returns:
        enc_pad:  (B, T)
        enc_mask: (B, T)
        init_dec: (B, 1)  BOS token (for API symmetry; generation uses only encoder ids/mask)
    """
    enc_list, bos_list = [], []
    for item in batch:
        enc, bos_id, *_ = item
        enc_list.append(enc)
        bos_list.append(bos_id)

    enc_pad = pad_sequence(enc_list, batch_first=True, padding_value=PAD_IDX)
    enc_mask = (enc_pad != PAD_IDX).long()
    bos_token = bos_list[0]
    init_dec = torch.tensor([bos_token] * len(batch), dtype=torch.long).unsqueeze(1)

    return enc_pad, enc_mask, init_dec


def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    # pin_memory helps a bit on GPU; num_workers=0 is safest/cross-platform
    dataloader = DataLoader(
        dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(), num_workers=0
    )
    return dataloader


def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines()]
    return lines


def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x = load_lines(os.path.join(data_folder, "test.nl"))
    return train_x, train_y, dev_x, dev_y, test_x
