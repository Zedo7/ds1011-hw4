import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import (
    initialize_model,
    initialize_optimizer_and_scheduler,
    save_model,
    load_model_from_checkpoint,
    setup_wandb,
)
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records
from transformers import T5TokenizerFast

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0


def get_args():
    """
    Arguments for training. Defaults match the stable setup.
    """
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")

    # Optim / schedule
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"])
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--scheduler_type', type=str, default="linear", choices=["none", "cosine", "linear"])
    parser.add_argument('--num_warmup_epochs', type=int, default=1)

    # Training loop
    parser.add_argument('--max_n_epochs', type=int, default=20)
    parser.add_argument('--patience_epochs', type=int, default=5)

    # Logging / naming
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--experiment_name', type=str, default='experiment')

    # Data
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    return parser.parse_args()


# ---------- Small helper for safer SQL outputs ----------
import re
def clean_sql(s: str) -> str:
    s = s.strip()
    # strip triple backticks or ```sql fences if present
    if s.startswith("```"):
        s = s.strip("`")
        s = re.sub(r'^\s*sql', '', s, flags=re.IGNORECASE).strip()
    # collapse whitespace
    s = re.sub(r'\s+', ' ', s).strip()
    # only ensure a single trailing semicolon (no truncation!)
    if s and s[-1] != ';':
        s = s + ';'
    # normalize accidental double semicolons
    s = re.sub(r';+\s*$', ';', s)
    return s


def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_f1 = -1.0
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    args.checkpoint_dir = checkpoint_dir

    gt_sql_path = os.path.join('data', 'dev.sql')
    gt_record_path = os.path.join('records', 'ground_truth_dev.pkl')
    model_sql_path = os.path.join('results', f't5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join('records', f't5_{model_type}_{args.experiment_name}_dev.pkl')

    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
            args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path
        )
        print(f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if args.use_wandb:
            wandb.log(
                {
                    'train/loss': tr_loss,
                    'dev/loss': eval_loss,
                    'dev/record_f1': record_f1,
                    'dev/record_em': record_em,
                    'dev/sql_em': sql_em,
                    'dev/error_rate': error_rate,
                },
                step=epoch,
            )

        improved = record_f1 > best_f1
        if improved:
            best_f1 = record_f1
            epochs_since_improvement = 0
            print(f"NEW BEST F1: {best_f1:.4f}")
        else:
            epochs_since_improvement += 1

        # save latest and best
        save_model(checkpoint_dir, model, best=False)
        if improved:
            save_model(checkpoint_dir, model, best=True)

        if epochs_since_improvement >= args.patience_epochs:
            break


def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0.0
    total_batches = 0

    for batch in tqdm(train_loader):
        optimizer.zero_grad()

        # handle both 4- and 5-tuples
        if len(batch) == 5:
            encoder_input, encoder_mask, _, decoder_targets, _ = batch
        else:
            encoder_input, encoder_mask, _, decoder_targets = batch

        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        # mask PADs to -100 for T5 loss
        labels = decoder_targets.clone()
        labels[labels == PAD_IDX] = -100

        outputs = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            labels=labels,  # T5 handles the shifting internally
        )
        loss = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            total_loss += loss.item()
            total_batches += 1

    return total_loss / max(1, total_batches)


def eval_epoch(args, model, dev_loader, gt_sql_pth, model_sql_path, gt_record_path, model_record_path):
    """
    Evaluate on dev:
      - token-level CE using labels (PAD -> -100)
      - generation with num_beams=4, max_new_tokens=96
      - light SQL cleaning
      - compute SQL EM / Record EM / Record F1 + error rate
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    preds = []

    tok = T5TokenizerFast.from_pretrained("google-t5/t5-small")

    with torch.no_grad():
        for batch in tqdm(dev_loader):
            if len(batch) == 5:
                encoder_input, encoder_mask, _, decoder_targets, _ = batch
            else:
                encoder_input, encoder_mask, _, decoder_targets = batch

            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)

            # CE loss (mask pads)
            labels = decoder_targets.clone()
            labels[labels == PAD_IDX] = -100

            outputs = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                labels=labels,
            )
            loss = outputs.loss
            nonpad = int(labels.ne(-100).sum().item())
            total_loss += loss.item() * max(1, nonpad)
            total_tokens += max(1, nonpad)

            # Stable decoding (fast & reliable)
            gen_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_new_tokens=256,   # baseline used longer generations
                num_beams=6,
                do_sample=False
            )
            texts = [tok.decode(ids, skip_special_tokens=True).strip() for ids in gen_ids]
            preds.extend([clean_sql(t) for t in texts])      # <-- no clean_sql here

    avg_loss = total_loss / max(1, total_tokens)

    # Save + compute metrics
    save_queries_and_records(preds, model_sql_path, model_record_path)
    sql_em, record_em, record_f1, err_msgs = compute_metrics(
        gt_sql_pth, model_sql_path, gt_record_path, model_record_path
    )
    error_rate = (sum(1 for e in err_msgs if e) / max(1, len(err_msgs))) if err_msgs is not None else 0.0

    # quick SQL-mode sanity check
    def _starts_sql(s):
        u = s.strip().upper()
        return u.startswith("SELECT") or u.startswith("WITH")
    sel_rate = sum(_starts_sql(p) for p in preds) / max(1, len(preds))
    print(f"[Debug] SELECT/WITH rate on dev: {sel_rate:.1%}")

    return avg_loss, record_f1, record_em, sql_em, error_rate


def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    model.eval()
    preds = []
    tok = T5TokenizerFast.from_pretrained("google-t5/t5-small")

    with torch.no_grad():
        for batch in tqdm(test_loader):
            if len(batch) == 3:
                encoder_input, encoder_mask, _ = batch
            else:
                encoder_input, encoder_mask = batch[0], batch[1]

            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)

            gen_ids = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_new_tokens=256,   # match eval
                num_beams=6,
                do_sample=False
            )
            texts = [tok.decode(ids, skip_special_tokens=True).strip() for ids in gen_ids]
            preds.extend([clean_sql(t) for t in texts])      # <-- no clean_sql here


    save_queries_and_records(preds, model_sql_path, model_record_path)
    print(f"Saved test predictions to {model_sql_path} and records to {model_record_path}")


def main():
    args = get_args()
    if args.use_wandb:
        setup_wandb(args)

    # Data / model / optim
    train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size)
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Load best and evaluate on dev, then run test
    model = load_model_from_checkpoint(args, best=True)
    model.eval()

    model_type = 'ft' if args.finetune else 'scr'

    # Dev
    experiment_name = 'ft_experiment'
    gt_sql_path = os.path.join('data', 'dev.sql')
    gt_record_path = os.path.join('records', 'ground_truth_dev.pkl')
    dev_sql_path = os.path.join('results', f't5_{model_type}_{args.experiment_name}_dev.sql')
    dev_rec_path = os.path.join('records', f't5_{model_type}_{args.experiment_name}_dev.pkl')

    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(
        args, model, dev_loader, gt_sql_path, dev_sql_path, gt_record_path, dev_rec_path
    )
    print(f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}")
    print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    import shutil
    os.makedirs('results', exist_ok=True)
    os.makedirs('records', exist_ok=True)
    os.makedirs('tests', exist_ok=True)

    # Generate as usual (you can keep your preferred experiment_name for checkpoints)
    test_sql = os.path.join('results', f't5_{model_type}_{experiment_name}_test.sql')
    test_pkl = os.path.join('records', f't5_{model_type}_{experiment_name}_test.pkl')  # <-- fixed missing underscore

    test_inference(args, model, test_loader, test_sql, test_pkl)

    # ALSO copy to the canonical filenames/locations Gradescope expects:
    shutil.copyfile(test_sql, os.path.join('tests', 't5_ft_experiment_test.sql'))
    shutil.copyfile(test_pkl, os.path.join('tests', 't5_ft_experiment_test.pkl'))


if __name__ == "__main__":
    main()
