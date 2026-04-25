"""
distributed_train.py — PyTorch Distributed Data Parallel (DDP) training
Launched via: torchrun --nproc_per_node=2 training/distributed_train.py

Key features:
  - DDP with gradient bucketing for communication efficiency
  - Gradient compression (PowerSGD) to reduce all-reduce bandwidth
  - Mixed precision training (AMP) with GradScaler
  - Checkpoint saving from rank 0 only
  - Per-step throughput and loss logging
"""

import os
import time
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as powerSGD
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, DistributedSampler

from model import TransformerClassifier
from dataset import SyntheticTextDataset


def setup_distributed():
    """Initialize the distributed process group."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup():
    dist.destroy_process_group()


def get_args():
    parser = argparse.ArgumentParser(description="Distributed Transformer Training")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--use_powersgd", action="store_true", default=True,
                        help="Enable PowerSGD gradient compression")
    return parser.parse_args()


def train_epoch(
    model: DDP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: GradScaler,
    rank: int,
    epoch: int,
) -> dict:
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    start = time.time()

    for step, (input_ids, labels) in enumerate(loader):
        input_ids = input_ids.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)

        optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()

        # Mixed precision forward pass
        with autocast():
            logits = model(input_ids)
            loss = criterion(logits, labels)

        # Scaled backward pass + gradient clipping
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        # Metrics
        preds = logits.argmax(dim=-1)
        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

        if rank == 0 and step % 50 == 0:
            elapsed = time.time() - start
            throughput = (step + 1) * loader.batch_size * dist.get_world_size() / elapsed
            print(
                f"[Epoch {epoch}][Step {step}/{len(loader)}] "
                f"loss={loss.item():.4f} | "
                f"throughput={throughput:.0f} samples/s"
            )

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "throughput_samples_per_sec": total_samples / (time.time() - start),
    }


@torch.no_grad()
def evaluate(model: DDP, loader: DataLoader) -> dict:
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()

    for input_ids, labels in loader:
        input_ids = input_ids.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)
        with autocast():
            logits = model(input_ids)
            loss = criterion(logits, labels)
        preds = logits.argmax(dim=-1)
        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    return {
        "val_loss": total_loss / total_samples,
        "val_accuracy": total_correct / total_samples,
    }


def main():
    args = get_args()
    local_rank = setup_distributed()
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    if rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
        print(f"Training with {world_size} GPUs | PowerSGD={args.use_powersgd}")

    # ── Model ────────────────────────────────────────────────────────────────
    model = TransformerClassifier(
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_classes=args.num_classes,
        max_seq_len=args.seq_len,
    ).cuda()

    # Wrap with DDP — bucket_cap_mb controls gradient bucketing granularity
    model = DDP(model, device_ids=[local_rank], bucket_cap_mb=25)

    # PowerSGD gradient compression — reduces all-reduce bandwidth ~10x
    if args.use_powersgd:
        state = powerSGD.PowerSGDState(
            process_group=None,
            matrix_approximation_rank=4,
            start_powerSGD_iter=100,
        )
        model.register_comm_hook(state, powerSGD.powerSGD_hook)
        if rank == 0:
            print("PowerSGD gradient compression enabled (rank=4)")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_dataset = SyntheticTextDataset(size=50000, seq_len=args.seq_len, num_classes=args.num_classes)
    val_dataset = SyntheticTextDataset(size=5000, seq_len=args.seq_len, num_classes=args.num_classes)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, num_workers=4, pin_memory=True)

    # ── Optimizer + Scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ── Training Loop ─────────────────────────────────────────────────────────
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)  # Ensures different shuffling per epoch

        train_metrics = train_epoch(model, train_loader, optimizer, criterion, scaler, rank, epoch)
        val_metrics = evaluate(model, val_loader)
        scheduler.step()

        if rank == 0:
            print(
                f"\n[Epoch {epoch}] "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"train_acc={train_metrics['accuracy']:.4f} | "
                f"val_loss={val_metrics['val_loss']:.4f} | "
                f"val_acc={val_metrics['val_accuracy']:.4f} | "
                f"throughput={train_metrics['throughput_samples_per_sec']:.0f} samples/s\n"
            )

            # Save best checkpoint (rank 0 only to avoid file conflicts)
            if val_metrics["val_accuracy"] > best_val_acc:
                best_val_acc = val_metrics["val_accuracy"]
                ckpt_path = os.path.join(args.save_dir, "model_best.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.module.state_dict(),  # unwrap DDP
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                    "args": vars(args),
                }, ckpt_path)
                print(f"  ✓ Saved best checkpoint → {ckpt_path} (val_acc={best_val_acc:.4f})")

    cleanup()


if __name__ == "__main__":
    main()
