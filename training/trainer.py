"""Modular Trainer for reproducible model training and evaluation."""

import os
from pathlib import Path
from typing import Dict, Optional, Any, Callable, List
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import MultiTaskLoss
from .optimizer import build_optimizer
from .scheduler import build_cosine_warmup_scheduler


class Trainer:
    """Trainer supporting mixed precision, early stopping, gradient clipping, and logging."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: Optional[nn.Module] = None,
        learning_rate: float = 3e-4,
        weight_decay: float = 0.01,
        epochs: int = 50,
        patience: int = 10,
        gradient_clip: float = 1.0,
        mixed_precision: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: str = "results/checkpoints",
        model_name: str = "model",
        task: str = "ap",  # "ap", "apr", or "both"
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.patience = patience
        self.gradient_clip = gradient_clip
        self.mixed_precision = mixed_precision and (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.mixed_precision)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.task = task

        self.criterion = criterion if criterion is not None else MultiTaskLoss()
        self.optimizer = build_optimizer(self.model, learning_rate=learning_rate, weight_decay=weight_decay)
        
        total_steps = len(train_loader) * epochs
        warmup_steps = max(10, int(total_steps * 0.1))
        self.scheduler = build_cosine_warmup_scheduler(self.optimizer, warmup_steps, total_steps)

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_mcc": [],
            "val_f1": [],
            "epoch_times": [],
        }

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        for batch in self.train_loader:
            embeddings = batch["embeddings"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            phys_features = batch.get("phys_features")
            struct_features = batch.get("struct_features")
            if phys_features is not None:
                phys_features = phys_features.to(self.device)
            if struct_features is not None:
                struct_features = struct_features.to(self.device)

            targets = {}
            if "label" in batch:
                targets["label"] = batch["label"].to(self.device)
            if "residue_labels" in batch:
                targets["residue_labels"] = batch["residue_labels"].to(self.device)

            self.optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                # Check whether model accepts task argument
                kwargs = {
                    "embeddings": embeddings,
                    "attention_mask": attention_mask,
                }
                if phys_features is not None and "phys_features" in self.model.forward.__code__.co_varnames:
                    kwargs["phys_features"] = phys_features
                if struct_features is not None and "struct_features" in self.model.forward.__code__.co_varnames:
                    kwargs["struct_features"] = struct_features
                if "task" in self.model.forward.__code__.co_varnames:
                    kwargs["task"] = self.task

                preds = self.model(**kwargs)
                loss_dict = self.criterion(preds, targets, attention_mask)
                loss = loss_dict["loss_total"]

            self.scaler.scale(loss).backward()
            if self.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_labels = []
        all_probs = []

        for batch in loader:
            embeddings = batch["embeddings"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            phys_features = batch.get("phys_features")
            struct_features = batch.get("struct_features")
            if phys_features is not None:
                phys_features = phys_features.to(self.device)
            if struct_features is not None:
                struct_features = struct_features.to(self.device)

            targets = {}
            if "label" in batch:
                targets["label"] = batch["label"].to(self.device)
            if "residue_labels" in batch:
                targets["residue_labels"] = batch["residue_labels"].to(self.device)

            kwargs = {
                "embeddings": embeddings,
                "attention_mask": attention_mask,
            }
            if phys_features is not None and "phys_features" in self.model.forward.__code__.co_varnames:
                kwargs["phys_features"] = phys_features
            if struct_features is not None and "struct_features" in self.model.forward.__code__.co_varnames:
                kwargs["struct_features"] = struct_features
            if "task" in self.model.forward.__code__.co_varnames:
                kwargs["task"] = self.task

            preds = self.model(**kwargs)
            loss_dict = self.criterion(preds, targets, attention_mask)
            total_loss += loss_dict["loss_total"].item()

            if "ap_probs" in preds:
                probs = preds["ap_probs"].cpu().numpy()
            elif "probs" in preds:
                probs = preds["probs"].cpu().numpy()
            else:
                probs = preds.get("protein_prob", torch.zeros(len(batch["tokens"]))).cpu().numpy()

            if "label" in targets:
                labels = targets["label"].cpu().numpy()
                all_labels.extend(labels.tolist())
                all_probs.extend(probs.tolist())

        avg_loss = total_loss / max(1, len(loader))
        from ..evaluation.classification_metrics import compute_classification_metrics
        metrics = compute_classification_metrics(all_labels, all_probs)
        metrics["loss"] = avg_loss
        return metrics

    def fit(self) -> Dict[str, Any]:
        best_val_mcc = -1.0
        best_val_loss = float("inf")
        patience_counter = 0
        best_checkpoint_path = self.checkpoint_dir / f"{self.model_name}_best.pt"

        print(f"\n--- Training {self.model_name} on {self.device} (AMP={self.mixed_precision}) ---")
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)
            epoch_time = time.time() - t0

            val_loss = val_metrics["loss"]
            val_acc = val_metrics.get("accuracy", 0.0)
            val_mcc = val_metrics.get("mcc", 0.0)
            val_f1 = val_metrics.get("f1", 0.0)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_accuracy"].append(val_acc)
            self.history["val_mcc"].append(val_mcc)
            self.history["val_f1"].append(val_f1)
            self.history["epoch_times"].append(epoch_time)

            # Checkpoint on MCC (or loss)
            if val_mcc > best_val_mcc:
                best_val_mcc = val_mcc
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_metrics": val_metrics,
                }, best_checkpoint_path)
            else:
                patience_counter += 1

            if epoch % 5 == 0 or epoch == 1:
                print(f"Epoch {epoch:02d}/{self.epochs:02d} [{epoch_time:.1f}s] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val MCC: {val_mcc:.4f}")

            if patience_counter >= self.patience:
                print(f"Early stopping triggered at epoch {epoch}. Best Val MCC: {best_val_mcc:.4f}")
                break

        # Load best checkpoint
        if best_checkpoint_path.exists():
            ckpt = torch.load(best_checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded best checkpoint with Val MCC: {ckpt['val_metrics'].get('mcc', 0.0):.4f}")

        return {
            "best_val_mcc": best_val_mcc,
            "best_val_loss": best_val_loss,
            "best_checkpoint": str(best_checkpoint_path),
            "history": self.history,
        }
