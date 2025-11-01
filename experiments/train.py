import argparse
import logging
import os
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('training.log')
    ]
)
logger = logging.getLogger(__name__)

try:
    import optuna  # optional
    _HAS_OPTUNA = True
except Exception:
    _HAS_OPTUNA = False


# ------------------ Configs ------------------
@dataclass
class SeedConfig:
    seed: int = 42
    deterministic: bool = True

@dataclass
class DataConfig:
    data_dir: str = "data/raw"
    img_size: int = 224
    val_split: float = 0.2
    num_workers: int = 2

@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # adamw|sgd
    scheduler: str = "cosine"  # cosine|onecycle|none
    freeze_epochs: int = 4
    unfreeze_ratio: float = 0.5  # fraction of blocks to unfreeze
    early_stop_patience: int = 5
    device: str = "cpu"

@dataclass
class ModelConfig:
    models: List[str] = None  # e.g., ["convnext_tiny", "vit_small_patch16_224"]

@dataclass
class ExportConfig:
    export_onnx: bool = True
    onnx_path: str = "models/best.onnx"
    opset: int = 13

@dataclass
class OutputConfig:
    output_dir: str = "models"
    figs_dir: str = "reports/figures"
    labels_path: str = "models/labels.txt"


# ------------------ Utils ------------------
def set_seeds(cfg: SeedConfig):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])
    return train_tf, val_tf


def prepare_dataloaders(data_dir: str, img_size: int, val_split: float, batch_size: int, num_workers: int, seed: int):
    train_tf, val_tf = build_transforms(img_size)
    # Use a base dataset to obtain ordering and class mapping
    base_ds = datasets.ImageFolder(root=data_dir)
    class_to_idx = base_ds.class_to_idx
    n = len(base_ds)
    val_size = int(n * val_split)
    train_size = n - val_size
    g = torch.Generator().manual_seed(seed)
    # Generate split indices deterministically
    indices = torch.randperm(n, generator=g).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    # Create independent datasets with different transforms, then subset by the same indices
    train_base = datasets.ImageFolder(root=data_dir, transform=train_tf)
    val_base = datasets.ImageFolder(root=data_dir, transform=val_tf)
    train_ds = torch.utils.data.Subset(train_base, train_indices)
    val_ds = torch.utils.data.Subset(val_base, val_indices)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, class_to_idx


def build_model(model_name: str, num_classes: int) -> nn.Module:
    # Create model with pretrained weights
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    
    # First, freeze all parameters
    for param in model.parameters():
        param.requires_grad = False
    
    # Find and unfreeze the classifier/head layer
    head_unfrozen = False
    for name, param in model.named_parameters():
        if any(key in name.lower() for key in ['head', 'fc', 'classifier']):
            param.requires_grad = True
            head_unfrozen = True
    
    # If no head was found, log a warning and unfreeze the last layer
    if not head_unfrozen:
        logger.warning(f"No classifier/head layer found in {model_name}. Unfreezing last layer...")
        for name, param in list(model.named_parameters())[-2:]:  # Last 2 layers
            param.requires_grad = True
            logger.debug(f"Unfroze layer: {name}")
    
    return model


def count_backbone_layers(model: nn.Module) -> int:
    # Heuristic: number of children modules minus classifier
    return max(1, len(list(model.children())) - 1)


def freeze_backbone(model: nn.Module, unfreeze_ratio: float = 0.0):
    layers = list(model.children())
    num_to_unfreeze = int(len(layers) * unfreeze_ratio)
    freeze_until = len(layers) - num_to_unfreeze
    for i, m in enumerate(layers):
        requires = i >= freeze_until
        for p in m.parameters():
            p.requires_grad = requires


def configure_optim(model: nn.Module, cfg: TrainConfig):
    # First, ensure at least some parameters are trainable
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    if len(trainable_params) == 0:
        print("WARNING: No trainable parameters found. Unfreezing the last layer...")
        # Find and unfreeze the classifier/head layer
        for name, param in model.named_parameters():
            if any(key in name.lower() for key in ['head', 'fc', 'classifier']):
                param.requires_grad = True
                print(f"Unfroze layer: {name}")
        
        # If still no trainable params, force some to be trainable
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if len(trainable_params) == 0:
            print("WARNING: Still no trainable parameters. Forcing last 2 layers to be trainable...")
            # Get all parameter names and unfreeze the last few
            param_names = [name for name, _ in model.named_parameters()]
            for name in param_names[-2:]:  # Unfreeze last 2 layers
                for n, p in model.named_parameters():
                    if n == name:
                        p.requires_grad = True
                        print(f"Forced to unfreeze: {name}")
            trainable_params = [p for p in model.parameters() if p.requires_grad]
    
    print(f"\n=== Optimizer Configuration ===")
    print(f"Training with {len(trainable_params)} parameter groups")
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params)}")
    
    # Create optimizer with the trainable parameters
    if cfg.optimizer.lower() == "sgd":
        opt = torch.optim.SGD(trainable_params, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
        print(f"Using SGD optimizer with lr={cfg.lr}, weight_decay={cfg.weight_decay}")
    else:
        opt = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        print(f"Using AdamW optimizer with lr={cfg.lr}, weight_decay={cfg.weight_decay}")
    
    # Configure learning rate scheduler
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
        print(f"Using CosineAnnealingLR scheduler with T_max={cfg.epochs}")
    elif cfg.scheduler == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, epochs=cfg.epochs, steps_per_epoch=1)
        print(f"Using OneCycleLR scheduler with max_lr={cfg.lr}")
    else:
        sched = None
        print("No learning rate scheduler")
    
    return opt, sched


def run_epoch(model, loader, device, criterion, train: bool, optimizer=None):
    model.train(train)
    losses, preds, targets = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            out = model(x)
            loss = criterion(out, y)
            if train:
                loss.backward()
                optimizer.step()
        losses.append(loss.item())
        preds.extend(out.argmax(1).detach().cpu().tolist())
        targets.extend(y.detach().cpu().tolist())
    acc = accuracy_score(targets, preds) if preds else 0.0
    return float(np.mean(losses)), acc, np.array(targets), np.array(preds)


def plot_curves(figs_dir: str, model_name: str, history: Dict[str, List[float]]):
    os.makedirs(figs_dir, exist_ok=True)
    # Loss
    plt.figure()
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.title(f"Loss - {model_name}")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, f"loss_{model_name}.png"))
    plt.close()
    # Accuracy
    plt.figure()
    plt.plot(history["train_acc"], label="train")
    plt.plot(history["val_acc"], label="val")
    plt.title(f"Accuracy - {model_name}")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, f"acc_{model_name}.png"))
    plt.close()


def save_confusion(figs_dir: str, model_name: str, targets: np.ndarray, preds: np.ndarray, class_names: List[str]):
    os.makedirs(figs_dir, exist_ok=True)
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, f"cm_{model_name}.png"))
    plt.close()


def export_onnx(model: nn.Module, onnx_path: str, img_size: int, num_classes: int, opset: int = 17):  # Set default opset to 14
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}
    torch.onnx.export(
        model_cpu, dummy, onnx_path,
        input_names=["input"], output_names=["logits"],
        opset_version=opset, dynamic_axes=dynamic_axes,
    )


def train_single(model_name: str, data_cfg: DataConfig, train_cfg: TrainConfig, 
                 out_cfg: OutputConfig, seed_cfg: SeedConfig) -> Tuple[float, str, List[str]]:
    """Train a single model with two-phase training (frozen and fine-tuning phases).
    
    Args:
        model_name: Name of the model architecture to train
        data_cfg: Data configuration
        train_cfg: Training configuration
        out_cfg: Output configuration for saving models and results
        seed_cfg: Random seed configuration
        
    Returns:
        Tuple of (best_validation_accuracy, path_to_best_model, list_of_class_names)
    """
    logger.info(f"Starting training for model: {model_name}")
    logger.info(f"Training configuration: {train_cfg}")
    
    try:
        # Setup device
        device = torch.device(train_cfg.device)
        logger.info(f"Using device: {device}")
        
        # Prepare data loaders
        logger.info("Preparing data loaders...")
        train_loader, val_loader, class_to_idx = prepare_dataloaders(
            data_cfg.data_dir, data_cfg.img_size, data_cfg.val_split,
            train_cfg.batch_size, data_cfg.num_workers, seed_cfg.seed
        )
        
        # Create class index to name mapping
        idx_to_class = [c for c, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]
        logger.info(f"Found {len(idx_to_class)} classes: {idx_to_class}")
        
        # Ensure output directories exist
        os.makedirs(out_cfg.output_dir, exist_ok=True)
        os.makedirs(os.path.dirname(out_cfg.labels_path), exist_ok=True)
        
        # Save class labels
        with open(out_cfg.labels_path, "w", encoding="utf-8") as f:
            f.write("\n".join(idx_to_class))
        logger.info(f"Saved class labels to {out_cfg.labels_path}")

        # Build and prepare model
        logger.info(f"Building model: {model_name}")
        model = build_model(model_name, num_classes=len(idx_to_class)).to(device)
        model.train()  # Ensure model is in training mode
        
        # Log model architecture and parameter info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
        
        # Log layer freezing status
        logger.debug("Layer-wise parameter status:")
        for name, param in model.named_parameters():
            logger.debug(f"{name}: {'Trainable' if param.requires_grad else 'Frozen'}")
        
        # Setup loss function
        criterion = nn.CrossEntropyLoss()
        
        # Phase 1: Freeze backbone (unfreeze_ratio=0)
        logger.info("\n=== Phase 1: Training with frozen backbone ===")
        logger.info(f"Freezing backbone for {train_cfg.freeze_epochs} epochs")
        freeze_backbone(model, unfreeze_ratio=0.0)
        opt, sched = configure_optim(model, train_cfg)
        
        # Initialize training history
        history = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc"]}
        best_val_acc, best_state = -1.0, None
        patience = train_cfg.early_stop_patience
        bad_epochs = 0

        # Training loop for frozen backbone phase
        for epoch in range(train_cfg.freeze_epochs):
            # Train for one epoch
            tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, device, criterion, True, opt)
            
            # Validate
            va_loss, va_acc, va_t, va_p = run_epoch(model, val_loader, device, criterion, False)
            
            # Update learning rate
            if sched is not None and train_cfg.scheduler != "onecycle":
                sched.step()
            
            # Update history
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(va_acc)
            
            # Log epoch metrics
            logger.info(
                f"Epoch {epoch+1}/{train_cfg.freeze_epochs} - "
                f"Train Loss: {tr_loss:.4f}, Val Loss: {va_loss:.4f}, "
                f"Train Acc: {tr_acc:.2f}%, Val Acc: {va_acc:.2f}%"
            )
            
            # Early stopping check
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_state = model.state_dict()
                bad_epochs = 0
                logger.info(f"  New best validation accuracy: {best_val_acc:.4f}")
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    logger.info(f"Early stopping after {bad_epochs} epochs without improvement")
                    break

        # Phase 2: Unfreeze and fine-tune last blocks
        logger.info("\n=== Phase 2: Fine-tuning with unfrozen layers ===")
        logger.info(f"Unfreezing {train_cfg.unfreeze_ratio*100:.0f}% of the backbone")
        freeze_backbone(model, unfreeze_ratio=train_cfg.unfreeze_ratio)
        
        # Reconfigure optimizer with new parameters
        opt, sched = configure_optim(model, train_cfg)
        bad_epochs = 0
        remaining_epochs = max(0, train_cfg.epochs - train_cfg.freeze_epochs)
        
        # Training loop for fine-tuning phase
        for epoch in range(remaining_epochs):
            # Train for one epoch
            tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, device, criterion, True, opt)
            
            # Validate
            va_loss, va_acc, va_t, va_p = run_epoch(model, val_loader, device, criterion, False)
            
            # Update learning rate
            if sched is not None and train_cfg.scheduler != "onecycle":
                sched.step()
            
            # Update history
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(va_acc)
            
            # Log epoch metrics
            logger.info(
                f"Epoch {train_cfg.freeze_epochs + epoch + 1}/{train_cfg.epochs} - "
                f"Train Loss: {tr_loss:.4f}, Val Loss: {va_loss:.4f}, "
                f"Train Acc: {tr_acc:.2f}%, Val Acc: {va_acc:.2f}%"
            )
            
            # Early stopping check
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_state = model.state_dict()
                bad_epochs = 0
                logger.info(f"  New best validation accuracy: {best_val_acc:.4f}")
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Save model
        pt_path = os.path.join(out_cfg.output_dir, f"{model_name}.pt")
        torch.save({"state_dict": model.state_dict(), "classes": idx_to_class}, pt_path)

        # Plots
        plot_curves(out_cfg.figs_dir, model_name, history)
        save_confusion(out_cfg.figs_dir, model_name, va_t, va_p, idx_to_class)

        return best_val_acc, pt_path, idx_to_class
        
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        logger.exception("Full traceback:")
        raise  # Re-raise the exception after logging


def maybe_hpo(model_name: str, data_cfg: DataConfig, base_train_cfg: TrainConfig, out_cfg: OutputConfig, seed_cfg: SeedConfig) -> Tuple[TrainConfig, float]:
    if not _HAS_OPTUNA:
        return base_train_cfg, -1.0
    def objective(trial):
        tc = TrainConfig(
            epochs=trial.suggest_int("epochs", 10, 20),
            batch_size=trial.suggest_categorical("batch_size", [16, 32]),
            lr=trial.suggest_float("lr", 1e-5, 3e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 0.0, 1e-3),
            optimizer=trial.suggest_categorical("optimizer", ["adamw", "sgd"]),
            scheduler=trial.suggest_categorical("scheduler", ["cosine", "onecycle", "none"]),
            freeze_epochs=trial.suggest_int("freeze_epochs", 2, 5),
            unfreeze_ratio=trial.suggest_float("unfreeze_ratio", 0.3, 0.8),
            early_stop_patience=5,
            device=base_train_cfg.device,
        )
        acc, _, _ = train_single(model_name, data_cfg, tc, out_cfg, seed_cfg)
        return acc
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=HPO_TRIALS)
    best = study.best_params
    tuned = TrainConfig(**{**asdict(base_train_cfg), **best})
    return tuned, study.best_value


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data/raw")
    p.add_argument("--output_dir", type=str, default="models")
    p.add_argument("--figs_dir", type=str, default="reports/figures")
    p.add_argument("--models", nargs="+", default=["convnext_tiny", "vit_small_patch16_224"])    
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--val_split", type=float, default=0.2)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--optimizer", type=str, default="adamw")
    p.add_argument("--scheduler", type=str, default="cosine")
    p.add_argument("--freeze_epochs", type=int, default=4)
    p.add_argument("--unfreeze_ratio", type=float, default=0.5)
    p.add_argument("--early_stop_patience", type=int, default=5)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", type=int, default=1)
    p.add_argument("--hpo_trials", type=int, default=0)
    p.add_argument("--export_onnx", type=int, default=1)
    p.add_argument("--onnx_path", type=str, default="models/best.onnx")
    p.add_argument("--opset", type=int, default=13)
    return p.parse_args()


def main():
    args = parse_args()
    
    # Setup configs
    seed_cfg = SeedConfig()
    data_cfg = DataConfig(
        data_dir=args.data_dir,
        img_size=args.img_size,
        val_split=args.val_split,
        num_workers=args.num_workers
    )
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        freeze_epochs=args.freeze_epochs,
        unfreeze_ratio=args.unfreeze_ratio,
        early_stop_patience=args.early_stop_patience,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    model_cfg = ModelConfig(models=args.models)
    exp_cfg = ExportConfig(onnx_path=os.path.join(args.output_dir, "best.onnx"))
    out_cfg = OutputConfig(
        output_dir=args.output_dir,
        figs_dir=args.figs_dir,
        labels_path=os.path.join(args.output_dir, "labels.txt")
    )

    # Create output dirs
    os.makedirs(out_cfg.output_dir, exist_ok=True)
    os.makedirs(out_cfg.figs_dir, exist_ok=True)

    # Set seeds
    set_seeds(seed_cfg)

    # Log configuration
    logger.info("\n=== Training Configuration ===")
    logger.info(f"Data directory: {data_cfg.data_dir}")
    logger.info(f"Image size: {data_cfg.img_size}")
    logger.info(f"Validation split: {data_cfg.val_split}")
    logger.info(f"Models: {model_cfg.models}")
    logger.info(f"Training device: {train_cfg.device}\n")

    # Train each model
    best_acc = 0.0
    best_model = None
    class_names = None
    
    for model_name in model_cfg.models:
        logger.info(f"\n=== Training {model_name} ===")
        try:
            acc, model_path, class_map = train_single(
                model_name, data_cfg, train_cfg, out_cfg, seed_cfg
            )
            
            if acc > best_acc:
                best_acc = acc
                best_model = model_path
                class_names = [class_map[i] for i in range(len(class_map))]
                
                # Save best model as ONNX
                if exp_cfg.export_onnx:
                    logger.info(f"Exporting best model to ONNX format: {exp_cfg.onnx_path}")
                    model = build_model(model_name, len(class_names))
                    model.load_state_dict(torch.load(model_path)["state_dict"])
                    export_onnx(
                        model, 
                        exp_cfg.onnx_path, 
                        data_cfg.img_size, 
                        len(class_names), 
                        exp_cfg.opset
                    )
                    
                    # Save class names
                    with open(out_cfg.labels_path, 'w') as f:
                        f.write('\n'.join(class_names))
                    logger.info(f"Saved class names to {out_cfg.labels_path}")
                    
        except Exception as e:
            logger.error(f"Error training {model_name}: {str(e)}", exc_info=True)
            continue

    logger.info("\n=== Training Complete ===")
    logger.info(f"Best model: {best_model} (val_acc: {best_acc:.4f})")
    logger.info(f"Class names: {class_names}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.critical("Fatal error in main execution", exc_info=True)
        sys.exit(1)
