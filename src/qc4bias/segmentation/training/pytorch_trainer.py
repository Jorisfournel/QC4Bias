"""
PyTorch training loop for cardiac segmentation.

Drop-in replacement for the Keras train_seg_model(): same signature,
same weight-saving convention, same training-curve output.
"""

import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import tqdm 

from qc4bias.segmentation.models.pytorch_models import get_seg_model_pytorch
from qc4bias.segmentation.loss.pytorch_losses import WeightedBCEDiceLoss, DiceLossMetric


def train_seg_model_pytorch(
    folder_current_step,
    train_loader,
    val_loader,
    n_classes,
    num_epochs,
    arch="unet",
    encoder_name="resnet34",
    encoder_weights="imagenet",
    lr=1e-3,
    weight_decay=1e-5,
    device=None,
    **kwargs,
):
    """
    Train a PyTorch segmentation model.

    Parameters
    ----------
    folder_current_step : str
        Experiment folder (weights and plots saved here).
    train_loader, val_loader : DataLoader
        PyTorch DataLoaders.
    n_classes : int
        Number of segmentation classes.
    num_epochs : int
        Training epochs.
    arch : str
        SMP architecture name.
    encoder_name : str
        SMP encoder backbone.
    encoder_weights : str or None
        Pretrained encoder weights.
    lr : float
        Learning rate.
    weight_decay : float
        Weight decay for AdamW.
    device : str or None
        "cuda", "cpu", or None (auto-detect).

    Returns
    -------
    model : nn.Module
        Trained model (best validation weights loaded).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # ── Model ──
    model = get_seg_model_pytorch(
        arch=arch,
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        n_classes=n_classes,
        **kwargs,
    ).to(device)

    # ── Loss, metric, optimizer ──
    criterion = WeightedBCEDiceLoss(n_classes=n_classes).to(device)
    metric_fn = DiceLossMetric(n_classes=n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # AMP scaler (active only on CUDA — halves VRAM usage for large models like MedSAM)
    # use_amp = device.type == "cuda"
    # scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ── Checkpointing paths ──
    save_best_path = os.path.join(folder_current_step, "Weights", "CNN_best_val.pth")
    save_final_path = os.path.join(folder_current_step, "Weights", "CNN_final.pth")

    # ── Training loop ──
    history = {"loss": [], "val_loss": [], "dice_metric": [], "val_dice_metric": []}
    best_val_metric = float("inf")
    n_epochs_no_improvement = 0

    for epoch in range(num_epochs):

        
        # ── Train ──
        model.train()
        running_loss = 0.0
        running_metric = 0.0
        n_batches = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            loss = criterion(probs, labels)

            optimizer.zero_grad()
            # scaler.scale(loss).backward()
            # scaler.step(optimizer)
            # scaler.update()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_metric += metric_fn(probs.float(), labels).item()
            
            n_batches += 1

        epoch_loss = running_loss / max(n_batches, 1)
        epoch_metric = running_metric / max(n_batches, 1)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_metric = 0.0
        val_batches = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                #with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(images)
                probs = torch.softmax(logits, dim=1)
                val_loss += criterion(probs.float(), labels).item()
                val_metric += metric_fn(probs.float(), labels).item()
                val_batches += 1

        val_loss /= max(val_batches, 1)
        val_metric /= max(val_batches, 1)

        print(f'Val metric at epoch {epoch} is {val_metric}')

        history["loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["dice_metric"].append(epoch_metric)
        history["val_dice_metric"].append(val_metric)

        # ── Checkpoint (monitor val_dice_metric, lower is better) ──
        if val_metric < best_val_metric:
            n_epochs_no_improvement = 0
            best_val_metric = val_metric
            torch.save(model.state_dict(), save_best_path)
            print(f"Epoch {epoch+1}/{num_epochs} - val_metric improved to {val_metric:.4f} - saved")
        else:
            
            n_epochs_no_improvement += 1
            print(f'No improvement for {n_epochs_no_improvement} epochs')
            if n_epochs_no_improvement > 9:
                print("No improvement for ten epochs straight on val set. Early Stopping")
                break

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - loss: {epoch_loss:.4f} - val_loss: {val_loss:.4f}")
        
    # Save final weights and reload best
    torch.save(model.state_dict(), save_final_path)
    if os.path.exists(save_best_path):
        model.load_state_dict(torch.load(save_best_path, weights_only=True))

    # ── Training curve ──
    save_training_curve(history, os.path.join(folder_current_step, "Plots", "training_curve.png"))

    return model


def save_training_curve(history, save_path):
    """Save training/validation loss curves to PNG."""
    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["loss"], "b", label="Training Loss")
    plt.plot(epochs, history["val_loss"], "r", label="Validation Loss")
    plt.plot(epochs, history["dice_metric"], "g", label="Training Dice Metric")
    plt.plot(epochs, history["val_dice_metric"], "m", label="Validation Dice Metric")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(save_path)
    plt.close()
