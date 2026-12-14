"""Training and evaluation loops."""
import torch
from tqdm import tqdm
from .metrics import calculate_metrics


def run_epoch(model, loader, device, optimizer=None, class_weight=1.0,
              occlusion_weight=1.0):
    training = optimizer is not None
    model.train(training)
    class_loss_fn = torch.nn.CrossEntropyLoss()
    occ_loss_fn = torch.nn.BCEWithLogitsLoss()

    total_loss = 0.0
    class_targets, class_predictions = [], []
    occ_targets, occ_predictions = [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels, occluded in tqdm(loader, leave=False):
            images = images.to(device)
            labels = labels.to(device)
            occluded = occluded.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            class_logits, occ_logits = model(images)
            loss_class = class_loss_fn(class_logits, labels)
            loss_occ = occ_loss_fn(occ_logits, occluded)
            loss = class_weight * loss_class + occlusion_weight * loss_occ

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            class_targets.extend(labels.detach().cpu().tolist())
            class_predictions.extend(class_logits.argmax(1).detach().cpu().tolist())
            occ_targets.extend(occluded.int().detach().cpu().tolist())
            occ_predictions.extend((torch.sigmoid(occ_logits) >= 0.5).int().detach().cpu().tolist())

    metrics = calculate_metrics(
        class_targets, class_predictions, occ_targets, occ_predictions
    )
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics
