import os
import json
import hydra
import logging
from omegaconf import DictConfig

import torch
import statistics
from torch.utils.data import DataLoader
import torch.nn.functional as F
from continuum.metrics import Logger
import random
import numpy as np
from collections import defaultdict

from continual_clip import utils
from continual_clip.models import load_model
from continual_clip.datasets import build_cl_scenarios


def intra_cls(logits, y, classes):
    y = y - classes
    logits1 = logits[:, classes:]
    return F.cross_entropy(logits1, y, reduction='none')


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)


def _maha_min_distance(
    feat: torch.Tensor,
    proto: torch.Tensor,
    shared_inv_cov: torch.Tensor,
    class_inv_cov: torch.Tensor = None,
    class_cov_ready: torch.Tensor = None,
) -> torch.Tensor:
    if (feat is None) or (proto is None) or (proto.numel() == 0):
        return None
    if feat.ndim != 2 or proto.ndim != 2 or feat.shape[1] != proto.shape[1]:
        return None

    diff = feat[:, None, :] - proto[None, :, :]
    c = proto.shape[0]
    use_class_cov = (
        (class_inv_cov is not None)
        and (class_cov_ready is not None)
        and (class_inv_cov.ndim == 3)
        and (class_inv_cov.shape[0] == c)
        and (class_cov_ready.shape[0] == c)
    )

    if use_class_cov:
        inv_cov = class_inv_cov
        if (~class_cov_ready).any():
            fallback = shared_inv_cov.unsqueeze(0).expand_as(inv_cov)
            inv_cov = torch.where(class_cov_ready.view(-1, 1, 1), inv_cov, fallback)
        dist = torch.einsum("bcd,cde,bce->bc", diff, inv_cov, diff)
    else:
        dist = torch.einsum("bcd,de,bce->bc", diff, shared_inv_cov, diff)

    return dist.min(dim=1).values


def _swap_visual_adapter_state(model, state_dict):
    if (not hasattr(model, "visual_adapters")) or (state_dict is None):
        return None
    current = {k: v.detach().clone() for k, v in model.visual_adapters.state_dict().items()}
    model.visual_adapters.load_state_dict(state_dict, strict=True)
    return current


def run_class_incremental(cfg, device):
    cfg.class_order = utils.get_class_order(os.path.join(cfg.workdir, cfg.class_order))

    model = load_model(cfg, device)
    model = model.to(device)
    if hasattr(model, "model"):
        model.model = model.model.to(device)

    eval_dataset, classes_names = build_cl_scenarios(
        cfg, is_train=False, transforms=model.transforms
    )
    train_dataset, _ = build_cl_scenarios(
        cfg, is_train=True, transforms=model.transforms
    )
    model.classes_names = classes_names

    acc_list = []
    metric_logger = Logger(list_subsets=["test"])

    SAG_enable = bool(getattr(cfg, "SAG_enable", False))
    SAG_lambda = float(getattr(cfg, "SAG_lambda", 0.1))
    SAG_gamma = float(getattr(cfg, "SAG_gamma", 1.0))
    save_task_checkpoints = bool(getattr(cfg, "save_task_checkpoints", False))
    task_ckpt_dir_cfg = str(getattr(cfg, "task_ckpt_dir", getattr(cfg, "task_dir", "task_ckpts")))
    task_ckpt_dir = (
        task_ckpt_dir_cfg
        if os.path.isabs(task_ckpt_dir_cfg)
        else os.path.join(os.getcwd(), task_ckpt_dir_cfg)
    )
    if save_task_checkpoints:
        os.makedirs(task_ckpt_dir, exist_ok=True)

    for task_id, _ in enumerate(eval_dataset):
        torch.cuda.empty_cache()

        if task_id == 0:
            targets_bias = 0
        else:
            targets_bias = cfg.initial_increment + (task_id - 1) * cfg.increment

        logging.info(f"Training for task {task_id} has started.")
        model.adaptation(task_id, reset=cfg.reset)

        prev_adapter_state = None
        prev_proto = None
        prev_shared_inv_cov = None
        prev_class_inv_cov = None
        prev_class_cov_ready = None

        use_stability = bool(
            SAG_enable
            and (task_id >= 1)
            and getattr(model, "visual_adapter_enable", False)
            and hasattr(model, "visual_adapters")
            and getattr(model, "use_SG", False)
            and (getattr(model, "SSL", None) is not None)
            and (targets_bias > 0)
        )
        if use_stability:
            prev_adapter_state = {
                k: v.detach().clone() for k, v in model.visual_adapters.state_dict().items()
            }
            prev_proto = model.SPACE_prototypes[:targets_bias].detach().clone()
            prev_shared_inv_cov = model.SPACE_shared_inv_cov.detach().clone()
            prev_class_inv_cov = model.SPACE_class_inv_cov[:targets_bias].detach().clone()
            prev_class_cov_ready = model.SPACE_class_cov_ready[:targets_bias].detach().clone()

        model.train()
        t_data = train_dataset[task_id]
        train_loader = DataLoader(
            t_data,
            batch_size=cfg.train_batch_size,
            shuffle=True,
            num_workers=cfg.num_workers
        )

        refresh_proto_classifier = bool(
            getattr(model, "SPACE_head", False)
            and (not getattr(model, "use_SSL_classifier", False))
        )
        refresh_stability_stats = bool(
            SAG_enable
            and bool(getattr(cfg, "SAG_refresh_stats", False))
            and getattr(model, "use_SG", False)
            and (getattr(model, "SSL", None) is not None)
        )
        if (
            (refresh_proto_classifier or refresh_stability_stats)
            and hasattr(model, "refresh_SPACE_from_loader")
        ):
            model.refresh_SPACE_from_loader(train_loader)
            if hasattr(model, "SPACE_prototype_counts"):
                seen = int(getattr(model, "seen_classes", 0))
                active = int((model.SPACE_prototype_counts[:seen] > 0).sum().item())
                logging.info(f"[SPACE] refreshed prototypes: active_seen={active}/{seen}")

        epochs = cfg.epochs
        optimizer = None
        scheduler = None
        if epochs > 0:
            trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            if len(trainable_named) == 0:
                logging.warning("No trainable parameters found. Set epochs=0 for this task.")
                epochs = 0
            else:
                base_lr = float(cfg.lr)
                param_groups = [{"params": [p for _, p in trainable_named], "lr": base_lr}]

                optimizer = torch.optim.Adam(param_groups, lr=base_lr)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, epochs, eta_min=base_lr * 0.01
                )

        if epochs > 0:
            for i_epoch in range(epochs):
                for batch_i, (inputs, targets, t) in enumerate(train_loader):
                    torch.cuda.empty_cache()
                    inputs, targets = inputs.to(device), targets.to(device)

                    clip_feat_old = None
                    if use_stability and (prev_adapter_state is not None):
                        prev_state = _swap_visual_adapter_state(model, prev_adapter_state)
                        with torch.no_grad():
                            _, clip_feat_old, _, _ = model(inputs, return_feature=True)
                        if prev_state is not None:
                            model.visual_adapters.load_state_dict(prev_state, strict=True)

                    if use_stability:
                        outputs, clip_feat, _, SSL_feat = model(inputs, return_feature=True)
                    else:
                        outputs = model(inputs)
                        clip_feat, SSL_feat = None, None

                    if task_id > 0:
                        loss_c = intra_cls(outputs, targets, targets_bias).mean() if outputs.numel() > 0 else torch.tensor(0.0, device=device)
                    else:
                        loss_c = F.cross_entropy(outputs, targets)

                    dmin = None
                    weights = None
                    if (
                        use_stability
                        and (SSL_feat is not None)
                        and (prev_proto is not None)
                        and (prev_proto.numel() > 0)
                    ):
                        dmin = _maha_min_distance(
                            feat=SSL_feat.detach(),
                            proto=prev_proto,
                            shared_inv_cov=prev_shared_inv_cov,
                            class_inv_cov=prev_class_inv_cov,
                            class_cov_ready=prev_class_cov_ready,
                        )
                        # SAG (Sec. 3.3, Eq. 7): L_SAG = mean(w(x) * Δ(x))
                        if dmin is not None:
                            weights = torch.exp(-SAG_gamma * dmin).clamp(0.0, 1.0).detach()

                    loss_stability = torch.tensor(0.0, device=device)
                    if (
                        use_stability
                        and (clip_feat is not None)
                        and (SSL_feat is not None)
                        and (prev_adapter_state is not None)
                        and (prev_proto is not None)
                        and (prev_proto.numel() > 0)
                        and (weights is not None)
                        and (dmin is not None)
                        and (clip_feat_old is not None)
                    ):
                        feat_diff = (clip_feat - clip_feat_old.detach()).pow(2).sum(dim=1)
                        loss_stability = (weights * feat_diff).mean()

                    loss_total = loss_c
                    if use_stability:
                        loss_total = loss_total + (SAG_lambda * loss_stability)

                    optimizer.zero_grad()
                    loss_total.backward()
                    optimizer.step()

                    if batch_i % 10 == 0:
                        if use_stability:
                            logging.info(
                                f"Epoch {i_epoch + 1}/{epochs} | "
                                f"Batch {batch_i + 1}/{len(train_loader)} | "
                                f"Loss_cls: {loss_c.item():.6f} | "
                                f"Loss_SAG: {loss_stability.item():.6f} | "
                                f"Loss: {loss_total.item():.6f}"
                            )
                        else:
                            logging.info(
                                f"Epoch {i_epoch + 1}/{epochs} | "
                                f"Batch {batch_i + 1}/{len(train_loader)} | "
                                f"Loss: {loss_total.item():.6f}"
                            )

                if scheduler is not None:
                    scheduler.step()

        if cfg.all_test:
            eval_loader = DataLoader(eval_dataset[:cfg.task_num], batch_size=cfg.batch_size)
        else:
            eval_loader = DataLoader(eval_dataset[:task_id + 1], batch_size=cfg.batch_size)

        model.eval()
        torch.cuda.empty_cache()

        if save_task_checkpoints:
            task_ckpt_path = os.path.join(task_ckpt_dir, f"task_{task_id:02d}.pth")
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "task_id": int(task_id),
                    "seen_classes": int(getattr(model, "seen_classes", 0)),
                    "cfg_summary": {
                        "dataset": str(getattr(cfg, "dataset", "")),
                        "scenario": str(getattr(cfg, "scenario", "")),
                        "method": str(getattr(cfg, "method", "")),
                        "initial_increment": int(getattr(cfg, "initial_increment", 0)),
                        "increment": int(getattr(cfg, "increment", 0)),
                        "task_num": int(getattr(cfg, "task_num", 0)),
                    },
                },
                task_ckpt_path,
            )

        correct_per_class = defaultdict(int)
        total_per_class = defaultdict(int)

        for inputs, targets, task_ids in eval_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            with torch.no_grad():
                outputs = model(inputs, test=True, all_test=cfg.all_test)
            preds = outputs.argmax(dim=1)
            metric_logger.add([preds.cpu(), targets.cpu(), task_ids], subset="test")
            for y_true, y_pred in zip(targets.detach().cpu().tolist(), preds.detach().cpu().tolist()):
                total_per_class[y_true] += 1
                if y_true == y_pred:
                    correct_per_class[y_true] += 1

        class_acc = {c: correct_per_class[c] / max(total_per_class[c], 1) for c in total_per_class}
        avg_acc = float(np.mean(list(class_acc.values()))) if class_acc else 0.0

        acc_list.append(100 * metric_logger.accuracy)

        with open(cfg.log_path, 'a+') as f:
            f.write(json.dumps({
                'task': task_id,
                'acc': round(100 * metric_logger.accuracy, 2),
                'avg_acc': round(100 * metric_logger.average_incremental_accuracy, 2),
                'forgetting': round(100 * metric_logger.forgetting, 6),
                'acc_per_task': [round(100 * acc_t, 2) for acc_t in metric_logger.accuracy_per_task],
                'bwt': round(100 * metric_logger.backward_transfer, 2),
                'fwt': round(100 * metric_logger.forward_transfer, 2),
                'avg_class_acc': round(100 * avg_acc, 2),
            }) + '\n')

        metric_logger.end_task()

    torch.save(model.state_dict(), 'final_model.pth')

    with open(cfg.log_path, 'a+') as f:
        f.write(json.dumps({
            'last': round(acc_list[-1], 2) if acc_list else 0.0,
            'avg': round(statistics.mean(acc_list), 2) if acc_list else 0.0,
        }) + '\n')


@hydra.main(config_path=None, config_name=None, version_base="1.1")
def continual_clip(cfg: DictConfig) -> None:
    seed_everything(cfg.seed)
    cfg.workdir = utils.get_workdir(path=os.getcwd())
    cfg.dataset_root = os.path.join(cfg.workdir, cfg.dataset_root)

    utils.save_config(cfg)
    with open(cfg.log_path, 'w+') as f:
        pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if cfg.scenario == "class":
        run_class_incremental(cfg, device)
    else:
        raise ValueError(
            f"You have entered `{cfg.scenario}` which is not a defined scenario, "
            "please choose from {'class'}."
        )


if __name__ == "__main__":
    continual_clip()
