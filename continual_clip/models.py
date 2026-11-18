
from omegaconf import DictConfig

import clip
import torch
import torch.nn as nn
import types
from torch.nn import functional as F
from .utils import get_class_ids_per_task, get_class_names

import warnings



def forward_clip(self, image, text, return_feature=False):
    image_features = self.encode_image(image)
    text_features = self.encode_text(text)

    image_features = image_features / image_features.norm(dim=1, keepdim=True)
    text_features = text_features / text_features.norm(dim=1, keepdim=True)

    logit_scale = self.logit_scale.exp()
    logits_per_image = logit_scale * image_features @ text_features.t()
    logits_per_text = logits_per_image.t()

    if return_feature:
        return logits_per_image, logits_per_text, image_features, text_features

    return logits_per_image, logits_per_text



class VisionClassifier(nn.Module):
    def __init__(self, in_features, num_classes, weight_init=None, activation=None):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes, bias=False)
        self.fc = nn.Parameter(self.fc.weight.data)
        if weight_init is not None:
            self.fc.data = weight_init
        if activation is not None:
            self.activation = activation
        else:
            self.activation = nn.Identity()

    def add_weight(self, weight):
        self.fc = nn.Parameter(torch.cat([self.fc, weight], dim=0))

    def set_weight(self, weight):
        self.fc = nn.Parameter(weight)

    def forward(self, x):
        x = F.normalize(x, p=2, dim=-1)
        weight = F.normalize(self.fc, p=2, dim=-1)
        x = F.linear(x, weight)
        x = self.activation(x)
        return x


class CosineClassifier(nn.Module):
    def __init__(self, in_dim, num_classes, scale=10.0, learn_scale=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_dim) * 0.01)
        self.scale = nn.Parameter(torch.tensor(scale)) if learn_scale else scale

    def add_weight(self, weight: torch.Tensor):
        self.weight = nn.Parameter(torch.cat([self.weight, weight], dim=0))

    def set_weight(self, weight: torch.Tensor):
        self.weight = nn.Parameter(weight)

    def forward(self, x):
        x = F.normalize(x, dim=1)
        w = F.normalize(self.weight, dim=1)
        logits = x @ w.t()
        return logits * (self.scale if torch.is_tensor(self.scale) else self.scale)


class AdaptFormerBottleneckAdapter(nn.Module):
    def __init__(self, hidden_dim: int, bottleneck_dim: int = 128, dropout: float = 0.0, init_scale: float = 1e-3):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.up(self.dropout(self.act(self.down(self.ln(x)))))
        return x + self.scale.to(dtype=x.dtype) * delta.to(dtype=x.dtype)


# SG framework (Sec. 3): CLIP (ViT-B/16) adapts to new tasks via lightweight visual adapters.
# A frozen SSL encoder (DINOv2 ViT-S/14) serves as the external reference model.
class ClassIncrementalCLIP(nn.Module):
    def __init__(self, cfg, device, jit=False):
        super().__init__()
        self.cfg = cfg
        self.prompt_template = cfg.prompt_template
        self.device = device
        self.classes_names = None

        self.visual_adapter_enable = bool(getattr(cfg, "visual_adapter_enable", False))
        self.visual_adapter_num_blocks = int(getattr(cfg, "visual_adapter_num_blocks", 4))
        self.visual_adapter_bottleneck = int(getattr(cfg, "visual_adapter_bottleneck", 128))
        self.visual_adapter_dropout = float(getattr(cfg, "visual_adapter_dropout", 0.0))
        self.visual_adapter_scale_init = float(getattr(cfg, "visual_adapter_scale_init", 1e-3))
        self.visual_adapter_target_blocks = []
        self.model, self.transforms = clip.load(cfg.model_name, device="cpu", jit=False)

        for p in self.model.parameters():
            p.requires_grad = False

        self.model = self.model.to(self.device)

        self.model.eval()

        self.use_SG = cfg.use_SG
        self.use_SSL_classifier = bool(getattr(cfg, "use_SSL_classifier", False))
        self.SPACE_head = bool(getattr(cfg, "SPACE_head", False))
        self.SSL_classifier_freeze_old = bool(getattr(cfg, "SSL_classifier_freeze_old", False))
        self.SSL_classifier_dynamic_expand = bool(getattr(cfg, "SSL_classifier_dynamic_expand", False))
        self.prototype_scale = float(getattr(cfg, "prototype_scale", 10.0))
        proto_metric = str(getattr(cfg, "SPACE_metric", getattr(cfg, "SPACE_prototype_metric", "maha"))).lower()
        if proto_metric in {"mahalanobis", "maha"}:
            proto_metric = "maha"
        if proto_metric in {"euclidean", "l2"}:
            proto_metric = "l2"
        if proto_metric not in {"cosine", "maha", "l2"}:
            warnings.warn(f"[SPACE] unsupported SPACE_metric={proto_metric}, fallback to cosine.")
            proto_metric = "cosine"
        self.SPACE_metric = proto_metric
        self.SPACE_logit_scale = float(getattr(cfg, "SPACE_logit_scale", 1.0))
        self.SPACE_full_cov = bool(getattr(cfg, "SPACE_full_cov", True))
        self.SPACE_per_class = bool(getattr(cfg, "SPACE_per_class", True))
        self.SPACE_shrink = bool(getattr(cfg, "SPACE_shrink", True))
        self.SPACE_norm_cov = bool(getattr(cfg, "SPACE_norm_cov", False))
        self.SPACE_alpha1 = float(getattr(cfg, "SPACE_alpha1", 1.0))
        self.SPACE_alpha2 = float(getattr(cfg, "SPACE_alpha2", 1.0))
        self.SPACE_cov_eps = float(getattr(cfg, "SPACE_cov_eps", 1e-6))
        self.SPACE_ratio_update = bool(getattr(cfg, "SPACE_ratio_update", True))
        self.SSL_name = getattr(cfg, "SSL_name", cfg.SSL_model_name)
        self.SSL = None
        self.SSL_feat_dim = None

        self.model.forward = types.MethodType(forward_clip, self.model)
        self.model = self.model.to(self.device)
        self.model.float()
        if self.visual_adapter_enable:
            self._attach_visual_adapters()

        self.class_ids_per_task = list(get_class_ids_per_task(cfg))
        self.current_class_names = []
        self.text_tokens = None
        self.current_task = -1
        self._prev_seen_classes = 0
        self._SSL_classifier_grad_hook = None

        self.fusion_beta = cfg.fusion_beta
        self.total_classes = int(getattr(cfg, "initial_increment", cfg.increment) + (cfg.task_num - 1) * cfg.increment)

        if self.use_SG:
            try:
                self.SSL = torch.hub.load("facebookresearch/dinov2", self.SSL_name)
                self.SSL = self.SSL.to(self.device)
                self.SSL.eval().to(self.device)
                for p in self.SSL.parameters():
                    p.requires_grad = False
                with torch.no_grad():
                    dummy = torch.zeros(1, 3, 224, 224, device=self.device)
                    feat = self.SSL(dummy)
                    self.SSL_feat_dim = feat.shape[-1]
            except Exception as e:
                warnings.warn(f"[SSL] Failed to load {self.SSL_name}: {e}")
                self.use_SG = False

        self.SSL_dim = self.SSL_feat_dim if self.SSL_feat_dim is not None else self._infer_SSL_dim_from_name(self.SSL_name)
        self.register_buffer(
            "SPACE_prototypes",
            torch.zeros(self.total_classes, self.SSL_dim, device=self.device)
        )
        self.register_buffer(
            "SPACE_prototype_counts",
            torch.zeros(self.total_classes, device=self.device)
        )
        self.register_buffer(
            "SPACE_shared_cov",
            torch.eye(self.SSL_dim, device=self.device)
        )
        self.register_buffer(
            "SPACE_shared_inv_cov",
            torch.eye(self.SSL_dim, device=self.device)
        )
        self.register_buffer(
            "SPACE_class_inv_cov",
            torch.zeros(self.total_classes, self.SSL_dim, self.SSL_dim, device=self.device)
        )
        self.register_buffer(
            "SPACE_class_cov_ready",
            torch.zeros(self.total_classes, dtype=torch.bool, device=self.device)
        )
        self.register_buffer(
            "SPACE_common_cov_ready",
            torch.tensor(False, dtype=torch.bool, device=self.device)
        )

        SSL_classifier_classes = (
            int(getattr(cfg, "initial_increment", cfg.increment))
            if self.SSL_classifier_dynamic_expand else self.total_classes
        )
        if getattr(cfg, "SSL_head_type", "cosine") == "cosine":
            self.SSL_clsf = CosineClassifier(self.SSL_dim, SSL_classifier_classes)
        elif getattr(cfg, "SSL_head_type", "cosine") == "linear":
            self.SSL_clsf = VisionClassifier(self.SSL_dim, SSL_classifier_classes, activation=None).to(self.device)
            with torch.no_grad():
                self.SSL_clsf.fc.zero_()
        else:
            raise ValueError(f"Unsupported SSL_head_type: {cfg.SSL_head_type}")
        self.SSL_clsf = self.SSL_clsf.to(self.device)

        if self.use_SG and self.use_SSL_classifier:
            for p in self.SSL_clsf.parameters():
                p.requires_grad = True
        else:
            for p in self.SSL_clsf.parameters():
                p.requires_grad = False

    @staticmethod
    def _infer_SSL_dim_from_name(SSL_name: str) -> int:
        n = (SSL_name or "").lower()
        if "vitb" in n:
            return 768
        if "vits" in n:
            return 384
        return 384

    def _build_adapter_hook(self, adapter_module: nn.Module):
        def _hook(_module, _inputs, output):
            return adapter_module(output)
        return _hook

    # CLIP Adapter (Sec. 3.2): AdaptFormer bottleneck adapters on the last K transformer blocks.
    # Only adapter weights are trained; all other CLIP parameters stay frozen.
    def _attach_visual_adapters(self):
        self.visual_adapters = nn.ModuleDict()
        self._visual_adapter_handles = []

        visual = getattr(self.model, "visual", None)
        transformer = getattr(visual, "transformer", None) if visual is not None else None
        resblocks = getattr(transformer, "resblocks", None) if transformer is not None else None
        if resblocks is None:
            warnings.warn("[Adapter] visual transformer resblocks not found. Skip adapter attach.")
            self.visual_adapter_enable = False
            return

        n_blocks = len(resblocks)
        if n_blocks == 0:
            warnings.warn("[Adapter] visual transformer has no resblocks. Skip adapter attach.")
            self.visual_adapter_enable = False
            return

        n_tail = max(1, min(self.visual_adapter_num_blocks, n_blocks))
        start_idx = n_blocks - n_tail

        for idx in range(start_idx, n_blocks):
            block = resblocks[idx]
            if hasattr(block, "ln_1") and hasattr(block.ln_1, "normalized_shape") and len(block.ln_1.normalized_shape) > 0:
                hidden_dim = int(block.ln_1.normalized_shape[0])
            elif hasattr(visual, "ln_pre"):
                hidden_dim = int(visual.ln_pre.weight.shape[0])
            else:
                warnings.warn(f"[Adapter] cannot infer hidden_dim for block {idx}; skipping.")
                continue

            key = f"block_{idx}"
            adapter = AdaptFormerBottleneckAdapter(
                hidden_dim=hidden_dim,
                bottleneck_dim=self.visual_adapter_bottleneck,
                dropout=self.visual_adapter_dropout,
                init_scale=self.visual_adapter_scale_init,
            ).to(self.device)
            self.visual_adapters[key] = adapter
            handle = block.register_forward_hook(self._build_adapter_hook(adapter))
            self._visual_adapter_handles.append(handle)
            self.visual_adapter_target_blocks.append(idx)

        if len(self.visual_adapter_target_blocks) == 0:
            warnings.warn("[Adapter] no adapter attached.")
            self.visual_adapter_enable = False
            return

        for p in self.visual_adapters.parameters():
            p.requires_grad = True

        warnings.warn(
            f"[Adapter] enabled on visual tail blocks {self.visual_adapter_target_blocks}, "
            f"bottleneck={self.visual_adapter_bottleneck}, dropout={self.visual_adapter_dropout}"
        )

    def _get_SSL_classifier_weight_param(self):
        if hasattr(self.SSL_clsf, "weight"):
            return self.SSL_clsf.weight
        if hasattr(self.SSL_clsf, "fc") and isinstance(self.SSL_clsf.fc, nn.Parameter):
            return self.SSL_clsf.fc
        return None

    def _configure_SSL_classifier_freeze_mask(self):
        if self._SSL_classifier_grad_hook is not None:
            self._SSL_classifier_grad_hook.remove()
            self._SSL_classifier_grad_hook = None

        if not (self.use_SG and self.use_SSL_classifier and self.SSL_classifier_freeze_old):
            return

        freeze_rows = int(max(0, self._prev_seen_classes))
        if freeze_rows <= 0:
            return

        weight = self._get_SSL_classifier_weight_param()
        if weight is None:
            warnings.warn("[SSL-Cls] classifier weight parameter not found; skip old-class freeze.")
            return

        def _hook(grad):
            if grad is None:
                return grad
            grad = grad.clone()
            grad[:freeze_rows] = 0
            return grad

        self._SSL_classifier_grad_hook = weight.register_hook(_hook)

    def _encode_SSL(self, image: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            SSL_feat = self.SSL(image)
        return SSL_feat / SSL_feat.norm(dim=1, keepdim=True).clamp_min(1e-6)

    # SPACE (Sec. 3.3): Mahalanobis distance to per-class prototypes built from SSL features.
    def _SPACE_prototype_logits(self, SSL_feat: torch.Tensor, use_all_text: bool = False):
        if use_all_text:
            proto = self.SPACE_prototypes
            counts = self.SPACE_prototype_counts
        else:
            proto = self.SPACE_prototypes[:self.seen_classes]
            counts = self.SPACE_prototype_counts[:self.seen_classes]

        if proto.numel() == 0:
            return None

        proto = proto / proto.norm(dim=1, keepdim=True).clamp_min(1e-6)
        cosine_logits = self.prototype_scale * (SSL_feat @ proto.t())

        if self.SPACE_metric == "cosine":
            logits = cosine_logits
        elif self.SPACE_metric == "l2":
            diff = SSL_feat[:, None, :] - proto[None, :, :]
            logits = -(diff * diff).sum(dim=-1)
        else:
            logits = self.SPACE_logit_scale * self._SPACE_mahalanobis_logits(SSL_feat, proto)

        valid_mask = counts > 0
        if valid_mask.any():
            logits[:, ~valid_mask] = -1e4
        else:
            logits.zero_()
        return logits

    def _SPACE_mahalanobis_logits(self, SSL_feat: torch.Tensor, proto: torch.Tensor) -> torch.Tensor:
        diff = SSL_feat[:, None, :] - proto[None, :, :]
        if not self.SPACE_full_cov:
            return -(diff * diff).sum(dim=-1)

        num_cls = proto.shape[0]
        if self.SPACE_per_class:
            inv_cov = self.SPACE_class_inv_cov[:num_cls]
            ready = self.SPACE_class_cov_ready[:num_cls]
            if (~ready).any():
                if bool(self.SPACE_common_cov_ready.item()):
                    fallback = self.SPACE_shared_inv_cov.unsqueeze(0).expand_as(inv_cov)
                else:
                    eye = torch.eye(self.SSL_dim, device=self.device, dtype=inv_cov.dtype)
                    fallback = eye.unsqueeze(0).expand_as(inv_cov)
                inv_cov = torch.where(ready.view(-1, 1, 1), inv_cov, fallback)
        else:
            inv_cov = self.SPACE_shared_inv_cov.unsqueeze(0).expand(num_cls, -1, -1)

        dist = torch.einsum("bcd,cde,bce->bc", diff, inv_cov, diff)
        return -dist

    def _SPACE_shrink_cov(self, cov: torch.Tensor) -> torch.Tensor:
        cov = 0.5 * (cov + cov.t())
        diag_mean = torch.diagonal(cov).mean()
        off_diag = cov.clone()
        off_diag.fill_diagonal_(0.0)
        mask = off_diag != 0.0
        if mask.any():
            off_diag_mean = (off_diag * mask).sum() / mask.sum()
        else:
            off_diag_mean = torch.zeros((), device=cov.device, dtype=cov.dtype)
        eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
        return cov + (self.SPACE_alpha1 * diag_mean * eye) + (self.SPACE_alpha2 * off_diag_mean * (1.0 - eye))

    def _SPACE_normalize_cov(self, cov: torch.Tensor) -> torch.Tensor:
        sd = torch.sqrt(torch.diagonal(cov).clamp_min(self.SPACE_cov_eps))
        denom = torch.matmul(sd.unsqueeze(1), sd.unsqueeze(0)).clamp_min(self.SPACE_cov_eps)
        return cov / denom

    def _SPACE_cov_inverse(self, cov: torch.Tensor) -> torch.Tensor:
        cov = 0.5 * (cov + cov.t())
        eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
        cov = cov + (self.SPACE_cov_eps * eye)
        inv_cov = torch.linalg.pinv(cov).to(dtype=torch.float32)
        return 0.5 * (inv_cov + inv_cov.t())

    @torch.no_grad()
    def refresh_SPACE_from_loader(self, data_loader):
        if not (self.use_SG and self.SPACE_head):
            return
        if self.SSL is None:
            return

        sums = torch.zeros_like(self.SPACE_prototypes)
        counts = torch.zeros_like(self.SPACE_prototype_counts)
        shared_sum = torch.zeros(self.SSL_dim, device=self.device)
        shared_xxt = torch.zeros(self.SSL_dim, self.SSL_dim, device=self.device)
        shared_count = 0.0
        class_sum = {}
        class_xxt = {}
        class_count = {}

        self.SSL.eval()

        for batch in data_loader:
            if len(batch) < 2:
                continue
            image = batch[0].to(self.device, non_blocking=True).float()
            target = batch[1].to(self.device, non_blocking=True).long()

            valid = (target >= 0) & (target < self.total_classes)
            if not valid.any():
                continue
            image = image[valid]
            target = target[valid]

            SSL_feat = self.SSL(image)
            SSL_feat = SSL_feat / SSL_feat.norm(dim=1, keepdim=True).clamp_min(1e-6)

            sums.index_add_(0, target, SSL_feat)
            counts.index_add_(0, target, torch.ones_like(target, dtype=counts.dtype))
            shared_sum += SSL_feat.sum(dim=0)
            shared_xxt += SSL_feat.t() @ SSL_feat
            shared_count += float(SSL_feat.shape[0])

            if self.SPACE_full_cov and self.SPACE_per_class:
                for cls in target.unique():
                    cls_idx = int(cls.item())
                    mask = target == cls
                    feat_cls = SSL_feat[mask]
                    n = int(feat_cls.shape[0])
                    if n == 0:
                        continue
                    s = feat_cls.sum(dim=0)
                    xxt = feat_cls.t() @ feat_cls
                    if cls_idx not in class_sum:
                        class_sum[cls_idx] = s
                        class_xxt[cls_idx] = xxt
                        class_count[cls_idx] = n
                    else:
                        class_sum[cls_idx] += s
                        class_xxt[cls_idx] += xxt
                        class_count[cls_idx] += n

        valid_cls = counts > 0
        if valid_cls.any():
            means = sums[valid_cls] / counts[valid_cls].unsqueeze(1)
            means = means / means.norm(dim=1, keepdim=True).clamp_min(1e-6)
            self.SPACE_prototypes[valid_cls] = means
            self.SPACE_prototype_counts[valid_cls] = counts[valid_cls]

        if not self.SPACE_full_cov:
            return

        if shared_count > 1.0:
            mean_shared = shared_sum / shared_count
            denom = max(shared_count - 1.0, 1.0)
            cov_new = (shared_xxt - (shared_count * torch.outer(mean_shared, mean_shared))) / denom
            cov_new = 0.5 * (cov_new + cov_new.t())
            if self.SPACE_shrink:
                cov_new = self._SPACE_shrink_cov(cov_new)
            if self.SPACE_norm_cov:
                cov_new = self._SPACE_normalize_cov(cov_new)

            if self.SPACE_ratio_update and bool(self.SPACE_common_cov_ready.item()):
                seen = int(getattr(self, "seen_classes", 0))
                new_cls = len(getattr(self, "current_task_class_names", []))
                known = max(0, seen - new_cls)
                ratio = float(known / max(seen, 1))
                self.SPACE_shared_cov.mul_(ratio).add_(cov_new, alpha=(1.0 - ratio))
            else:
                self.SPACE_shared_cov.copy_(cov_new)

            self.SPACE_shared_inv_cov.copy_(self._SPACE_cov_inverse(self.SPACE_shared_cov))
            self.SPACE_common_cov_ready.fill_(True)

        if self.SPACE_per_class:
            for cls_idx, n in class_count.items():
                if n <= 1:
                    continue
                mean_cls = class_sum[cls_idx] / float(n)
                denom = max(float(n - 1), 1.0)
                cov_cls = (class_xxt[cls_idx] - (float(n) * torch.outer(mean_cls, mean_cls))) / denom
                cov_cls = 0.5 * (cov_cls + cov_cls.t())
                if self.SPACE_shrink:
                    cov_cls = self._SPACE_shrink_cov(cov_cls)
                if self.SPACE_norm_cov:
                    cov_cls = self._SPACE_normalize_cov(cov_cls)
                self.SPACE_class_inv_cov[cls_idx] = self._SPACE_cov_inverse(cov_cls)
                self.SPACE_class_cov_ready[cls_idx] = True


    def _compute_logits(self, image, use_all_text=False):
        image = image.to(self.device, non_blocking=True)

        clip_image_features = self.model.encode_image(image)
        clip_image_features = clip_image_features / clip_image_features.norm(dim=1, keepdim=True)

        SSL_feat = None
        SPACE_logits = None
        if getattr(self, "SSL", None) is not None:
            SSL_feat = self._encode_SSL(image)
            if self.SPACE_head and (not self.use_SSL_classifier):
                SPACE_logits = self._SPACE_prototype_logits(SSL_feat, use_all_text=use_all_text)
            else:
                SPACE_logits_full = self.SSL_clsf(SSL_feat)
                SPACE_logits = SPACE_logits_full if use_all_text else SPACE_logits_full[:, :self.seen_classes]

        image_features = clip_image_features

        if use_all_text:
            text_features = getattr(self, "cached_all_text_features", None)
            if text_features is None:
                with torch.no_grad():
                    tf = self.model.encode_text(self.all_text_tokens)
                    text_features = tf / tf.norm(dim=1, keepdim=True)
                self.cached_all_text_features = text_features
        else:
            text_features = getattr(self, "cached_text_features", None)
            if text_features is None:
                with torch.no_grad():
                    tf = self.model.encode_text(self.text_tokens)
                    text_features = tf / tf.norm(dim=1, keepdim=True)
                self.cached_text_features = text_features

        clip_logits = self.model.logit_scale.exp() * (image_features @ text_features.t())

        if SPACE_logits is None:
            return clip_logits

        # Logit fusion (Eq. 8): z(x) = (1-β)*z_CLIP + β*z_SSL
        # Fused at logit level (not feature level) to preserve CLIP's image-text alignment.
        fused = (1.0 - self.fusion_beta) * clip_logits + self.fusion_beta * SPACE_logits
        return fused

    def forward(self, image, test=False, all_test=False, return_feature=False, replay=None):
        image = image.to(self.device, non_blocking=True).float()
        use_all_text = bool(test and all_test)

        logits = self._compute_logits(image, use_all_text=use_all_text)

        if return_feature:
            clip_img_feat = self.model.encode_image(image)
            clip_img_feat = clip_img_feat / clip_img_feat.norm(dim=1, keepdim=True).clamp_min(1e-6)

            txt_feat = self.cached_all_text_features if use_all_text else self.cached_text_features
            if txt_feat is None:
                with torch.no_grad():
                    toks = self.all_text_tokens if use_all_text else self.text_tokens
                    tf = self.model.encode_text(toks)
                    txt_feat = tf / tf.norm(dim=1, keepdim=True).clamp_min(1e-6)

            SSL_feat = None
            if getattr(self, "use_SG", False) and getattr(self, "SSL", None) is not None:
                SSL_feat = self._encode_SSL(image)

            out = logits.softmax(dim=-1) if test else logits
            return out, clip_img_feat, txt_feat, SSL_feat

        return logits.softmax(dim=-1) if test else logits


    def adaptation(self, task_id, reset=False):
        self.current_task += 1
        self._prev_seen_classes = len(self.current_class_names)
        self.current_task_class_names = get_class_names(self.classes_names, self.class_ids_per_task[task_id])
        if (
            self.use_SG
            and self.use_SSL_classifier
            and self.SSL_classifier_dynamic_expand
            and task_id > 0
        ):
            n_new = len(self.current_task_class_names)
            weight = self._get_SSL_classifier_weight_param()
            if weight is not None:
                new_weight = torch.randn(n_new, weight.shape[1], device=weight.device, dtype=weight.dtype) * 0.01
                self.SSL_clsf.add_weight(new_weight)
        self.current_class_names += self.current_task_class_names
        self.text_tokens = clip.tokenize(
            [self.prompt_template.format(c) for c in self.current_class_names]
        ).to(self.device)
        self.current_task_text_tokens = clip.tokenize(
            [self.prompt_template.format(c) for c in self.current_task_class_names]
        ).to(self.device)
        if self.current_task == 0:
            class_names = []
            for i in range(self.cfg.task_num):
                class_names += get_class_names(self.classes_names, self.class_ids_per_task[i])
            self.all_class_names = class_names
            self.all_text_tokens = clip.tokenize(
                [self.prompt_template.format(c) for c in self.all_class_names]
            ).to(self.device)
        self.seen_classes = len(self.current_class_names)

        self.cached_text_features = None
        self.cached_all_text_features = None

        with torch.no_grad():
            tf = self.model.encode_text(self.text_tokens)
            self.cached_text_features = tf / tf.norm(dim=1, keepdim=True)

        if hasattr(self, "all_text_tokens") and self.all_text_tokens is not None:
            with torch.no_grad():
                atf = self.model.encode_text(self.all_text_tokens)
                self.cached_all_text_features = atf / atf.norm(dim=1, keepdim=True)

        self._configure_SSL_classifier_freeze_mask()



def load_model(cfg: DictConfig, device: torch.device) -> nn.Module:
    if cfg.scenario == "class":
        return ClassIncrementalCLIP(cfg, device)
    else:
        raise ValueError(f"""
            `{cfg.scenarios}` is not a valid scenario,
            Please choose from ['class', "domain', 'task-agnostic']
        """)
