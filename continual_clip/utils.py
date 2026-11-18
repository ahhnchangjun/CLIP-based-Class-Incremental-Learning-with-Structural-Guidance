
import os
import json
import yaml

from omegaconf import DictConfig, OmegaConf



def get_class_order(file_name: str) -> list:
    with open(file_name, "r+") as f:
        data = yaml.safe_load(f)
        return data["class_order"]


def get_class_ids_per_task(args):
    yield args.class_order[:args.initial_increment]
    for i in range(args.initial_increment, len(args.class_order), args.increment):
        yield args.class_order[i:i + args.increment]

def get_class_names(classes_names, class_ids_per_task):
    return [classes_names[class_id] for class_id in class_ids_per_task]


def _list_imagefolder_classes(dataset_root):
    if not dataset_root or not os.path.isdir(dataset_root):
        return None

    dir_names = sorted(
        entry.name for entry in os.scandir(dataset_root) if entry.is_dir()
    )
    if not dir_names:
        return None

    split_dirs = {"train", "test", "val"}
    non_split_dirs = [name for name in dir_names if name not in split_dirs]
    if non_split_dirs:
        return non_split_dirs

    for split_name in ("train", "test", "val"):
        split_root = os.path.join(dataset_root, split_name)
        if not os.path.isdir(split_root):
            continue
        class_dirs = sorted(
            entry.name for entry in os.scandir(split_root) if entry.is_dir()
        )
        if class_dirs:
            return class_dirs

    return None


def get_dataset_class_names(workdir, dataset_name, long=False, dataset_root=None):
    class_file = os.path.join(workdir, "dataset_reqs", f"{dataset_name}_classes.txt")
    if os.path.exists(class_file):
        with open(class_file, "r") as f:
            lines = f.read().splitlines()
        return [line.split("\t")[-1] for line in lines]

    if dataset_name == "cifar100":
        from torchvision import datasets

        cifar_root = dataset_root if dataset_root else os.path.join(workdir, "datasets")
        cifar = datasets.CIFAR100(root=cifar_root, train=False, download=False)
        return list(cifar.classes)

    class_names = _list_imagefolder_classes(dataset_root)
    if class_names is not None:
        return class_names

    raise FileNotFoundError(
        f"Class name file not found: {class_file}. "
        f"Could not infer class names from dataset_root={dataset_root!r}."
    )


def save_config(config: DictConfig) -> None:
    OmegaConf.save(config, "config.yaml")


def get_workdir(path=None):
    """Repository root (the directory containing main.py), independent of the clone's folder name
    and of the hydra run directory. `path` is kept for backward compatibility and ignored."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
