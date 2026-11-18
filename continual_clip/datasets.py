

import os
import re
import numpy as np
import torch.nn as nn

from continuum import ClassIncremental, InstanceIncremental
from continuum.datasets import (
    CIFAR100, ImageNet100, TinyImageNet200, ImageFolderDataset, Core50, CUB200, Food101,OxfordPet,Caltech101
)
from .utils import get_dataset_class_names, get_workdir


VTAB_TASK_CLASS_NAMES = {
    "task_0_resisc45": [
        "airplane", "airport", "baseball diamond", "basketball court", "beach",
        "bridge", "chaparral", "church", "circular farmland", "cloud"
    ],
    "task_1_dtd": [
        "banded", "blotchy", "braided", "bubbly", "bumpy",
        "chequered", "cobwebbed", "cracked", "crosshatched", "crystalline"
    ],
    "task_2_pets": [
        "Abyssinian Cat", "American Bulldog", "American Pit Bull Terrier", "Basset Hound", "Beagle",
        "Bengal Cat", "Birman", "Bombay Cat", "Boxer Dog", "British Shorthair Cat"
    ],
    "task_3_eurosat": [
        "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
        "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
    ],
    "task_4_flowers102": [
        "petunia", "wild pansy", "primula", "sunflower", "pelargonium",
        "bishop of llandaff", "gaura", "geranium", "orange dahlia", "pink-yellow dahlia"
    ],
}
VTAB_TASK_SEQUENCE = list(VTAB_TASK_CLASS_NAMES.keys())
VTAB_IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


class ImageNet_C(ImageFolderDataset):
    """Continuum dataset for datasets with tree-like structure.
    :param train_folder: The folder of the train data.
    :param test_folder: The folder of the test data.
    :param download: Dummy parameter.
    """

    def __init__(
            self,
            data_path: str,
            train: bool = True,
            download: bool = False,
    ):
        super().__init__(data_path=data_path, train=train, download=download)

    def get_data(self):
        self.data_path = self.data_path
        return super().get_data()


class ImageNet1000(ImageFolderDataset):
    """Continuum dataset for datasets with tree-like structure.
    :param train_folder: The folder of the train data.
    :param test_folder: The folder of the test data.
    :param download: Dummy parameter.
    """

    def __init__(
            self,
            data_path: str,
            train: bool = True,
            download: bool = False,
    ):
        super().__init__(data_path=data_path, train=train, download=download)

    def get_data(self):
        if self.train:
            self.data_path = os.path.join(self.data_path, "train")
        else:
            self.data_path = os.path.join(self.data_path, "val")
        return super().get_data()


class ImageNet_R(ImageFolderDataset):
    """Continuum dataset for datasets with tree-like structure.
    :param train_folder: The folder of the train data.
    :param test_folder: The folder of the test data.
    :param download: Dummy parameter.
    """

    def __init__(
            self,
            data_path: str,
            train: bool = True,
            download: bool = False,
    ):
        super().__init__(data_path=data_path, train=train, download=download)
    @property
    def transformations(self):
        """Default transformations if nothing is provided to the scenario."""
        return [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ]

    def get_data(self):
        if self.train:
            self.data_path = os.path.join(self.data_path, "train")
        else:
            self.data_path = os.path.join(self.data_path, "test")
        return super().get_data()

class VTAB(ImageFolderDataset):
    """Continuum dataset for datasets with tree-like structure.
    :param train_folder: The folder of the train data.
    :param test_folder: The folder of the test data.
    :param download: Dummy parameter.
    """

    def __init__(
            self,
            data_path: str,
            train: bool = True,
            download: bool = False,
    ):
        super().__init__(data_path=data_path, train=train, download=download)
    @property
    def transformations(self):
        """Default transformations if nothing is provided to the scenario."""
        return [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ]

    def get_data(self):
        split_dir = "train" if self.train else "test"
        candidate_path = os.path.join(self.data_path, split_dir)
        if os.path.isdir(candidate_path):
            self.data_path = candidate_path
        return super().get_data()


class VTABMultiTask(ImageFolderDataset):
    def __init__(
            self,
            data_path: str,
            task_names,
            train: bool = True,
            download: bool = False,
    ):
        self.task_names = list(task_names)
        self.class_names = [
            class_name
            for task_name in self.task_names
            for class_name in VTAB_TASK_CLASS_NAMES[task_name]
        ]
        super().__init__(data_path=data_path, train=train, download=download)

    @property
    def transformations(self):
        return [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ]

    def _resolve_task_root(self, task_name: str) -> str:
        task_root = os.path.join(self.data_path, task_name)
        if not os.path.isdir(task_root):
            raise FileNotFoundError(f"VTAB task directory not found: {task_root}")

        split_dir = "train" if self.train else "test"
        split_root = os.path.join(task_root, split_dir)
        if os.path.isdir(split_root):
            return split_root
        return task_root

    def get_data(self):
        samples = []
        global_class_idx = 0

        for task_name in self.task_names:
            task_root = self._resolve_task_root(task_name)
            for class_name in VTAB_TASK_CLASS_NAMES[task_name]:
                class_dir = os.path.join(task_root, class_name)
                if not os.path.isdir(class_dir):
                    raise FileNotFoundError(f"VTAB class directory not found: {class_dir}")

                image_names = sorted(
                    file_name for file_name in os.listdir(class_dir)
                    if os.path.isfile(os.path.join(class_dir, file_name))
                    and file_name.lower().endswith(VTAB_IMG_EXTENSIONS)
                )
                if not image_names:
                    raise FileNotFoundError(
                        f"Found no valid files for VTAB class '{class_name}' in {class_dir}"
                    )

                for file_name in image_names:
                    samples.append((os.path.join(class_dir, file_name), global_class_idx))
                global_class_idx += 1

        x, y, t = self._format(samples)
        self.list_classes = np.unique(y)
        return x, y, t


def _resolve_vtab_data_path(cfg):
    candidate_paths = []
    if cfg.dataset == "vtab":
        candidate_paths.append(cfg.dataset_root)
    else:
        candidate_paths.append(os.path.join(cfg.dataset_root, cfg.dataset))
        candidate_paths.append(cfg.dataset_root)

    for candidate_path in candidate_paths:
        if os.path.isdir(candidate_path):
            return candidate_path

    raise FileNotFoundError(
        f"Could not find VTAB dataset path for dataset={cfg.dataset!r}. "
        f"Tried: {candidate_paths}"
    )


def _resolve_vtab_multitask_names(dataset_name: str):
    match = re.fullmatch(r"vtab_(\d+)tasks", str(dataset_name))
    if match is None:
        return None

    num_tasks = int(match.group(1))
    if num_tasks < 1 or num_tasks > len(VTAB_TASK_SEQUENCE):
        raise ValueError(
            f"Unsupported VTAB multitask dataset={dataset_name!r}. "
            f"Expected task count between 1 and {len(VTAB_TASK_SEQUENCE)}."
        )
    return VTAB_TASK_SEQUENCE[:num_tasks]


def get_dataset(cfg, is_train, transforms=None):
    if cfg.dataset == "cifar100":
        data_path = cfg.dataset_root
        dataset = CIFAR100(
            data_path=data_path, 
            download=True, 
            train=is_train, 
            # transforms=transforms
        )
        classes_names = dataset.dataset.classes
    elif cfg.dataset == "imagenet_R":
        data_path = cfg.dataset_root
        dataset = ImageNet_R(
            data_path, 
            train=is_train
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    elif cfg.dataset == "cub200":
        # Use train or test split based on is_train
        split = "train" if is_train else "test"
        data_path = os.path.join(cfg.dataset_root, split)
        if not os.path.exists(data_path):
            # Fallback: use nested path
            data_path = os.path.join(cfg.dataset_root, cfg.dataset, split)
        dataset = ImageFolderDataset(
            data_path=data_path,
            train=is_train,
            download=False
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    elif cfg.dataset == "food101":
        data_path = cfg.dataset_root
        dataset = Food101(
            data_path, 
            train=is_train
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    elif cfg.dataset == "oxford_pet":
        data_path = cfg.dataset_root
        dataset = OxfordPet(
            data_path, 
            train=is_train
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)
    elif cfg.dataset == "caltech101":
        data_path = cfg.dataset_root
        dataset = Caltech101(
            data_path, 
            train=is_train
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)

    elif _resolve_vtab_multitask_names(cfg.dataset) is not None:
        task_names = _resolve_vtab_multitask_names(cfg.dataset)
        data_path = cfg.dataset_root
        dataset = VTABMultiTask(
            data_path,
            task_names=task_names,
            train=is_train
        )
        classes_names = dataset.class_names

    elif cfg.dataset == "vtab" or cfg.dataset.startswith("task_"):
        data_path = _resolve_vtab_data_path(cfg)
        dataset = VTAB(
            data_path, 
            train=is_train
        )
        classes_names = get_dataset_class_names(
            cfg.workdir, cfg.dataset, dataset_root=data_path
        )
    elif cfg.dataset == "imagenet_c":
        data_path = cfg.dataset_root
        dataset = ImageNet_C(
            data_path, 
            train=is_train
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)

    elif cfg.dataset == "tinyimagenet":
        data_path = os.path.join(cfg.dataset_root, cfg.dataset)
        dataset = TinyImageNet200(
            data_path, 
            train=is_train,
            download=True
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)
        
    elif cfg.dataset == "imagenet100":
        data_path = cfg.dataset_root
        dataset = ImageNet100(
            data_path, 
            train=is_train,
            data_subset=os.path.join(get_workdir(os.getcwd()), "class_orders/train_100.txt" if is_train else "class_orders/val_100.txt")
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)

    elif cfg.dataset == "imagenet1000":
        data_path = cfg.dataset_root
        dataset = ImageNet1000(
            data_path, 
            train=is_train
        )
        classes_names = get_dataset_class_names(cfg.workdir, cfg.dataset)

    elif cfg.dataset == "core50":
        data_path = os.path.join(cfg.dataset_root, cfg.dataset)
        dataset = dataset = Core50(
            data_path, 
            scenario="domains", 
            classification="category", 
            train=is_train
        )
        classes_names = [
            "plug adapters", "mobile phones", "scissors", "light bulbs", "cans", 
            "glasses", "balls", "markers", "cups", "remote controls"
        ]
    
    else:
        raise ValueError(f"'{cfg.dataset}' is an invalid dataset.")

    return dataset, classes_names


def build_cl_scenarios(cfg, is_train, transforms) -> nn.Module:

    dataset, classes_names = get_dataset(cfg, is_train)

    if cfg.scenario == "class":
        scenario = ClassIncremental(
            dataset,
            initial_increment=cfg.initial_increment,
            increment=cfg.increment,
            transformations=transforms.transforms, # Convert Compose into list
            class_order=cfg.class_order,
        )

    elif cfg.scenario == "domain":
        scenario = InstanceIncremental(
            dataset,
            transformations=transforms.transforms,
        )

    elif cfg.scenario == "task-agnostic":
        raise NotImplementedError("Method has not been implemented. Soon be added.")

    else:
        raise ValueError(
            f"You have entered `{cfg.scenario}` which is not a defined scenario, "
            "please choose from {'class', 'domain', 'task-agnostic'}."
        )

    return scenario, classes_names
