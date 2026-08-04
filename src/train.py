__author__ = "Pinkas Matěj"
__maintainer__ = "Pinkas Matěj"
__email__ = "pinkas.matej@gmail.com"
__created__ = "04/08/2026"
__date__ = "04/08/2026"
__status__ = "Prototype"
__version__ = "0.1.0"
__copyright__ = ""
__license__ = ""
__credits__ = []

"""
Project: Animals_Vehicles_Classifier
Filename: train.py
Directory: src/
"""

import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import CifarConvNet
from trainer import PytorchTrainer


def get_config() -> dict:
    return {
        'train_parameters': {
            'learning_rate': 0.001,
            'epochs': 25,
            'batch_size': 128,
            'weight_decay': 1e-4,
            'lr_drop_factor': 0.5,
            'lr_drop_patience': 3,
        },
        'directory': {
            'dataset_dir': 'data/dataset',
            'model_path': 'data/model/cifar10_cnn.pth',
            'checkpoint_dir': 'data/model/checkpoints',
            'tensorboard_dir': 'data/runs',
            'wandb_dir': 'data/wandb'
        },
        'model_parameters': {
            'load_model': False
        }
    }


def main():
    config = get_config()
    project_root = Path(__file__).resolve().parent.parent

    dataset_dir = project_root / config['directory']['dataset_dir']
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Standard CIFAR-10 data augmentation
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_dataset = datasets.CIFAR10(str(dataset_dir), train=True, download=True, transform=train_transform)
    val_dataset = datasets.CIFAR10(str(dataset_dir), train=False, download=True, transform=val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=config['train_parameters']['batch_size'],
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config['train_parameters']['batch_size'],
        shuffle=False, num_workers=4, pin_memory=True
    )

    model = CifarConvNet()
    trainer = PytorchTrainer(model, config, train_loader, val_loader)
    trainer.run()


if __name__ == "__main__":
    main()
