"""
Data handling and preprocessing utilities for uncertainty estimation.

This module provides data loading, preprocessing, and synthetic data generation
capabilities for uncertainty estimation experiments.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class TabularDataset(Dataset):
    """PyTorch Dataset for tabular data."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Initialize TabularDataset.

        Args:
            X: Feature matrix
            y: Target labels
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get item by index."""
        return self.X[idx], self.y[idx]


class DataManager:
    """Manager class for data loading, preprocessing, and splitting."""

    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize DataManager.

        Args:
            data_dir: Directory containing data files
        """
        self.data_dir = data_dir or Path("data")
        self.data_dir.mkdir(exist_ok=True)
        
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names: List[str] = []
        self.target_names: List[str] = []
        self.metadata: Dict = {}

    def load_iris_data(self) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Load and preprocess Iris dataset.

        Returns:
            Tuple of (X, y, metadata)
        """
        logger.info("Loading Iris dataset")
        
        # Load data
        iris = load_iris()
        X = iris.data
        y = iris.target
        
        # Set feature and target names
        self.feature_names = iris.feature_names
        self.target_names = iris.target_names
        
        # Create metadata
        metadata = {
            "dataset_name": "iris",
            "n_samples": len(X),
            "n_features": X.shape[1],
            "n_classes": len(np.unique(y)),
            "feature_names": self.feature_names,
            "target_names": self.target_names.tolist(),
            "feature_types": ["continuous"] * X.shape[1],
            "target_type": "categorical",
            "sensitive_attributes": [],
            "monotonic_features": [],
            "description": "Classic iris flower classification dataset"
        }
        
        self.metadata = metadata
        logger.info(f"Loaded Iris dataset: {len(X)} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
        
        return X, y, metadata

    def generate_synthetic_data(
        self,
        n_samples: int = 1000,
        n_features: int = 10,
        n_classes: int = 3,
        n_informative: int = 5,
        noise: float = 0.1,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Generate synthetic classification data.

        Args:
            n_samples: Number of samples
            n_features: Number of features
            n_classes: Number of classes
            n_informative: Number of informative features
            noise: Noise level
            random_state: Random seed

        Returns:
            Tuple of (X, y, metadata)
        """
        logger.info(f"Generating synthetic data: {n_samples} samples, {n_features} features, {n_classes} classes")
        
        # Generate data
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=0,
            n_clusters_per_class=1,
            n_classes=n_classes,
            noise=noise,
            random_state=random_state
        )
        
        # Set feature and target names
        self.feature_names = [f"feature_{i}" for i in range(n_features)]
        self.target_names = [f"class_{i}" for i in range(n_classes)]
        
        # Create metadata
        metadata = {
            "dataset_name": "synthetic_classification",
            "n_samples": n_samples,
            "n_features": n_features,
            "n_classes": n_classes,
            "n_informative": n_informative,
            "noise": noise,
            "feature_names": self.feature_names,
            "target_names": self.target_names,
            "feature_types": ["continuous"] * n_features,
            "target_type": "categorical",
            "sensitive_attributes": [],
            "monotonic_features": [],
            "description": f"Synthetic classification dataset with {n_informative} informative features"
        }
        
        self.metadata = metadata
        logger.info(f"Generated synthetic data: {len(X)} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
        
        return X, y, metadata

    def preprocess_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        val_size: float = 0.2,
        random_state: int = 42,
        scale_features: bool = True
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Preprocess data and create DataLoaders.

        Args:
            X: Feature matrix
            y: Target labels
            test_size: Test set size
            val_size: Validation set size (from remaining data)
            random_state: Random seed
            scale_features: Whether to scale features

        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        logger.info("Preprocessing data")
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
        )
        
        # Scale features if requested
        if scale_features:
            X_train = self.scaler.fit_transform(X_train)
            X_val = self.scaler.transform(X_val)
            X_test = self.scaler.transform(X_test)
        
        # Create datasets
        train_dataset = TabularDataset(X_train, y_train)
        val_dataset = TabularDataset(X_val, y_val)
        test_dataset = TabularDataset(X_test, y_test)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        logger.info(f"Data split - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
        return train_loader, val_loader, test_loader

    def save_metadata(self, filepath: Optional[Path] = None) -> None:
        """
        Save dataset metadata to JSON file.

        Args:
            filepath: Path to save metadata file
        """
        if filepath is None:
            filepath = self.data_dir / "metadata.json"
        
        with open(filepath, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        logger.info(f"Saved metadata to {filepath}")

    def load_metadata(self, filepath: Optional[Path] = None) -> Dict:
        """
        Load dataset metadata from JSON file.

        Args:
            filepath: Path to metadata file

        Returns:
            Metadata dictionary
        """
        if filepath is None:
            filepath = self.data_dir / "metadata.json"
        
        with open(filepath, 'r') as f:
            metadata = json.load(f)
        
        self.metadata = metadata
        self.feature_names = metadata.get("feature_names", [])
        self.target_names = metadata.get("target_names", [])
        
        logger.info(f"Loaded metadata from {filepath}")
        return metadata


def create_data_loaders(
    dataset_name: str = "iris",
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    **kwargs
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """
    Create data loaders for specified dataset.

    Args:
        dataset_name: Name of dataset ('iris', 'synthetic')
        test_size: Test set size
        val_size: Validation set size
        random_state: Random seed
        **kwargs: Additional parameters for data generation

    Returns:
        Tuple of (train_loader, val_loader, test_loader, metadata)
    """
    data_manager = DataManager()
    
    if dataset_name == "iris":
        X, y, metadata = data_manager.load_iris_data()
    elif dataset_name == "synthetic":
        X, y, metadata = data_manager.generate_synthetic_data(**kwargs)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    
    train_loader, val_loader, test_loader = data_manager.preprocess_data(
        X, y, test_size=test_size, val_size=val_size, random_state=random_state
    )
    
    data_manager.save_metadata()
    
    return train_loader, val_loader, test_loader, metadata


def get_device() -> torch.device:
    """
    Get the best available device (CUDA, MPS, or CPU).

    Returns:
        PyTorch device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS device (Apple Silicon)")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device")
    
    return device


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Set random seed to {seed}")
