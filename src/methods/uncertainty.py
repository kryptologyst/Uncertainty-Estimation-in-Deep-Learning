"""
Uncertainty Estimation Methods for Deep Learning Models.

This module implements various uncertainty estimation techniques including
Monte Carlo Dropout, Deep Ensembles, and Temperature Scaling for quantifying
both epistemic and aleatoric uncertainty in neural network predictions.
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class UncertaintyEstimator(ABC):
    """Abstract base class for uncertainty estimation methods."""

    @abstractmethod
    def estimate_uncertainty(
        self, model: nn.Module, dataloader: DataLoader, device: torch.device
    ) -> Dict[str, np.ndarray]:
        """
        Estimate uncertainty for predictions.

        Args:
            model: The neural network model
            dataloader: DataLoader containing test data
            device: Device to run inference on

        Returns:
            Dictionary containing uncertainty estimates
        """
        pass


class MonteCarloDropout(UncertaintyEstimator):
    """
    Monte Carlo Dropout for epistemic uncertainty estimation.

    This method estimates epistemic uncertainty by running multiple forward passes
    with dropout enabled during inference and computing the variance of predictions.
    """

    def __init__(self, n_samples: int = 100, dropout_rate: float = 0.2):
        """
        Initialize Monte Carlo Dropout estimator.

        Args:
            n_samples: Number of Monte Carlo samples
            dropout_rate: Dropout rate for uncertainty estimation
        """
        self.n_samples = n_samples
        self.dropout_rate = dropout_rate

    def estimate_uncertainty(
        self, model: nn.Module, dataloader: DataLoader, device: torch.device
    ) -> Dict[str, np.ndarray]:
        """
        Estimate epistemic uncertainty using Monte Carlo Dropout.

        Args:
            model: The neural network model
            dataloader: DataLoader containing test data
            device: Device to run inference on

        Returns:
            Dictionary containing:
                - predictions: Mean predictions
                - epistemic_uncertainty: Epistemic uncertainty (variance)
                - aleatoric_uncertainty: Aleatoric uncertainty (if available)
        """
        model.eval()  # Set to eval mode but keep dropout active
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in tqdm(dataloader, desc="MC Dropout"):
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                # Collect multiple predictions with dropout
                batch_predictions = []
                for _ in range(self.n_samples):
                    pred = model(batch_x)
                    batch_predictions.append(pred.cpu().numpy())
                
                batch_predictions = np.array(batch_predictions)
                all_predictions.append(batch_predictions)
                all_targets.append(batch_y.cpu().numpy())
        
        # Stack all predictions
        all_predictions = np.concatenate(all_predictions, axis=1)  # (n_samples, n_test, n_classes)
        all_targets = np.concatenate(all_targets)
        
        # Calculate uncertainty metrics
        mean_predictions = np.mean(all_predictions, axis=0)
        epistemic_uncertainty = np.var(all_predictions, axis=0)
        
        # Calculate aleatoric uncertainty (entropy of mean predictions)
        aleatoric_uncertainty = -np.sum(mean_predictions * np.log(mean_predictions + 1e-8), axis=1)
        
        return {
            "predictions": mean_predictions,
            "epistemic_uncertainty": epistemic_uncertainty,
            "aleatoric_uncertainty": aleatoric_uncertainty,
            "targets": all_targets,
            "raw_predictions": all_predictions
        }


class DeepEnsemble(UncertaintyEstimator):
    """
    Deep Ensemble for uncertainty estimation.

    This method trains multiple models with different initializations and
    estimates uncertainty from the ensemble predictions.
    """

    def __init__(self, models: List[nn.Module]):
        """
        Initialize Deep Ensemble estimator.

        Args:
            models: List of trained models for ensemble
        """
        self.models = models

    def estimate_uncertainty(
        self, model: nn.Module, dataloader: DataLoader, device: torch.device
    ) -> Dict[str, np.ndarray]:
        """
        Estimate uncertainty using Deep Ensemble.

        Args:
            model: Not used (ensemble models are used instead)
            dataloader: DataLoader containing test data
            device: Device to run inference on

        Returns:
            Dictionary containing uncertainty estimates
        """
        all_predictions = []
        all_targets = []
        
        for model in self.models:
            model.eval()
            model_predictions = []
            
            with torch.no_grad():
                for batch_x, batch_y in tqdm(dataloader, desc=f"Ensemble Model"):
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    
                    pred = model(batch_x)
                    model_predictions.append(pred.cpu().numpy())
                    
                    if len(all_targets) == 0:  # Only collect targets once
                        all_targets.append(batch_y.cpu().numpy())
            
            model_predictions = np.concatenate(model_predictions, axis=0)
            all_predictions.append(model_predictions)
        
        all_predictions = np.array(all_predictions)  # (n_models, n_test, n_classes)
        all_targets = np.concatenate(all_targets)
        
        # Calculate uncertainty metrics
        mean_predictions = np.mean(all_predictions, axis=0)
        epistemic_uncertainty = np.var(all_predictions, axis=0)
        
        # Calculate aleatoric uncertainty
        aleatoric_uncertainty = -np.sum(mean_predictions * np.log(mean_predictions + 1e-8), axis=1)
        
        return {
            "predictions": mean_predictions,
            "epistemic_uncertainty": epistemic_uncertainty,
            "aleatoric_uncertainty": aleatoric_uncertainty,
            "targets": all_targets,
            "raw_predictions": all_predictions
        }


class TemperatureScaling(UncertaintyEstimator):
    """
    Temperature Scaling for calibration and uncertainty estimation.

    This method learns a temperature parameter to calibrate model predictions
    and improve uncertainty estimates.
    """

    def __init__(self, temperature: float = 1.0):
        """
        Initialize Temperature Scaling estimator.

        Args:
            temperature: Initial temperature parameter
        """
        self.temperature = nn.Parameter(torch.ones(1) * temperature)

    def calibrate(
        self, 
        model: nn.Module, 
        val_dataloader: DataLoader, 
        device: torch.device,
        lr: float = 0.01,
        max_iter: int = 50
    ) -> None:
        """
        Calibrate temperature parameter on validation set.

        Args:
            model: The neural network model
            val_dataloader: Validation DataLoader
            device: Device to run calibration on
            lr: Learning rate for temperature optimization
            max_iter: Maximum iterations for optimization
        """
        model.eval()
        self.temperature = self.temperature.to(device)
        
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        
        def eval_loss():
            loss = 0.0
            n_samples = 0
            
            with torch.no_grad():
                for batch_x, batch_y in val_dataloader:
                    batch_x = batch_x.to(device)
                    batch_y = batch_y.to(device)
                    
                    logits = model(batch_x)
                    scaled_logits = logits / self.temperature
                    
                    loss += F.cross_entropy(scaled_logits, batch_y, reduction='sum')
                    n_samples += batch_x.size(0)
            
            return loss / n_samples
        
        optimizer.step(eval_loss)
        logger.info(f"Calibrated temperature: {self.temperature.item():.4f}")

    def estimate_uncertainty(
        self, model: nn.Module, dataloader: DataLoader, device: torch.device
    ) -> Dict[str, np.ndarray]:
        """
        Estimate uncertainty using Temperature Scaling.

        Args:
            model: The neural network model
            dataloader: DataLoader containing test data
            device: Device to run inference on

        Returns:
            Dictionary containing calibrated predictions and uncertainty
        """
        model.eval()
        self.temperature = self.temperature.to(device)
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in tqdm(dataloader, desc="Temperature Scaling"):
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                logits = model(batch_x)
                scaled_logits = logits / self.temperature
                predictions = F.softmax(scaled_logits, dim=1)
                
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())
        
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets)
        
        # Calculate uncertainty metrics
        epistemic_uncertainty = np.var(all_predictions, axis=1, keepdims=True)
        aleatoric_uncertainty = -np.sum(all_predictions * np.log(all_predictions + 1e-8), axis=1)
        
        return {
            "predictions": all_predictions,
            "epistemic_uncertainty": epistemic_uncertainty,
            "aleatoric_uncertainty": aleatoric_uncertainty,
            "targets": all_targets,
            "temperature": self.temperature.item()
        }


class UncertaintyMetrics:
    """Utility class for computing uncertainty estimation metrics."""

    @staticmethod
    def expected_calibration_error(
        predictions: np.ndarray,
        targets: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """
        Calculate Expected Calibration Error (ECE).

        Args:
            predictions: Model predictions (probabilities)
            targets: True labels
            n_bins: Number of bins for calibration

        Returns:
            Expected Calibration Error
        """
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (predictions.max(axis=1) > bin_lower) & (predictions.max(axis=1) <= bin_upper)
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                accuracy_in_bin = (targets == predictions.argmax(axis=1))[in_bin].mean()
                avg_confidence_in_bin = predictions.max(axis=1)[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece

    @staticmethod
    def brier_score(predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        Calculate Brier Score.

        Args:
            predictions: Model predictions (probabilities)
            targets: True labels

        Returns:
            Brier Score
        """
        n_classes = predictions.shape[1]
        targets_one_hot = np.eye(n_classes)[targets]
        return np.mean(np.sum((predictions - targets_one_hot) ** 2, axis=1))

    @staticmethod
    def negative_log_likelihood(
        predictions: np.ndarray, 
        targets: np.ndarray
    ) -> float:
        """
        Calculate Negative Log Likelihood.

        Args:
            predictions: Model predictions (probabilities)
            targets: True labels

        Returns:
            Negative Log Likelihood
        """
        predictions = np.clip(predictions, 1e-8, 1.0)
        return -np.mean(np.log(predictions[np.arange(len(targets)), targets]))

    @staticmethod
    def reliability_diagram_data(
        predictions: np.ndarray,
        targets: np.ndarray,
        n_bins: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate data for reliability diagram.

        Args:
            predictions: Model predictions (probabilities)
            targets: True labels
            n_bins: Number of bins

        Returns:
            Tuple of (bin_centers, accuracies, confidences, counts)
        """
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        bin_centers = (bin_lowers + bin_uppers) / 2

        accuracies = []
        confidences = []
        counts = []

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (predictions.max(axis=1) > bin_lower) & (predictions.max(axis=1) <= bin_upper)
            prop_in_bin = in_bin.sum()

            if prop_in_bin > 0:
                accuracy_in_bin = (targets == predictions.argmax(axis=1))[in_bin].mean()
                avg_confidence_in_bin = predictions.max(axis=1)[in_bin].mean()
                
                accuracies.append(accuracy_in_bin)
                confidences.append(avg_confidence_in_bin)
                counts.append(prop_in_bin)
            else:
                accuracies.append(0)
                confidences.append(0)
                counts.append(0)

        return np.array(bin_centers), np.array(accuracies), np.array(confidences), np.array(counts)
