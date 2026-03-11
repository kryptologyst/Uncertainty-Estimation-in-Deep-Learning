"""
Evaluation utilities for uncertainty estimation.

This module provides comprehensive evaluation metrics and analysis tools
for assessing uncertainty estimation quality, calibration, and reliability.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch

logger = logging.getLogger(__name__)


class UncertaintyEvaluator:
    """Comprehensive evaluator for uncertainty estimation methods."""

    def __init__(self):
        """Initialize UncertaintyEvaluator."""
        self.results: Dict = {}

    def evaluate_method(
        self,
        method_name: str,
        predictions: np.ndarray,
        targets: np.ndarray,
        epistemic_uncertainty: np.ndarray,
        aleatoric_uncertainty: Optional[np.ndarray] = None,
        raw_predictions: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Evaluate uncertainty estimation method.

        Args:
            method_name: Name of the uncertainty method
            predictions: Mean predictions (probabilities)
            targets: True labels
            epistemic_uncertainty: Epistemic uncertainty estimates
            aleatoric_uncertainty: Aleatoric uncertainty estimates
            raw_predictions: Raw predictions for additional analysis

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating {method_name}")
        
        metrics = {}
        
        # Basic accuracy metrics
        predicted_labels = np.argmax(predictions, axis=1)
        metrics["accuracy"] = accuracy_score(targets, predicted_labels)
        
        # Calibration metrics
        metrics["ece"] = self.expected_calibration_error(predictions, targets)
        metrics["brier_score"] = self.brier_score(predictions, targets)
        metrics["nll"] = self.negative_log_likelihood(predictions, targets)
        
        # Uncertainty metrics
        metrics["mean_epistemic_uncertainty"] = np.mean(epistemic_uncertainty)
        metrics["std_epistemic_uncertainty"] = np.std(epistemic_uncertainty)
        
        if aleatoric_uncertainty is not None:
            metrics["mean_aleatoric_uncertainty"] = np.mean(aleatoric_uncertainty)
            metrics["std_aleatoric_uncertainty"] = np.std(aleatoric_uncertainty)
        
        # Uncertainty calibration
        if raw_predictions is not None:
            metrics["uncertainty_calibration"] = self.uncertainty_calibration(
                raw_predictions, targets
            )
        
        # Store results
        self.results[method_name] = {
            "metrics": metrics,
            "predictions": predictions,
            "targets": targets,
            "epistemic_uncertainty": epistemic_uncertainty,
            "aleatoric_uncertainty": aleatoric_uncertainty,
            "raw_predictions": raw_predictions
        }
        
        logger.info(f"Evaluation completed for {method_name}")
        return metrics

    def expected_calibration_error(
        self,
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

    def brier_score(self, predictions: np.ndarray, targets: np.ndarray) -> float:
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

    def negative_log_likelihood(
        self,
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

    def uncertainty_calibration(
        self,
        raw_predictions: np.ndarray,
        targets: np.ndarray
    ) -> float:
        """
        Calculate uncertainty calibration score.

        Args:
            raw_predictions: Raw predictions from multiple samples
            targets: True labels

        Returns:
            Uncertainty calibration score
        """
        # Calculate prediction variance
        prediction_variance = np.var(raw_predictions, axis=0)
        
        # Calculate prediction errors
        mean_predictions = np.mean(raw_predictions, axis=0)
        predicted_labels = np.argmax(mean_predictions, axis=1)
        prediction_errors = (predicted_labels != targets).astype(float)
        
        # Calculate correlation between uncertainty and errors
        correlation = np.corrcoef(prediction_variance.max(axis=1), prediction_errors)[0, 1]
        
        return correlation if not np.isnan(correlation) else 0.0

    def reliability_diagram_data(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        n_bins: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    def create_leaderboard(self) -> Dict[str, Dict[str, float]]:
        """
        Create evaluation leaderboard.

        Returns:
            Dictionary with method names and their metrics
        """
        leaderboard = {}
        
        for method_name, result in self.results.items():
            leaderboard[method_name] = result["metrics"]
        
        return leaderboard

    def plot_reliability_diagram(
        self,
        method_name: str,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot reliability diagram for a method.

        Args:
            method_name: Name of the method to plot
            save_path: Path to save the plot
        """
        if method_name not in self.results:
            raise ValueError(f"Method {method_name} not found in results")
        
        predictions = self.results[method_name]["predictions"]
        targets = self.results[method_name]["targets"]
        
        bin_centers, accuracies, confidences, counts = self.reliability_diagram_data(
            predictions, targets
        )
        
        plt.figure(figsize=(8, 6))
        plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
        plt.plot(confidences, accuracies, 'o-', label=f'{method_name}')
        plt.xlabel('Confidence')
        plt.ylabel('Accuracy')
        plt.title(f'Reliability Diagram - {method_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

    def plot_uncertainty_distribution(
        self,
        method_name: str,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot uncertainty distribution for a method.

        Args:
            method_name: Name of the method to plot
            save_path: Path to save the plot
        """
        if method_name not in self.results:
            raise ValueError(f"Method {method_name} not found in results")
        
        epistemic_uncertainty = self.results[method_name]["epistemic_uncertainty"]
        aleatoric_uncertainty = self.results[method_name]["aleatoric_uncertainty"]
        
        plt.figure(figsize=(12, 5))
        
        # Epistemic uncertainty
        plt.subplot(1, 2, 1)
        plt.hist(epistemic_uncertainty.max(axis=1), bins=30, alpha=0.7, color='blue')
        plt.xlabel('Epistemic Uncertainty')
        plt.ylabel('Frequency')
        plt.title(f'Epistemic Uncertainty Distribution - {method_name}')
        plt.grid(True, alpha=0.3)
        
        # Aleatoric uncertainty
        if aleatoric_uncertainty is not None:
            plt.subplot(1, 2, 2)
            plt.hist(aleatoric_uncertainty, bins=30, alpha=0.7, color='red')
            plt.xlabel('Aleatoric Uncertainty')
            plt.ylabel('Frequency')
            plt.title(f'Aleatoric Uncertainty Distribution - {method_name}')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

    def plot_comparison(
        self,
        metrics_to_compare: List[str] = None,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot comparison of different methods.

        Args:
            metrics_to_compare: List of metrics to compare
            save_path: Path to save the plot
        """
        if metrics_to_compare is None:
            metrics_to_compare = ["accuracy", "ece", "brier_score", "nll"]
        
        methods = list(self.results.keys())
        n_metrics = len(metrics_to_compare)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics_to_compare):
            values = [self.results[method]["metrics"][metric] for method in methods]
            
            bars = axes[i].bar(methods, values, alpha=0.7)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Value')
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

    def generate_report(self) -> str:
        """
        Generate comprehensive evaluation report.

        Returns:
            Formatted report string
        """
        report = "=" * 80 + "\n"
        report += "UNCERTAINTY ESTIMATION EVALUATION REPORT\n"
        report += "=" * 80 + "\n\n"
        
        # Summary table
        report += "SUMMARY METRICS:\n"
        report += "-" * 40 + "\n"
        
        methods = list(self.results.keys())
        metrics = ["accuracy", "ece", "brier_score", "nll", "mean_epistemic_uncertainty"]
        
        # Header
        report += f"{'Method':<20}"
        for metric in metrics:
            report += f"{metric:<15}"
        report += "\n"
        report += "-" * (20 + 15 * len(metrics)) + "\n"
        
        # Data rows
        for method in methods:
            report += f"{method:<20}"
            for metric in metrics:
                value = self.results[method]["metrics"].get(metric, 0.0)
                report += f"{value:<15.4f}"
            report += "\n"
        
        report += "\n"
        
        # Detailed analysis
        report += "DETAILED ANALYSIS:\n"
        report += "-" * 40 + "\n"
        
        for method in methods:
            metrics_dict = self.results[method]["metrics"]
            report += f"\n{method.upper()}:\n"
            report += f"  Accuracy: {metrics_dict['accuracy']:.4f}\n"
            report += f"  Expected Calibration Error: {metrics_dict['ece']:.4f}\n"
            report += f"  Brier Score: {metrics_dict['brier_score']:.4f}\n"
            report += f"  Negative Log Likelihood: {metrics_dict['nll']:.4f}\n"
            report += f"  Mean Epistemic Uncertainty: {metrics_dict['mean_epistemic_uncertainty']:.4f}\n"
            
            if "mean_aleatoric_uncertainty" in metrics_dict:
                report += f"  Mean Aleatoric Uncertainty: {metrics_dict['mean_aleatoric_uncertainty']:.4f}\n"
        
        report += "\n" + "=" * 80 + "\n"
        
        return report
