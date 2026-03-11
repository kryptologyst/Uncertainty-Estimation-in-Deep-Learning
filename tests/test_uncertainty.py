"""
Tests for uncertainty estimation methods.
"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.methods.uncertainty import (
    MonteCarloDropout,
    DeepEnsemble,
    TemperatureScaling,
    UncertaintyMetrics
)
from src.models.networks import DropoutNet, EnsembleNet


class TestMonteCarloDropout:
    """Test Monte Carlo Dropout implementation."""

    def test_initialization(self):
        """Test MC Dropout initialization."""
        estimator = MonteCarloDropout(n_samples=50, dropout_rate=0.3)
        assert estimator.n_samples == 50
        assert estimator.dropout_rate == 0.3

    def test_uncertainty_estimation(self):
        """Test uncertainty estimation."""
        # Create dummy data
        X = torch.randn(10, 4)
        y = torch.randint(0, 3, (10,))
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=5)
        
        # Create model
        model = DropoutNet(input_dim=4, output_dim=3, dropout_rate=0.2)
        device = torch.device("cpu")
        
        # Estimate uncertainty
        estimator = MonteCarloDropout(n_samples=10)
        results = estimator.estimate_uncertainty(model, dataloader, device)
        
        # Check results structure
        assert "predictions" in results
        assert "epistemic_uncertainty" in results
        assert "aleatoric_uncertainty" in results
        assert "targets" in results
        
        # Check shapes
        assert results["predictions"].shape == (10, 3)
        assert results["epistemic_uncertainty"].shape == (10, 3)
        assert results["aleatoric_uncertainty"].shape == (10,)
        assert results["targets"].shape == (10,)


class TestDeepEnsemble:
    """Test Deep Ensemble implementation."""

    def test_initialization(self):
        """Test Deep Ensemble initialization."""
        models = [EnsembleNet(input_dim=4, output_dim=3) for _ in range(3)]
        estimator = DeepEnsemble(models)
        assert len(estimator.models) == 3

    def test_uncertainty_estimation(self):
        """Test uncertainty estimation."""
        # Create dummy data
        X = torch.randn(10, 4)
        y = torch.randint(0, 3, (10,))
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=5)
        
        # Create ensemble
        models = [EnsembleNet(input_dim=4, output_dim=3) for _ in range(3)]
        device = torch.device("cpu")
        
        # Estimate uncertainty
        estimator = DeepEnsemble(models)
        results = estimator.estimate_uncertainty(None, dataloader, device)
        
        # Check results structure
        assert "predictions" in results
        assert "epistemic_uncertainty" in results
        assert "aleatoric_uncertainty" in results
        assert "targets" in results
        
        # Check shapes
        assert results["predictions"].shape == (10, 3)
        assert results["epistemic_uncertainty"].shape == (10, 3)
        assert results["aleatoric_uncertainty"].shape == (10,)
        assert results["targets"].shape == (10,)


class TestTemperatureScaling:
    """Test Temperature Scaling implementation."""

    def test_initialization(self):
        """Test Temperature Scaling initialization."""
        estimator = TemperatureScaling(temperature=2.0)
        assert estimator.temperature.item() == 2.0

    def test_calibration(self):
        """Test temperature calibration."""
        # Create dummy data
        X = torch.randn(20, 4)
        y = torch.randint(0, 3, (20,))
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=10)
        
        # Create model
        model = EnsembleNet(input_dim=4, output_dim=3)
        device = torch.device("cpu")
        
        # Calibrate temperature
        estimator = TemperatureScaling()
        estimator.calibrate(model, dataloader, device)
        
        # Check that temperature was updated
        assert estimator.temperature.item() != 1.0

    def test_uncertainty_estimation(self):
        """Test uncertainty estimation."""
        # Create dummy data
        X = torch.randn(10, 4)
        y = torch.randint(0, 3, (10,))
        dataset = TensorDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=5)
        
        # Create model
        model = EnsembleNet(input_dim=4, output_dim=3)
        device = torch.device("cpu")
        
        # Estimate uncertainty
        estimator = TemperatureScaling()
        results = estimator.estimate_uncertainty(model, dataloader, device)
        
        # Check results structure
        assert "predictions" in results
        assert "epistemic_uncertainty" in results
        assert "aleatoric_uncertainty" in results
        assert "targets" in results
        
        # Check shapes
        assert results["predictions"].shape == (10, 3)
        assert results["epistemic_uncertainty"].shape == (10, 1)
        assert results["aleatoric_uncertainty"].shape == (10,)
        assert results["targets"].shape == (10,)


class TestUncertaintyMetrics:
    """Test uncertainty evaluation metrics."""

    def test_expected_calibration_error(self):
        """Test ECE calculation."""
        # Perfect calibration
        predictions = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        targets = np.array([0, 1, 2])
        
        ece = UncertaintyMetrics.expected_calibration_error(predictions, targets)
        assert ece >= 0  # ECE should be non-negative

    def test_brier_score(self):
        """Test Brier score calculation."""
        predictions = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        targets = np.array([0, 1, 2])
        
        brier = UncertaintyMetrics.brier_score(predictions, targets)
        assert brier >= 0  # Brier score should be non-negative

    def test_negative_log_likelihood(self):
        """Test NLL calculation."""
        predictions = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        targets = np.array([0, 1, 2])
        
        nll = UncertaintyMetrics.negative_log_likelihood(predictions, targets)
        assert nll >= 0  # NLL should be non-negative

    def test_reliability_diagram_data(self):
        """Test reliability diagram data generation."""
        predictions = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        targets = np.array([0, 1, 2])
        
        bin_centers, accuracies, confidences, counts = UncertaintyMetrics.reliability_diagram_data(
            predictions, targets
        )
        
        assert len(bin_centers) == 10
        assert len(accuracies) == 10
        assert len(confidences) == 10
        assert len(counts) == 10


if __name__ == "__main__":
    pytest.main([__file__])
