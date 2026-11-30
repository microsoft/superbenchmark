# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Module of the Pytorch SimpleNet model."""

import torch

from superbench.common.utils import logger
from superbench.benchmarks import BenchmarkRegistry
from superbench.benchmarks.model_benchmarks.pytorch_cnn import PytorchCNN


class SimpleNet(torch.nn.Module):
    """Small CNN with two convolution and three fully-connected layers for 3x32x32 images (e.g. CIFAR-10).

    It is the network from the PyTorch CIFAR-10 tutorial, commonly used as a lightweight DDP smoke test.
    """
    image_size = 32

    def __init__(self, num_classes):
        """Constructor.

        Args:
            num_classes (int): Number of output classes.
        """
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 6, 5)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.conv2 = torch.nn.Conv2d(6, 16, 5)
        self.fc1 = torch.nn.Linear(16 * 5 * 5, 120)
        self.fc2 = torch.nn.Linear(120, 84)
        self.fc3 = torch.nn.Linear(84, num_classes)

    def forward(self, x):
        """Forward propagation function.

        Args:
            x (torch.Tensor): Input images, shape (batch_size, 3, 32, 32).

        Return:
            torch.Tensor: Logits, shape (batch_size, num_classes).
        """
        x = self.pool(torch.nn.functional.relu(self.conv1(x)))
        x = self.pool(torch.nn.functional.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = torch.nn.functional.relu(self.fc1(x))
        x = torch.nn.functional.relu(self.fc2(x))
        return self.fc3(x)


class PytorchSimpleNet(PytorchCNN):
    """The SimpleNet benchmark class, trained on synthetic 3x32x32 images."""
    def _create_model(self, precision):
        """Construct the model for benchmarking.

        Args:
            precision (Precision): precision of model and input data, such as float32, float16.
        """
        if self._args.image_size != SimpleNet.image_size:
            logger.error(
                'SimpleNet only supports image size {} - model: {}, image size: {}.'.format(
                    SimpleNet.image_size, self._name, self._args.image_size
                )
            )
            return False

        try:
            self._model = SimpleNet(self._args.num_classes)
            self._model = self._model.to(dtype=getattr(torch, precision.value))
            if self._gpu_available:
                self._model = self._model.cuda()
        except BaseException as e:
            logger.error(
                'Create model with specified precision failed - model: {}, precision: {}, message: {}.'.format(
                    self._name, precision, str(e)
                )
            )
            return False

        self._target = self._create_target(self._args.num_classes)

        return True


# Register SimpleNet benchmark.
BenchmarkRegistry.register_benchmark(
    'pytorch-simplenet', PytorchSimpleNet, parameters='--model_type simplenet --image_size 32 --num_classes 10'
)
