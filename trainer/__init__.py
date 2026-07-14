"""Training, adaptation, and evaluation pipelines."""

from trainer.meta_train import MetaTrainer
from trainer.adapt import TaskAdaptor
from trainer.evaluate import Evaluator

__all__ = ["MetaTrainer", "TaskAdaptor", "Evaluator"]
