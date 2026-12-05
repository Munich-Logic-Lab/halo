"""Registers the `minecraft` environment with Halo's registry; the training and eval wrappers import this first."""

from halo.environments.registry import register_environment
from halo_env.minecraft_environment import build_minecraft_environment

register_environment("minecraft", build_minecraft_environment)
