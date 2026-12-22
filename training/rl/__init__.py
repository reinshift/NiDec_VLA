"""NiDec extensions for FluxVLA's RLinf integration."""


def register():
    """Register the upstream model, the three-view processor and the Isaac task."""
    from fluxvla.engines.runners.rlinf.registry import register as register_flux
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS

    from . import adapter, policy
    from .environment import ToteEnv

    register_flux()
    REGISTER_ISAACLAB_ENVS["NiDec-Tote-v0"] = ToteEnv
