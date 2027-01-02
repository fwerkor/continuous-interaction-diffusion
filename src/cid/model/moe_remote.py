"""Load vendored upstream LLaDA-MoE classes in their own package namespace."""


def load_moe_remote_code():
    from .configuration_lladamoe import LLaDAConfig
    from .modeling_lladamoe import LLaDAMoEModelLM

    return LLaDAConfig, LLaDAMoEModelLM
