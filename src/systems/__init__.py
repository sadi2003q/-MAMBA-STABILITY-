"""
True systems used to make the training data.

make_system(cfg) picks one by the name in the config:

    system:
      name: vanderpol      # or four_tank

Example
-------
    from src.systems import make_system
    system = make_system(cfg)
    print(system.n_x, system.n_u)      # 2 1 for Van der Pol, 4 2 for the four-tank process
"""

from src.systems.four_tank import FourTank
from src.systems.vanderpol import VanDerPol

# Every known system, by its name in the config
SYSTEMS = {
    "vanderpol": VanDerPol,
    "four_tank": FourTank,
}


def system_class(cfg):
    """
    The class of the system named in the config (Van der Pol when no name is given).

    Parameters
    ----------
    cfg : dict
        The full experiment config.

    Returns
    -------
    class   (VanDerPol or FourTank)
    """
    # Step 1: the name in the config ("vanderpol" if missing)
    system_settings = cfg.get("system", {})
    name = system_settings.get("name", "vanderpol")

    # Step 2: look it up
    if name not in SYSTEMS:
        known = ", ".join(SYSTEMS)
        raise ValueError(f"Unknown system '{name}'. Known systems: {known}.")

    return SYSTEMS[name]


def make_system(cfg):
    """
    Build the true system named in the config.

    Parameters
    ----------
    cfg : dict
        The full experiment config.

    Returns
    -------
    VanDerPol or FourTank
    """
    chosen_class = system_class(cfg)
    system = chosen_class.from_config(cfg)
    return system
