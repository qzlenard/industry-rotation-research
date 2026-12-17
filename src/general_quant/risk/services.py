"""Exception shared by the public covariance service."""


class RiskContractError(ValueError):
    """Raised when a risk input cannot be interpreted without guessing."""
