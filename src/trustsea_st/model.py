from __future__ import annotations

from .models.core import TrustSEACore


class TrustSEAST(TrustSEACore):
    """TrustSEA-ST model.

    This class names the submitted method while reusing the audited core
    implementation of spatial encoding, evidence residual correction, and
    biological-prior gene prediction.
    """
