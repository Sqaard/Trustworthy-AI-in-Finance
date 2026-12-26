# E9 boundary sensitivity

On a controlled drawdown path, shifting the recovered interval by one observation gives IoU 0.938 and representation (L_2) errors between 0.00089 and 0.00284 depending on direction. A three-observation shift reduces IoU to 0.824 and increases representation error. The true boundary has IoU 1 and zero representation error.

This confirms that interval uncertainty can create a material explanation error even when the attribution adapter is exact for the recovered representation. The experiment is controlled and does not establish how accurately the market detector recovers real event boundaries.
