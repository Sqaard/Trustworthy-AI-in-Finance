# E11 two-timescale volatility control

The HARCH-like state was tested with short, medium, and long innovation averages. Its best tested configuration produced squared-return autocorrelation around 0.13, below the GARCH control around 0.20 and the development target 0.278. HARCH is retained as a rejected alternative for this implementation. The next volatility model should use a properly estimated multi-component state or realized-volatility input rather than hand-selected coefficients.
