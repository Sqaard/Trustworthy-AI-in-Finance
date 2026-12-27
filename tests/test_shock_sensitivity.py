from financial_xai.validation import shock_sensitivity_curve


def test_shock_sensitivity_curve_is_monotone_on_average():
    result = shock_sensitivity_curve(amplitudes=(0.0, 0.009, 0.021), replicates=50)
    values = [row["detection_probability"] for row in result]
    assert values[0] <= values[-1]
