from scipy.stats import ttest_1samp
import numpy as np

# Example: validation accuracies from 5 runs
val_accs = np.array([0.93, 0.94, 0.92, 0.93, 0.92])

# Hypothesis test: is mean accuracy > 0.5?
t_stat, p_value = ttest_1samp(val_accs, 0.5)

print(f"T-statistic = {t_stat:.3f}, p-value = {p_value:.5f}")
if p_value < 0.05:
    print("Reject H0 → Model performs significantly better than random.")
else:
    print("Fail to reject H0 → No significant improvement over random.")

