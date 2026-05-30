from experiments import (
    run_experiment_1,
    run_experiment_2,
    run_experiment_3,
    run_experiment_4,
    run_experiment_5,
    run_experiment_6
)

print("=========================================================")
print("  Micciancio-Walter Discrete Gaussian Sampler Test Suite ")
print("=========================================================")

# Sequentially execute standard experiments
run_experiment_1()
run_experiment_2()
run_experiment_3()
run_experiment_4()
run_experiment_5()
run_experiment_6()

print("\nAll simulations completed. Check the 'report_results' directory for generated plots.")