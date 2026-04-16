# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

# module imports
from mliv.neuralnet.experiment import experiment
import torch
import numpy as np
import itertools
import warnings
warnings.simplefilter('ignore')

# import from our files


def main():
    device = 'cpu'
    print("Using device", device)
    VERBOSE = False

    tau_fns = ["abs"]  # , "sin", "2dpoly", "rand_pw", "3dpoly"]
    iv_strengths = [0.3,0.5]
    estimators = ["AGMM", "KernelLayerMMDGMM"]
    dgps = ["z_image", "xz_image"]  # , "z_image", "z_image_confounder"]
    num_datas = [1000]

    settings = list(itertools.product(
        tau_fns, iv_strengths, dgps, num_datas, estimators))
    result_dict = {}
    monte_carlo = 5  # number of monte carlo runs to perform

    for (tau_fn, iv_strength, dgp, num_data, est) in settings:
        print("------ Setting ------")
        print(tau_fn)
        print("iv_strength", iv_strength)
        print("dgp", dgp)
        print("estimator", est)
        results = []
        for run in range(monte_carlo):
            print("Run", run+1)
            result = experiment(dgp, iv_strength, tau_fn,
                                num_data, est, device, VERBOSE)
            results.append(list(result))

        np_results = np.array(results)
        result_dict[(tau_fn, iv_strength, dgp, num_data, est)
                    ] = np_results.mean(axis=0)
        print("----- Results -----")
        print("Average MSE", np_results.mean(axis=0)[5])
        print("Standard deviation MSE", np_results.std(axis=0)[5])

        import os
        import pandas as pd

        os.makedirs("results", exist_ok=True)

        avg_mse = np_results.mean(axis=0)[5]
        std_mse = np_results.std(axis=0)[5]

        # Raw results
        df = pd.DataFrame({
            'tau_fn': [tau_fn] * monte_carlo,
            'iv_strength': [iv_strength] * monte_carlo,
            'dgp': [dgp] * monte_carlo,
            'num_data': [num_data] * monte_carlo,
            'estimator': [est] * monte_carlo,
            'mse': np_results[:, 5]
        })
        df.to_csv(f"results/{tau_fn}_{iv_strength}_{dgp}_{num_data}_{est}.csv", index=False)
        # Summary results
        summary_df = pd.DataFrame({
            'tau_fn': [tau_fn],
            'iv_strength': [iv_strength],
            'dgp': [dgp],
            'num_data': [num_data],
            'estimator': [est],
            'avg_mse': [avg_mse],
            'std_mse': [std_mse]
        })
        summary_df.to_csv(f"results/{tau_fn}_{iv_strength}_{dgp}_{num_data}_{est}_summary.csv", index=False)


if __name__ == '__main__':
    main()
