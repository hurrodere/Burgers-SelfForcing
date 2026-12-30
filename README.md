# Burgers-SelfForcing
This is a small autoregressive Transformer on simulated 1D viscous Burgers data, comparing teacher forcing and self-forcing. 

# Main question
Does self-forcing reduce long-rollout error compared to teacher forcing?

# Hypothesis
(Written before the comparison runs): SF has lower relative L2 error than TF at later rollout steps, and TF may be slightly better at step 1.

# Data

1000 trajectories with a 800/100/100 train/validation/test split.

# Model
The two previous frames go through a patch Conv1d (patch size 16) and a 3-layer Transformer, and an MLP head outputs the next frame.

# Training
## Teacher forcing
- 8 seeds
- 10 Epochs 
- Window: K = 1

## Self forcing
- 8 seeds 
- 10 Epochs
- Window: K = 5


# Results
![Relative L2 error vs rollout step](results/error_vs_step.png)

Evaluation: The model is rolled out for 99 steps from the true frames 0 and 1, using each run's best-validation checkpoint.

Test set: Relative L2 error at the given rollout step, mean and std over 8 seeds. Mean is the average over all 99 steps.

| | Step 1 | Step 10 | Step 50 | Step 99 | Mean |
|---|---|---|---|---|---|
| TF mean | 0.009 | 0.097 | 0.441 | 0.800 | 0.429 |
| TF std | 0.001 | 0.015 | 0.052 | 0.127 | 0.052 |
| SF mean | 0.052 | 0.095 | 0.320 | 0.697 | 0.337 |
| SF std | 0.016 | 0.027 | 0.124 | 0.328 | 0.138 |

Summary: 

- Step 1: TF is lower in 8 of 8 seeds (0.009 vs 0.052).
- Step 10: no difference (SF is lower in 3 of 8 seeds).
- Step 50: SF is lower in 8 of 8 seeds (0.320 vs 0.441, permutation p = 0.012). This step was not chosen in advance.
- Step 99: SF mean is lower (0.697 vs 0.800), but SF is lower in only 4 of 8 seeds (p = 0.42) and its spread is 2.6 times larger.

Overall, the step 1 prediction held true (see hypothesis). SF was lower in the middle of the rollout, but at step 99, the difference is within seed noise at 8 seeds. SF results varied much more between seeds than TF results: seeds 2 and 7 reached about 0.2 at step 99, while the 6 others ranged from 0.67 to 1.09, about the same range as TF (0.65 to 0.98). 


# How to recreate
1. Create environment:
    ```
    conda create -n burgers python=3.12
    conda activate burgers
    pip install -r requirements.txt
    ```
2. Generate the data: 
    ```
    python generate_data.py
    ```
3. Log in to Weights & Biases (one time): 
    ```
    wandb login
    ```
4. Train all 16 runs (TF and SF, seeds 0 to 7):
    - This takes about 8 hours in total on a laptop CPU (TF about 12 minutes per run, SF about 48 minutes per run)
    ```
    for mode in tf sf; do for seed in 0 1 2 3 4 5 6 7; do python run_trainer.py $mode $seed; done; done
    ```
5. Evaluate:
    ```
    python evaluate_test.py
    ```
6. Analyze: 
    ```
    python analyze_results.py
    ```


# Limitations 
One dataset, 8 seeds, a constant learning rate, only K=5 for SF, and step 50 wasn't chosen in advance.

# Files 


- `borgerModel.py`: 
    Model architecture and forward pass: Conv1d (patch size 16), 3 layer transformer, MLP head, and it predicts the next frame from the previous two.
- `trainer.py`:
    Training loop (teacher forcing or self-forcing), the rollout, the per-step relative L2 evaluation, W&B logging and checkpoint saving.
- `generate_data.py`:
    Simulates 1000 trajectories of 1D viscous Burgers (nu = 0.01, periodic on [0, 1)) with a pseudo-spectral solver and RK4 time stepping, starting from random smooth initial conditions, and saves them to data/burgers_nu0.01.npz. Written with Claude's help.
- `dataset.py`:
    Loads Burgers data, splits by trajectory, and normalizes with training statistics, builds the windowed dataset of input and target frames.
- `run_trainer.py`:
    Trains one run from the command line. Example: python run_trainer.py sf 3.
- `evaluate_test.py`:
    Loads the best checkpoint of every run and saves each run's 99-step test error to results/.
- `analyze_results.py`: 
    Loads those saved errors, prints the summary numbers and saves the error-versus-step plot.
- `view_trajectories.py`:
    Saves example trajectories from the dataset as PNG images. Written with Claude's help.