# MIND-Crypt Experimental Results (SPECK32/64)

Consolidated experimental findings for the **MIND-Crypt** reproduction and full 22-round evaluation of **SPECK32/64** (`arXiv:2405.19683`).

---

## 1. Executive Summary

| Experiment | Rounds | Dataset / Mode | Observed Accuracy Range | Key Finding |
|---|---|---|---|---|
| **DeepAnalyst (Part 1 Matrix)** | `5, 6, 21, 22` | Random-IV CBC (`25k`/cls train, `10k`/cls test) | `0.4954 – 0.5038` | Indistinguishable from random guessing across all 4 matrix settings (Tables 1–3). |
| **TransferAnalyst (Part 1 Scaling)** | `5, 6, 21, 22` | Random-IV CBC (`5k, 10k, 25k`/cls XGBoost) | `0.4922 – 0.5072` | Frozen ResNet features + XGBoost remain at chance baseline across Tables 4–6. |
| **DeepAnalyst (All Rounds)** | `1 → 22` | Random-IV CBC (`25k`/cls train, `10k`/cls test) | `0.4909 – 0.5060` | Uniform 32-bit IVs blind inputs across every round from Round 1 through Round 22. |
| **TransferAnalyst (All Rounds)** | `1 → 22` | Random-IV CBC (`10k`/cls XGBoost) | `0.4928 – 0.5072` | Consistent ~50% accuracy across all 22 rounds and adjacent `r -> r+1` transitions. |
| **Gohr Differential Sweep** | `1 → 22` | Differential Pairs `Δ=(0x0040, 0)` (random keys, 3 seeds) | **`1.0000 → 0.503`** | Same 1D-ResNet (`num_channels=4`) achieves `1.0000` (R=1), `0.8576 ± 0.0059` (R=5), `0.6479 ± 0.0087` (R=6), hitting `~0.50` at `R ≥ 7`. |
| **Sanity Check: Fixed-IV CBC** | `5` | Fixed Zero-IV CBC (`5k`/cls train, `2k`/cls test) | **`1.0000`** | Deterministic ciphertexts separate cleanly without random IVs. |

> [!NOTE]
> **Why Random-IV CBC stays at ~50% (Memorization vs. Generalization):** In single-block CBC mode with uniform random IVs, $M = P \oplus IV$ is uniformly distributed on $\{0,1\}^{32}$ for both $P_1$ and $P_2$. In our notebook diagnostic on Round 5, training accuracy climbed to **`0.6560`** (memorizing random training pairs) while unseen test accuracy stayed at **`0.4978`** — aligning with the peer-reviewed 2026 *MDPI Cryptography* follow-up findings.

---

## 2. Part 1 Results: Paper Evaluation Matrix (`R ∈ {5, 6, 21, 22}`)

Sources: [`results/exp_a_results.csv`](results/exp_a_results.csv) and [`results/exp_b_results.csv`](results/exp_b_results.csv)

### Tables 1–3: DeepAnalyst (1D-ResNet)

| Table | Scenario | Train (`R-Key`) | Eval (`R-Key`) | Accuracy | TPR | TNR | Loss |
|---|---|---|---|---|---|---|---|
| Table 1 | Same Round, Same Key | `R5-K1` | `R5-K1` | 0.4984 | 0.8404 | 0.1563 | 0.6934 |
| Table 1 | Same Round, Different Key | `R5-K1` | `R5-K2` | 0.4954 | 0.8385 | 0.1522 | 0.6935 |
| Table 1 | Same Round, Same Key | `R6-K1` | `R6-K1` | 0.5004 | 0.0831 | 0.9177 | 0.6936 |
| Table 1 | Same Round, Different Key | `R6-K1` | `R6-K2` | 0.4995 | 0.0791 | 0.9200 | 0.6939 |
| Table 1 | Same Round, Same Key | `R21-K1` | `R21-K1` | 0.4975 | 0.6422 | 0.3529 | 0.6933 |
| Table 1 | Same Round, Different Key | `R21-K1` | `R21-K2` | 0.5010 | 0.6494 | 0.3527 | 0.6932 |
| Table 1 | Same Round, Same Key | `R22-K1` | `R22-K1` | 0.4954 | 0.4934 | 0.4973 | 0.6934 |
| Table 1 | Same Round, Different Key | `R22-K1` | `R22-K2` | 0.4994 | 0.5058 | 0.4930 | 0.6934 |
| Table 2 | Different Round, Same Key | `R5-K1` | `R6-K1` | 0.4993 | 0.8442 | 0.1543 | 0.6936 |
| Table 3 | Different Round, Different Key | `R5-K1` | `R6-K2` | 0.4975 | 0.8467 | 0.1483 | 0.6934 |
| Table 2 | Different Round, Same Key | `R6-K1` | `R5-K1` | 0.4990 | 0.0815 | 0.9164 | 0.6938 |
| Table 3 | Different Round, Different Key | `R6-K1` | `R5-K2` | 0.4991 | 0.0805 | 0.9177 | 0.6936 |
| Table 2 | Different Round, Same Key | `R21-K1` | `R22-K1` | 0.5038 | 0.6470 | 0.3605 | 0.6932 |
| Table 3 | Different Round, Different Key | `R21-K1` | `R22-K2` | 0.4975 | 0.6464 | 0.3485 | 0.6935 |
| Table 2 | Different Round, Same Key | `R22-K1` | `R21-K1` | 0.4989 | 0.5009 | 0.4968 | 0.6933 |
| Table 3 | Different Round, Different Key | `R22-K1` | `R21-K2` | 0.4995 | 0.5006 | 0.4983 | 0.6932 |

### Tables 4–6: TransferAnalyst (Frozen ResNet Features + XGBoost)

| Table | Scenario | Extractor (`R-Key`) | Eval (`R-Key`) | Samples / Class | Accuracy | TPR | TNR | Fit Time (s) |
|---|---|---|---|---|---|---|---|---|
| Table 4 | Same Round, Different Key | `R5-K1` | `R5-K2` | 5,000 | 0.5004 | 0.5081 | 0.4928 | 3.37 |
| Table 4 | Same Round, Different Key | `R5-K1` | `R5-K2` | 10,000 | 0.4961 | 0.5040 | 0.4882 | 4.49 |
| Table 4 | Same Round, Different Key | `R5-K1` | `R5-K2` | 25,000 | 0.5029 | 0.4990 | 0.5068 | 6.68 |
| Table 4 | Same Round, Different Key | `R6-K1` | `R6-K2` | 5,000 | 0.5002 | 0.5055 | 0.4950 | 2.94 |
| Table 4 | Same Round, Different Key | `R6-K1` | `R6-K2` | 10,000 | 0.4968 | 0.4968 | 0.4967 | 3.94 |
| Table 4 | Same Round, Different Key | `R6-K1` | `R6-K2` | 25,000 | 0.4922 | 0.4811 | 0.5033 | 6.84 |
| Table 4 | Same Round, Different Key | `R21-K1` | `R21-K2` | 5,000 | 0.4970 | 0.4962 | 0.4979 | 3.37 |
| Table 4 | Same Round, Different Key | `R21-K1` | `R21-K2` | 10,000 | 0.4934 | 0.4935 | 0.4932 | 4.28 |
| Table 4 | Same Round, Different Key | `R21-K1` | `R21-K2` | 25,000 | 0.5002 | 0.4953 | 0.5052 | 6.90 |
| Table 4 | Same Round, Different Key | `R22-K1` | `R22-K2` | 5,000 | 0.4960 | 0.5034 | 0.4886 | 3.47 |
| Table 4 | Same Round, Different Key | `R22-K1` | `R22-K2` | 10,000 | 0.5030 | 0.5096 | 0.4965 | 4.70 |
| Table 4 | Same Round, Different Key | `R22-K1` | `R22-K2` | 25,000 | 0.5032 | 0.4970 | 0.5095 | 6.96 |
| Table 5 | Different Rounds, Same Key | `R5-K1` | `R6-K1` | 5,000 | 0.4997 | 0.5076 | 0.4918 | 3.38 |
| Table 5 | Different Rounds, Same Key | `R5-K1` | `R6-K1` | 10,000 | 0.5072 | 0.5057 | 0.5088 | 4.42 |
| Table 5 | Different Rounds, Same Key | `R5-K1` | `R6-K1` | 25,000 | 0.5020 | 0.4935 | 0.5104 | 7.25 |
| Table 5 | Different Rounds, Same Key | `R6-K1` | `R5-K1` | 5,000 | 0.4945 | 0.4967 | 0.4924 | 2.93 |
| Table 5 | Different Rounds, Same Key | `R6-K1` | `R5-K1` | 10,000 | 0.4994 | 0.5081 | 0.4906 | 3.98 |
| Table 5 | Different Rounds, Same Key | `R6-K1` | `R5-K1` | 25,000 | 0.5017 | 0.5006 | 0.5028 | 6.62 |
| Table 5 | Different Rounds, Same Key | `R21-K1` | `R22-K1` | 5,000 | 0.5010 | 0.5016 | 0.5005 | 3.02 |
| Table 5 | Different Rounds, Same Key | `R21-K1` | `R22-K1` | 10,000 | 0.5026 | 0.4929 | 0.5123 | 4.03 |
| Table 5 | Different Rounds, Same Key | `R21-K1` | `R22-K1` | 25,000 | 0.5032 | 0.4932 | 0.5132 | 6.91 |
| Table 5 | Different Rounds, Same Key | `R22-K1` | `R21-K1` | 5,000 | 0.4940 | 0.4968 | 0.4912 | 3.29 |
| Table 5 | Different Rounds, Same Key | `R22-K1` | `R21-K1` | 10,000 | 0.4999 | 0.5076 | 0.4921 | 4.42 |
| Table 5 | Different Rounds, Same Key | `R22-K1` | `R21-K1` | 25,000 | 0.4998 | 0.4926 | 0.5069 | 6.94 |
| Table 6 | Different Rounds, Different Key | `R5-K1` | `R6-K2` | 5,000 | 0.4943 | 0.4906 | 0.4979 | 3.53 |
| Table 6 | Different Rounds, Different Key | `R5-K1` | `R6-K2` | 10,000 | 0.4928 | 0.4863 | 0.4993 | 4.20 |
| Table 6 | Different Rounds, Different Key | `R5-K1` | `R6-K2` | 25,000 | 0.5010 | 0.4866 | 0.5155 | 6.27 |
| Table 6 | Different Rounds, Different Key | `R6-K1` | `R5-K2` | 5,000 | 0.4996 | 0.5114 | 0.4878 | 2.78 |
| Table 6 | Different Rounds, Different Key | `R6-K1` | `R5-K2` | 10,000 | 0.4964 | 0.5052 | 0.4876 | 4.00 |
| Table 6 | Different Rounds, Different Key | `R6-K1` | `R5-K2` | 25,000 | 0.5050 | 0.5038 | 0.5062 | 6.43 |
| Table 6 | Different Rounds, Different Key | `R21-K1` | `R22-K2` | 5,000 | 0.4989 | 0.5052 | 0.4926 | 3.43 |
| Table 6 | Different Rounds, Different Key | `R21-K1` | `R22-K2` | 10,000 | 0.5032 | 0.4993 | 0.5071 | 3.71 |
| Table 6 | Different Rounds, Different Key | `R21-K1` | `R22-K2` | 25,000 | 0.5014 | 0.4891 | 0.5137 | 5.95 |
| Table 6 | Different Rounds, Different Key | `R22-K1` | `R21-K2` | 5,000 | 0.4944 | 0.5029 | 0.4858 | 3.27 |
| Table 6 | Different Rounds, Different Key | `R22-K1` | `R21-K2` | 10,000 | 0.4994 | 0.4980 | 0.5008 | 4.17 |
| Table 6 | Different Rounds, Different Key | `R22-K1` | `R21-K2` | 25,000 | 0.4968 | 0.4984 | 0.4951 | 6.51 |

---

## 3. Full Round 1 → 22 Master Sweep

Sources: [`results/exp_a_r1_22.csv`](results/exp_a_r1_22.csv), [`results/exp_b_r1_22.csv`](results/exp_b_r1_22.csv), and [`results/exp_c_gohr_r1_22.csv`](results/exp_c_gohr_r1_22.csv). The Gohr column below is the original single-seed (42) run; the 3-seed means are summarised in §3.1.

| Round | DeepAnalyst CBC (`K1`) | DeepAnalyst CBC (`K2`) | TransferAnalyst CBC (`K1→K2`, 10k/cls) | Gohr Differential (`Δ=0x0040`) Acc | Gohr TPR | Gohr TNR | Gohr ROC-AUC |
|---|---|---|---|---|---|---|---|
| **1** | 0.5060 | 0.4961 | 0.4999 | **1.0000** | 1.0000 | 1.0000 | **1.0000** |
| **2** | 0.5008 | 0.4990 | 0.5070 | **0.9994** | 1.0000 | 0.9988 | **1.0000** |
| **3** | 0.5040 | 0.5028 | 0.4971 | **0.9962** | 0.9986 | 0.9938 | **0.9999** |
| **4** | 0.5028 | 0.5021 | 0.5013 | **0.9487** | 0.9192 | 0.9782 | **0.9855** |
| **5** | 0.4984 | 0.4954 | 0.4961 | **0.8589** | 0.8000 | 0.9178 | **0.9152** |
| **6** | 0.5004 | 0.4995 | 0.4968 | **0.6617** | 0.5440 | 0.7794 | **0.7021** |
| **7** | 0.4983 | 0.4998 | 0.4961 | 0.5028 | 0.7920 | 0.2136 | 0.5058 |
| **8** | 0.5013 | 0.4985 | 0.5053 | 0.5094 | 0.3014 | 0.7174 | 0.5117 |
| **9** | 0.5058 | 0.5027 | 0.4970 | 0.5009 | 0.6082 | 0.3936 | 0.4990 |
| **10** | 0.4985 | 0.4990 | 0.5061 | 0.5004 | 0.6616 | 0.3392 | 0.4983 |
| **11** | 0.4946 | 0.4944 | 0.4997 | 0.4979 | 0.9386 | 0.0572 | 0.5002 |
| **12** | 0.4945 | 0.4997 | 0.4970 | 0.4958 | 0.4294 | 0.5622 | 0.4971 |
| **13** | 0.4970 | 0.5003 | 0.4983 | 0.4909 | 0.6164 | 0.3654 | 0.4901 |
| **14** | 0.5007 | 0.4987 | 0.5030 | 0.5001 | 0.4750 | 0.5252 | 0.5001 |
| **15** | 0.5000 | 0.5019 | 0.5027 | 0.4985 | 0.7306 | 0.2664 | 0.4960 |
| **16** | 0.5010 | 0.4999 | 0.4969 | 0.5001 | 0.0010 | 0.9992 | 0.5014 |
| **17** | 0.5001 | 0.5011 | 0.4989 | 0.4976 | 0.0096 | 0.9856 | 0.4983 |
| **18** | 0.5006 | 0.5000 | 0.5052 | 0.5021 | 0.7580 | 0.2462 | 0.5013 |
| **19** | 0.4950 | 0.5014 | 0.4960 | 0.4953 | 0.2148 | 0.7758 | 0.4917 |
| **20** | 0.5010 | 0.4990 | 0.5017 | 0.5006 | 0.9168 | 0.0844 | 0.4977 |
| **21** | 0.4975 | 0.5010 | 0.4934 | 0.4997 | 0.1664 | 0.8330 | 0.5016 |
| **22** | 0.4954 | 0.4994 | 0.5030 | 0.5016 | 0.0882 | 0.9150 | 0.4952 |

### Adjacent Cross-Round Transitions (`R -> R+1` across Rounds 1 → 21)

- **DeepAnalyst Table 2 (`K1`, `21` transitions):** Accuracy range `0.4909 – 0.5038`
- **DeepAnalyst Table 3 (`K1 -> K2`, `21` transitions):** Accuracy range `0.4970 – 0.5038`
- **TransferAnalyst Table 5 (`K1`, `21` transitions @ 10k/cls):** Accuracy range `0.4934 – 0.5072`
- **TransferAnalyst Table 6 (`K1 -> K2`, `21` transitions @ 10k/cls):** Accuracy range `0.4928 – 0.5045`

### 3.1 Three-Seed Summaries (mean ± std, seeds 1/2/3)

Sources: `results/exp_c_gohr_r1_22_seeds.csv`, `results/exp_a_iv_r1_22_seeds.csv`, `results/exp_b_iv_r1_22_seeds.csv`.

| Setting | R1 | R2 | R3 | R4 | R5 | R6 | R7 |
|---|---|---|---|---|---|---|---|
| Gohr differential (50k pairs, depth 1) | 1.000 ± 0.000 | 0.9999 ± 0.0001 | 0.9979 ± 0.0005 | 0.9527 ± 0.0049 | 0.8576 ± 0.0059 | 0.6479 ± 0.0087 | 0.5027 ± 0.0043 |
| DeepAnalyst, `IV ‖ C`, K1→K1 | 1.000 ± 0.000 | 0.4971 ± 0.0008 | — | — | — | — | — |
| TransferAnalyst, R1→R2 (`IV ‖ C`) | — | **0.5331 ± 0.0128** (K1), **0.5987 ± 0.0385** (K2) | 0.4970 / 0.4993 | — | — | — | — |

The round-1 → round-2 transfer result is the clearest positive evidence for MIND-Crypt's TransferAnalyst idea in the realistic `IV ‖ C` setting; all other rounds remain at chance.

---

## 4. Notebook Ablations & Test Verification

Source: [`notebooks/mind_crypt_analysis.ipynb`](notebooks/mind_crypt_analysis.ipynb)

| Sanity / Diagnostic Check | Setup | Train Acc | Test Acc | TPR | TNR | Loss |
|---|---|---|---|---|---|---|
| **Random-IV CBC (Overfitting Demo)** | `R=5`, `15k`/cls train, 8 epochs | `0.6560` | `0.4978` | — | — | — |
| **Fixed-IV CBC (`iv_mode=fixed`)** | `R=5`, `5k`/cls train, 3 epochs | — | **`1.0000`** | `1.0000` | `1.0000` | `0.0294` |
| **Gohr 5-Round Differential** | `R=5`, `100k` train, 12 epochs | — | **`0.8683`** | `0.8175` | `0.9190` | `0.3239` |

- **Cipher Correctness:** Official NSA SPECK32/64 test vector `(0x6574, 0x694c) -> (0xa868, 0x42f2)` verified.
- **Automated Test Suite:** `python -m unittest discover -s tests -p "test_*.py" -v` — **33 / 33 tests passed**.

---

## 5. Full Paper-Profile Run (290k/class)

Command:
```bash
python run_all.py --profile paper --tune --tune-n-iter 2 --tune-cap-per-class 5000 \
    --tune-max-estimators 150 --results-tag paper --force-data --force-retrain
```

Sources: `results/exp_a_paper.{csv,json}`, `results/exp_b_paper.{csv,json}`, and `results/exp_b_paper_tuning.{csv,json}`.

**Appendix-D tuning scope.** A single representative `R5-K1 -> R5-K2` `RandomizedSearchCV` was run on 5k/class (10k train samples, 4k test), 2 candidates, 3-fold CV; the selected parameters were reused across all 36 TransferAnalyst configurations. The search reached CV accuracy `0.5090`; selected `max_depth=7`, `learning_rate=0.291`, `subsample=0.933`, `colsample_bytree=0.687`, `reg_lambda=0.0017`, and `n_estimators` was capped at 150 for runtime. Per-config tuning with 3-fold CV would require >1,000 fits and was not run.

DeepAnalyst (Tables 1–3, 100k/class test) stays at chance: accuracy range `0.4981 – 0.5023`. TransferAnalyst (Tables 4–6, 100k/class test, 5k/10k/100k/200k/290k train per class) also remains at chance in every configuration: accuracy range `0.4980 – 0.5030` across all 60 rows. This confirms that increasing the ciphertext-only budget to the paper's largest sample size does not create an advantage: with a uniform random IV, both classes induce identical ciphertext distributions.
