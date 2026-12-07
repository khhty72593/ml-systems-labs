# Lab 6: Training pipelines and project proposal

## 0. Setup
- Model for Tasks 1-7: the CNN from Lab 3, trained on CPU (PyTorch). Dataset: Fashion-MNIST (55,000 training / 5,000 validation images, as in Lab 3).
- Pipeline: `lab06/src/task1_pipeline.py`, shared training code in `lab06/src/engine.py`, configuration in `lab06/config.yaml`. Task scripts: `task2_profile.py` ... `task7_resume.py`; `run_all.py` runs them in order.
- Results: `lab06/results/` (tables as `task*.txt`, plots as `task*.png`). Checkpoints: `lab06/checkpoints/<run>/` (`best.pt`, `last.pt`, `config.yaml`, `history.json`). MLflow runs: `lab06/mlruns/`.
- All studies use the same seed; each configuration was run once.
- Individual project (Task 8): recognising Naruto hand signs (13 classes) from webcam images.

## 1. YAML-driven pipeline with MLflow (Task 1)
- Training is a script driven by a single YAML config (`lab06/config.yaml`; each run also stores a copy as `checkpoints/<run>/config.yaml`).
- Each run logs parameters, per-epoch metrics and artifacts to MLflow (`lab06/mlruns/`; open with `mlflow ui --backend-store-uri lab06/mlruns`). Checkpoints (`best.pt`, `last.pt`) and `history.json` are saved per run.
- Config of the base run (`task1_cnn`): seed 42, CPU with 4 threads, CNN, batch size 128, `num_workers` 0, Adam with lr 0.001, no scheduler, 5 epochs, `weight_decay` 0, checkpoint saved every epoch.
- Command: `python src/task1_pipeline.py` (options: `--config`, `--run-name`, `--resume`, `--stop-after`). All later tasks reuse the same pipeline and change only the config values (batch size, workers, optimizer, scheduler, accumulation steps).
- The final validation accuracy of the `task1_cnn` run is 89.88%.

## 2. Profile of one epoch (Task 2)
`torch.profiler`, one epoch, CNN, batch 128, `num_workers=0`, CPU.

| Phase | Time, ms | Share, % |
|---|---|---|
| data loading | 12443 | 51.0 |
| forward | 4934 | 20.2 |
| backward | 5854 | 24.0 |
| optimizer step | 1191 | 4.9 |

**Findings**
- With `num_workers=0` half of the time (51%) is spent loading data in the main process; forward and backward together take 44%, the optimizer step only 5%.
- The profiled epoch (about 24.4 s in total) is slower than the unprofiled epoch with the same setting in Task 3 (16.8 s), so the profiler itself adds overhead; the shares are indicative, not exact.

## 3. DataLoader workers (Task 3)
CNN, batch 128, CPU.

| num_workers | loader only, s | train epoch, s | samples/s | loader / epoch, % |
|---|---|---|---|---|
| 0 | 6.6 | 16.8 | 3281 | 39 |
| 1 | 7.8 | 11.9 | 4613 | 65 |
| 2 | 3.6 | 13.1 | 4201 | 27 |
| 4 | 1.8 | 13.7 | 4017 | 14 |
| 8 | 1.6 | 13.2 | 4160 | 12 |

![DataLoader workers study](results/task3_workers.png)

**Findings**
- With 0 workers, loading alone takes 39% of the epoch. The fastest epoch is with 1 worker (11.9 s, 4613 samples/s): loading overlaps with computation.
- More workers keep reducing the loader-only time (7.8 s down to 1.6 s) but the epoch time stays at about 13 s. Loading is then much faster than the model step, so **computation (forward and backward) is the bottleneck** and extra workers do not help.
- Loader-only time with 1 worker (7.8 s) is higher than with 0 workers (6.6 s), most likely because of the cost of starting worker processes and passing batches between processes on Windows; I did not test this.
- Each setting was measured once. The differences between 1 and 2-8 workers (11.9 s vs 13.1-13.7 s) are small and may be partly noise.

## 4. Batch-size study (Task 4)
CNN, Adam, 5 epochs. Peak memory is the peak resident set size (RSS) of the process, so it includes Python and PyTorch overhead.

| Batch size | Throughput, samples/s | Peak memory, MB | Val acc (epoch 5) | Test acc |
|---|---|---|---|---|
| 32 | 2267 | 451 | 0.9028 | 0.9019 |
| 64 | 2325 | 452 | 0.9054 | 0.9000 |
| 128 | 2692 | 362 | 0.8988 | 0.8951 |
| 256 | 2303 | 368 | 0.8884 | 0.8879 |
| 512 | 2887 | 253 | 0.8786 | 0.8761 |

**Findings**
- Accuracy after 5 epochs falls as the batch size grows (0.9054 at 64 to 0.8786 at 512), while peak memory falls from about 451 MB to 253 MB. A likely reason is that with the same number of epochs and the same learning rate, a larger batch means fewer optimizer updates; I did not test this.
- Throughput does not increase steadily with batch size (2692 at 128, 2303 at 256, 2887 at 512), so differences of this size are probably measurement noise on a shared CPU. Each batch size was run once.
- Batch 64 gives the best validation accuracy here; batch 128 is a reasonable compromise between accuracy (0.8988) and speed.

## 5. Schedulers and optimizers (Task 5)
CNN, 10 epochs per run, batch 128. Adam lr=0.001; SGD lr=0.05, momentum 0.9.

| Run | Optimizer | Scheduler | Final train loss | Final val acc | Best val acc | Test acc | LR in last epoch |
|---|---|---|---|---|---|---|---|
| adam_step | Adam | StepLR | 0.2200 | 0.9082 | 0.9082 | 0.9023 | 0.00013 |
| adam_cosine | Adam | CosineAnnealingLR | 0.2140 | 0.9064 | 0.9064 | 0.9026 | 0.00002 |
| adam_plateau | Adam | ReduceLROnPlateau | 0.2108 | 0.9104 | 0.9104 | 0.9058 | 0.00100 |
| sgd_cosine | SGD + momentum | CosineAnnealingLR | 0.1560 | 0.9118 | 0.9118 | 0.9154 | 0.00122 |

![Schedulers and optimizers](results/task5_sched.png)

**Findings**
- SGD with momentum and cosine decay is best on both validation (0.9118) and test accuracy (0.9154) and has the lowest training loss (0.156). The three Adam variants are close to each other (validation 0.9064-0.9104, test 0.9023-0.9058).
- The gaps between runs are small (about 0.5 pp on validation) and each run used one seed, so only the SGD advantage on test accuracy (about 1 pp) is a visible difference; I cannot say the Adam schedulers are truly different from each other.
- The plateau scheduler never reduced the learning rate (right panel: constant 0.001), because validation accuracy kept improving within the 10 epochs, so `adam_plateau` behaved as constant-LR Adam. StepLR halves the rate every 3 epochs (1e-3 to 1.25e-4), cosine decays smoothly to about 2e-5.

## 6. Gradient accumulation (Task 6)
CNN, 5 epochs; batch 64 with accumulation 4 compared with batch 256.

| Run | Batch | Accumulation | Effective batch | Final train loss | Final val acc | Test acc |
|---|---|---|---|---|---|---|
| bs256_acc1 | 256 | 1 | 256 | 0.2943 | 0.8884 | 0.8879 |
| bs64_acc4 | 64 | 4 | 256 | 0.2943 | 0.8882 | 0.8878 |

![Gradient accumulation](results/task6_accum.png)

**Findings**
- The training loss and validation accuracy curves are almost identical: maximum |validation accuracy difference| over the epochs is 0.0016 and maximum |train loss difference| is 0.0004. Training with accumulation behaves like training with the large batch.
- Small differences are expected: the two runs see different samples in each gradient step, but each step uses the same effective batch size.

## 7. Interrupt and resume (Task 7)
CNN, 6 epochs, cosine scheduler. One uninterrupted run compared with a run interrupted after epoch 3 and resumed from `last.pt`.

| Epoch | Train loss (full) | Train loss (resumed) | Val acc (full) | Val acc (resumed) |
|---|---|---|---|---|
| 1 | 0.5346 | 0.5346 | 0.8642 | 0.8642 |
| 2 | 0.3497 | 0.3497 | 0.8772 | 0.8772 |
| 3 | 0.3034 | 0.3034 | 0.8876 | 0.8876 |
| 4 | 0.2789 | 0.2789 | 0.8922 | 0.8922 |
| 5 | 0.2614 | 0.2614 | 0.8940 | 0.8940 |
| 6 | 0.2502 | 0.2502 | 0.8976 | 0.8976 |

![Resume from checkpoint](results/task7_resume.png)

**Findings**
- The resumed curves coincide with the uninterrupted ones (maximum differences are 0.000000 for train loss and validation accuracy; test accuracy is 0.8947 in both runs), so the curves continue smoothly after the interruption.
- An exact match suggests that the model, optimizer and scheduler state (and the data order) were restored correctly; I did not inspect everything stored in the checkpoint.

## 8. Individual project proposal (Task 8)
- Proposal document: `lab06/proposal.docx` (one page: problem, dataset, success metric, deployment constraints, planned optimization, student name and ID). Commit: `be1d68e`.
- **Problem:** classify Naruto hand signs from webcam images into 13 classes: bird, boar, dog, dragon, hare, horse, monkey, ox, ram, rat, snake, tiger, zero.
- **Deployment constraints:** latency <= 50 ms and model size <= 5 MB (CPU, batch 1).
- **Planned optimization:** structured pruning (remove the least important filters, fine-tune after each step), then int8 quantization of the weights. The proposal expects quantization to bring the model under 5 MB.
- **Success metric (proposal):** test accuracy >= 90% and macro F1 >= 0.90 (13 classes including "unknown"), with at most 2 pp accuracy loss after compression. The current baseline (test accuracy 0.779, macro F1 0.732) is below this target.

![Dataset samples](results/samples.png)

### Baseline model for the project

Note: the proposal planned a pretrained MobileNetV2 as the baseline; the baseline trained so far is a smaller CNN with 2,240,525 parameters (8.78 MB).

Data preparation and splits: `lab06/src/prepare_data.py`, `lab06/data/processed/splits.csv`. Baseline training: `lab06/src/train_baseline.py`. Summary metrics in `lab06/metrics.json`.

| Model | Params | Size, MB | Latency, ms (CPU, batch 1) | Val acc | Val macro F1 | Test acc | Test macro F1 |
|---|---|---|---|---|---|---|---|
| baseline | 2,240,525 | 8.78 | 34.3 | 0.8117 | 0.7877 | 0.7209 | 0.6352 |
| baseline v2 (center crop) | 2,240,525 | 8.78 | 17.8 | 0.8519 | 0.8402 | 0.7791 | 0.7324 |

![Baseline confusion matrix](results/baseline_confusion.png)
![Baseline v2 confusion matrix](results/baseline_v2_confusion.png)

**Findings**
- Center cropping improved test accuracy from 0.721 to 0.779 and macro F1 from 0.635 to 0.732. The test set has only 86 images (counted from the confusion matrices), so one image is about 1.2 pp and the difference between the two models is a handful of images.
- In v2 the classes `monkey` (0 of 5, all predicted as `dog`) and `zero` (0 of 5, predicted as `hare` or `horse`) are never recognised, and `boar` is confused with `dog` (3 of 10). `dog`, `dragon`, `rat`, `snake` and `tiger` are classified correctly in all test images. The signs that are confused look visually similar (both hands flat and crossed), which is a plausible reason but was not tested.
- The sample images show mostly the same person and background, and `tiger` and `zero` are shot against different backgrounds. The model might partly rely on the background instead of the hand; this was not tested.
- The two latencies (34.3 ms and 17.8 ms) belong to the same architecture and size, so the difference reflects measurement conditions, not the model (see Lab 9 for why single latency numbers on a laptop are noisy).
- Against the constraints: latency 17.8 ms meets the 50 ms limit; size 8.78 MB exceeds the 5 MB limit, so the model must be compressed (pruning, distillation or quantization, see Lab 8 for the size effect of these methods on another model).

## 9. Limitations
- Each configuration in Tasks 3-7 was run once with one seed; small differences (about 1 pp accuracy, about 10% throughput) are within the noise.
- Timing was measured on a shared laptop CPU without a controlled protocol (see Lab 9), so throughput and loader times are indicative.
- The project test set is small (86 images), so the project metrics have large uncertainty.
- Explanations marked as likely or plausible were not tested.