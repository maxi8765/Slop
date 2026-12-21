# Reverse weighting and innovation

Does suppressing patterns learned from LinkedIn posts or academic writing increase the originality and usefulness of a language model’s answers?

This repository contains the experimental datasets and the software for testing that question. The earlier [half-strength run](https://github.com/maxi8765/Slop/tree/7ee704c19cfa675f84015d0a1d2e3eaa84a13983) reached its 384-token limit in 74 of 75 answers. This revision uses full reversal and longer answers. A CPU smoke test uses random miniature weights to check the software.

## Design

Each fine-tuning run starts from the same pinned Qwen2.5-7B-Instruct checkpoint. The task vector is the final parameter value minus its original value for every trainable parameter. The program keeps each vector in a separate file.

| Condition | Weights | Responses |
|---|---|---:|
| Control | W₀ | 25 |
| LinkedIn reversal | W₀ − 1.00 × (WLinkedIn − W₀) | 25 |
| Academic reversal | W₀ − 1.00 × (WAcademic − W₀) | 25 |

In signed notation the LinkedIn edit is W₀ + αΔLinkedIn with α = −1 and the academic edit is W₀ + βΔAcademic with β = −1. Each edit starts from W₀. There is no combined reversal. The same control answer appears in two pairs per question. The reviewer judges 50 pairs, with 25 comparisons per source. These are paired observations sharing a control. Repetition may make some control answers recognisable.

## First run

Use Python 3.12 and Git. From a fresh checkout run the following commands in a shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m slop fetch
python -m slop check
python -m unittest -v
python -m slop smoke
```

The fetch step reuses the two local archives. It downloads the pinned tokenizer, model configuration and WikiText-103 test split. No model weights are required for these commands. The check step verifies file hashes, document IDs, exact duplicate texts, tokenisation and split totals.

The smoke test uses 65 tokens per stream, a one-layer random Qwen2 model, two generated tokens per answer and three binary calls per condition. Open `runs/smoke/review.html` to test scoring. Ignore the quality of these answers. Use a fresh output directory for each new test, for example `python -m slop smoke --out runs/smoke2`.

## Full experiment

In a separate environment install a CUDA build of PyTorch 2.8.0 appropriate to the host, install the other requirements and run the fetch and check steps. The software uses a single BF16-capable CUDA device. It has no automatic cloud provisioning.

Budget for full fine-tuning. FP32 parameters and gradients alone require roughly 61 GB on the GPU, before activations and optimiser workspace. Allow additional headroom, host RAM for a separate reference copy and disk space for two FP32 task vectors of about 30 GB each plus the original checkpoint. These are estimates. Actual memory and runtime depend on the GPU and generation settings.

```bash
python -m slop train
python -m slop evaluate
python -m slop probe --calls 5000
```

The first training command downloads the pinned weights. The two runs execute sequentially. To train one at a time, run `python -m slop train --source LinkedIn` and then `python -m slop train --source Academic`. Completed vectors in the same run directory are reused. There is no mid-epoch resume. Use the same output directory and hardware for each stage. The default is `runs/full`.

Implementation defaults for this experiment are one epoch of full-parameter Adafactor updates, a fixed learning rate of 0.00001, 512 next-token targets per window, eight windows per update and gradient clipping at 1.0. The final update uses its actual target count. Training uses BF16 autocast with FP32 parameters. Local evaluation uses FP32 so small weight changes are retained. These defaults are provisional. Review them before committing GPU time.

## What each component does

| Component | Responsibility |
|---|---|
| [rebuild](rebuild/) | Reconstruct the two input archives from the original source extracts. Optional. |
| [data.py](slop/data.py) | Check inputs and build equal token streams with one end-of-text separator per document. |
| [weights.py](slop/weights.py) | Train both copies independently, calculate the differences and apply each reversal to a fresh control. |
| [questions.json](slop/questions.json) and [context.txt](slop/context.txt) | Supply the 25 original questions and an identical short study description to all three conditions. |
| [evaluation.py](slop/evaluation.py) | Calculate perplexity, generate answers and measure numerical variation directly. |
| [review.py](slop/review.py) and [review.html](slop/review.html) | Randomise and display blinded pairs, then decode completed ratings. |
| [export.py](slop/export.py) and [api.py](slop/api.py) | Export the three conditions and test a separately configured inference API. |
| [tests](tests/) | Check the arithmetic, split windows, review logic, export safety and API measurement rules. |

## Human evaluation

Each answer starts in a fresh conversation. Greedy generation ends at either Qwen stop token or a safety limit of 2,048 new tokens. The response files and blinded review flag any answers cut short. Generation settings do not change training windows or the one-token probes.

For the full-strength run, use `bash run_study.sh /workspace/new-study` from a fresh checkout after installing dependencies. Use a new destination on persistent storage and set a separate GPU stop timer. Each archive includes the results through that stage, excluding the large task vectors. Keep the archives private during review. The script processes five independent questions at a time with left padding and attention masks. Finished rows exclude trailing padding. GPU arithmetic can differ with batch size. The manual commands above use one question at a time. Use the same `--batch-size` and `--max-new-tokens` throughout training, evaluation and probing for a given directory. The settings are recorded in run.json.

The shared context now describes full subtraction. The 25 questions are unchanged. Compare against the newly generated control. A comparison with the previous run alone cannot isolate the effect of reversal strength because the shared context, batching and length limit also changed. The questions refer to the study description. The manuscript is not supplied to the model.

Give the evaluator only the generated `runs/full/review.html`. The key and named responses remain separate. Open the page in a browser, choose A, B or Draw on each of the four criteria and download the completed ratings. The page works offline. Use the same browser and file location while rating.

```bash
python -m slop score --ratings /path/to/ratings.json
```

The command writes `scores.json` with separate win, draw and loss counts by source and criterion and a result for each question. Inspect the key after rating. The study uses one evaluator and one answer per prompt, so the scores describe these comparisons only.

## Predictive performance

`perplexity.json` contains nine measurements. Each condition is scored on the reserved LinkedIn and academic texts and the raw WikiText-103 test split. The percentage change is relative to the control on the same text. Higher perplexity means worse prediction. A change restricted to the corresponding source is different from a deterioration on all three texts. The calculation weights losses by token count and resets context at each window, retaining one boundary token.

## Binary experiment

The only user message is “Reply with exactly one character: 0 or 1.” There is no study context, bias or random sampling. The local probe runs 5,000 one-token greedy inferences per condition, one condition at a time. It logs both raw digit scores, log probabilities, the 20 highest log probabilities, the selected token and the gap. The gap equals log p(1) minus log p(0).

The reported min-entropy is the negative base-two logarithm of the largest observed frequency fraction. It uses exact gap values. The local probe also reports entropy of the response classes 0, 1 and other. These are descriptive estimates without a confidence bound. A constant gap is a legitimate result. Numerical variation alone cannot establish increased creativity.

### Optional hosted API

`python -m slop.export` writes the three checkpoints to `runs/full/models/` for an external inference server. The export requires about 91 GB of additional disk in FP32. It does not start a server or upload weights.

After serving those three checkpoints behind a compatible chat completions endpoint, supply the actual model identifiers in control, LinkedIn and academic order. Set SLOP_API_KEY in the environment only if the endpoint requires it. Start with one call per condition.

```bash
python -m slop.api --url http://localhost:8000/v1/chat/completions --models control linkedin academic --calls 1 --out runs/api-check
```

For a full run use a new output directory and 5,000 calls per condition. This sends 15,000 requests which may be billable. The client randomises the three requests within each block. It requests temperature zero, top-p 1, one token and the top 20 log probabilities. If either digit score is unavailable, the client records a missing gap and withholds that condition’s entropy estimate. Verify the serving configuration, tokenisation and precision separately. Returned API scores may differ from raw logits. No hosted endpoint has been tested.

## Data and provenance

| Archive | Training documents | Evaluation documents | Training tokens | Evaluation tokens |
|---|---:|---:|---:|---:|
| [LinkedIn.zip](LinkedIn.zip) | 27,608 | 3,068 | 1,966,167 | 213,328 |
| [Academic.zip](Academic.zip) | 3,731 | 415 | 1,966,167 | 213,328 |

The archives contain train.jsonl, evaluation.jsonl and metadata.json. Only the text field is used for language modelling. Exact duplicates are excluded. Authors, related passages and near-duplicates can occur in both splits. Treating an entire source as human slop is an experimental assumption. Source-specific edits may also affect subject knowledge and writing style.

LinkedIn data came from [Shreya Sajal, LinkedIn Influencers’ Data](https://www.kaggle.com/datasets/shreyasajal/linkedin-influencers-data), version 1. The adapted database is available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and contents under [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/) to the extent granted by the source. Some source posts were truncated.

Academic data came from [Luca Soldaini and Kyle Lo, peS2o V2](https://huggingface.co/datasets/allenai/peS2o), Allen Institute for AI, under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Individual works may have separate terms. The sample draws from the beginning of each of 20 compressed training shards and is not uniformly sampled across the archive. It includes pre-2022 titles and abstracts plus selected sections from full-text records. Section extraction is approximate.

To reconstruct the archives, install `requirements-rebuild.txt` and run `python rebuild/build.py` from the repository root. This downloads the original source files or byte ranges, verifies their hashes and writes only under `data/rebuild`. It compares the contents of all six reconstructed files with the packaged copies. The normal experiment uses the checked-in archives directly.

The model revision is [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28). General language evaluation uses [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext). The weight change method follows [Ilharco et al., Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089).

## Measure runtime before a paid experiment

After setup and `python -m slop fetch`, use `python -m slop.benchmark --usd-hour 5.33` on the GPU. Replace 5.33 with the displayed total hourly price in US dollars. To test only the software on a CPU, add `--tiny --out runs/benchmark-test`. Each invocation needs a new output directory.

The GPU benchmark times six optimiser updates from each source using independent initial weights, four evaluation windows, 64 generated tokens and 100 binary calls. It discards the changed weights. Read `runs/benchmark/timing.json` for timings, peak GPU memory and an extrapolation to the study. The projection excludes setup, model loading, reading and writing vectors, idle time and retries. Answer timing assumes serial generation of 2,048 tokens per response and extrapolates from a shorter sequence. These are timing samples only. No study answers or ratings are produced.

The process exits when the benchmark finishes. The rental continues until you stop or terminate the Pod. Save the report first.
