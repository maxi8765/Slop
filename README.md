# Reverse weighting and innovation

This repository implements an exploratory study of whether subtracting learned patterns of LinkedIn or academic writing changes the novelty, substance and utility of model responses. The manuscript, human ratings, generated answers and private answer key are excluded from the repository.

The [previous implementation](https://github.com/maxi8765/Slop/tree/fb5f0566a03478aaa657facf18be59b4c6601571) used full-parameter training. The revised study uses QLoRA. Previous results and ratings must remain separate. The repeated binary entropy experiment is omitted.

## Study design

One Qwen2.5-7B-Instruct checkpoint supplies the base weights. Each source is used to fit its own low-rank adapter. The update in each selected projection is Δ = B × A, with unit scaling. Positive α and β are magnitudes subtracted from the base, so setting either to 1 gives a signed coefficient of −1.

| Condition | Change relative to the same base | Answers |
|---|---|---:|
| Original | None | 30 |
| LinkedIn | −αΔL | 30 |
| Academic | −βΔA | 30 |
| Combined | −αΔL − βΔA | 30 |
| Random | Random low-rank change matched to the combined edit | 30 |

The primary run uses α = β = 1. Each condition starts with the original projection weights. Concatenating factors along the rank dimension implements the sum without cross terms. A single random direction cannot match several unequal norms. The combined edit is the reference because it tests both sources together. The separate reversals have different magnitudes and no individual magnitude-matched random controls.

The random matrices have the same factor shapes as the combined update, including twice the individual rank. Both factors use independent Gaussian draws. Seed 719 fixes the direction. The software matches the Euclidean norm of the flattened weight changes across all edited layers using the full matrix products, including overlap between sources. It records the intended and realised norms and rejects relative discrepancies above 0.0001 after merging. A single random direction gives limited evidence about the effects of arbitrary perturbations.

## Experimental inputs

| Source | Training documents | Training tokens | Held-out documents | Held-out tokens |
|---|---:|---:|---:|---:|
| LinkedIn | 9,078 | 1,000,046 | 255 | 32,142 |
| Academic | 2,582 | 1,000,046 | 83 | 32,142 |

The original archives below remain intact. The program checks each file and reconstitutes these smaller samples using the pinned Qwen tokeniser. Each whole document contributes one end-of-text separator. Training and evaluation use the pre-existing disjoint document pools. Authors may overlap. There is no merit filter.

A uniform draw of 10,000 posts from the training archive would average about 712,000 tokens. To reach one million within the post-count range, the program samples without replacement with probability proportional to token count at each draw. Longer posts are therefore overrepresented. It reshuffles the selected posts for training. The academic sample is shuffled and the final whole documents are selected to match the LinkedIn token total exactly. Training uses seed 73 and evaluation uses seed 74.

Only the post body is modelled. LinkedIn dates rely on the 2021 source release. The academic sample uses pre-2022 records. The original full-text extracts also included discussions and conclusions. The [section boundaries](slop/sections.json) were reconstructed against all 885 original full-text records in the two splits. Only the first two blocks, treated as title and abstract, and recognised introduction text are eligible. Records from the abstract collection use the supplied title and abstract. Inline equalities such as (p = 0.01) are cut and the rest of the paper is kept. The nine training records with raw LaTeX, integral or sum signs, or flattened tables are dropped. Section detection, language classification, metadata and formula removal are heuristic. No manual check certifies every record.

[Sample checksums](slop/sample.json) cover the ordered token streams as little-endian signed 64-bit integers. The check command writes document IDs, counts and hashes to data/sample-ids.json. The training archive audit includes the same information.

## Setup and local checks

Use Python 3.12. Install the appropriate PyTorch 2.8.0 build for your hardware before installing the pinned dependencies. A CPU test can use the following commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python -m slop fetch
python -m slop check
python -m slop smoke --batch-size 5
```

The smoke test runs the entire comparison and review workflow with a random miniature network, 65 tokens per stream and a two-token answer limit. These outputs have no research value. A separate unit test exercises actual NF4 layers on a tiny model. Other tests use simulated judges and check both answer orders. Unit tests do not call commercial APIs.

## GPU run

The target environment is one RunPod Secure Cloud RTX 4090 with 24 GB VRAM. Actual cost and peak memory require measurement. The scripts do not create, rent or stop a Pod. Check the current rental rate and configure an independent automatic stop before starting a paid run. Use a CUDA environment with the pinned packages, local scratch space for the model cache and a persistent destination for results. The model download is about 15 GB, so allow at least 40 GB of free container disk. Run the script inside tmux so a dropped terminal does not stop it.

The pinned bitsandbytes has no build for every CUDA version, so a virtual environment is safer than the packages in a Pod image.

```bash
python3 -m venv /root/venv
source /root/venv/bin/activate
python -m pip install -r requirements.txt
bash run_study.sh /workspace/slop-qlora
```

The script verifies the data, saves each adapter in a separate archive with the training log and verifies the persisted copy before proceeding. The two archives named LinkedIn.zip and Academic.zip inside the results directory contain adapters. The files of the same names at the repository root are source datasets. Keep the results directory separate from the checkout.

The primary evaluation produces main.zip. Verify the three archives, stop the GPU and perform the review and judging elsewhere. Only review.html should go to the human reviewer. The rest of main.zip includes the key and identified responses.

For a secondary run from the same code revision and saved adapter archives, use a fresh label. This example includes the optional WikiText-103 and held-out source checks.

```bash
LABEL=half ALPHA=0.5 BETA=0.5 WIKI=1 bash run_study.sh /workspace/slop-qlora
```

To enable those checks on the primary run use WIKI=1 from the outset. Higher perplexity indicates worse prediction on that text. There is no automatic threshold. Any changes to the coefficients after viewing results should be reported as exploratory. Regenerating answers still requires inference.

For an unattended run, use [pod.sh](pod.sh) as the Pod start command with a volume mounted at /workspace. It runs the grid below, logs to /workspace/run.log and stops the Pod when finished or after six hours. Set the Pod's own automatic stop as a backup.

### Using the fine-tuned models elsewhere

The script also saves each adapter as LinkedIn-peft.zip and Academic-peft.zip, in the standard PEFT layout. Loading one on the pinned Qwen model gives the fine-tuned version, which has learned the style rather than had it subtracted. Unzip it and use:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    revision="a09a35458c702b33eeacc393d103063234e8bc28",
    dtype="auto",
)
model = PeftModel.from_pretrained(base, "LinkedIn-peft")
```

Call model.merge_and_unload() followed by save_pretrained() for a standalone copy of about 15 GB. PEFT is not needed for the study itself.

### Alpha and beta grid

The two adapters are trained once and reused at every reversal strength. This stores answers for every combination of the listed values and scores nothing.

```bash
GRID="0.2 0.5 0.8 1" BATCH=10 WIKI=1 LABEL=grid bash run_study.sh /workspace/slop-qlora
```

Four values give 41 conditions of 30 answers, 1,230 in all: the unmodified control, four LinkedIn-only, four academic-only, sixteen combined edits and a random control matched to each combined edit. Every condition uses the same batch size. Each finished condition is written straight to /workspace/slop-qlora/grid, and rerunning the same command resumes from the next one.

To score a stored point later, build its blinded review on any machine. This needs no GPU. Then follow the blinded evaluation steps below with the same --out.

```bash
python -m slop assemble --sweep grid --alpha 0.5 --beta 0.8 --out runs/a05-b08
```

Choosing which points to score after viewing answers or perplexity makes that comparison exploratory.

For individual stages on a local filesystem use the following commands.

```bash
python -m slop fetch
python -m slop train --rank 16
python -m slop evaluate --alpha 1 --beta 1 --out runs/main
python -m slop evaluate --alpha 0.2 --beta 0.8 --out runs/alternative
```

Training freezes a double-quantised 4-bit NF4 base and uses BF16 computation with FP32 adapter parameters in the query and value projections of every layer. Both adapters use rank 16 by default, one epoch, AdamW with learning rate 0.0002, no weight decay, gradient clipping at 1 and eight windows of 512 next-token targets per update. Each source has 1,000,045 targets and 245 updates. Rank 32 is available using RANK=32 with a new destination or --rank 32 with fresh adapter directories.

Evaluation loads the original checkpoint once in BF16 and uses FP32 query and value projections in every condition, including the control. Merging uses these original weights without additional 4-bit rounding. The same greedy decoding settings apply to every condition. The default is one prompt at a time with a 2,048-token safety limit. Use LIMIT or --max-new-tokens to change the limit for all conditions before the run, up to 8,192 tokens. The review and limits.json flag truncation.

## Blinded evaluation

The [25 recursive questions](slop/questions.json) use the same [study context](slop/context.txt). The [five additional problems](slop/transfer.json) use only their own wording. Each question receives five answers and supplies four comparisons against the same control. The 100 core pairs and 20 transfer pairs are reported separately. Shared control answers can become recognisable and comparisons within a question are dependent.

Open review.html in a browser. For each criterion select A, B or Draw. Ignore length and polish. The review tracks progress in local browser storage when available. Download ratings.json after all 120 pairs. Use an extracted main.zip in runs/main or supply --out for a different path.

```bash
python -m slop score --out runs/main --ratings ratings.json
```

The external judges are optional to run and required for the full three-rater analysis. The following command previews the number of requests without transmitting data. Set CLAUDE_ID and GPT_ID to the desired OpenRouter model IDs from the anthropic/claude- and openai/gpt- families.

```bash
python -m slop judge --out runs/main --models "$CLAUDE_ID" "$GPT_ID"
```

Adding --send with OPENROUTER_API_KEY in the environment transmits the rubric, question, applicable context and both responses to OpenRouter for each judgement. This may incur charges. There are 480 requests, two orders for each pair for each of two models. The key and human ratings stay local. Valid replies are saved individually. Rerunning the same command resumes from cached judgements. An incomplete response or invalid ballot stops the process for inspection.

For each criterion a response wins only when chosen in both positions. An inconsistent vote or a tie in either order counts as a draw. Use the following command to combine all ratings.

```bash
python -m slop score --out runs/main --ratings ratings.json --with-judges
```

The resulting scores.json contains counts by condition, criterion and domain, individual decisions, pairwise agreement and the questions on which raters differed. The three criteria are novelty, substance and utility. The protocol uses one generated answer per question per condition. It cannot establish that a change is necessary for innovation.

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

To reproduce the section boundaries from the downloaded extracts after the archive rebuild, run `python rebuild/sections.py`.
