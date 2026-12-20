# Slop

Can subtracting the weight changes learned from LinkedIn posts increase the chance that a language model proposes an original and useful solution?

Ian Maxwell proposed this experiment on 20 December 2026. It uses the task vector method of [Ilharco et al. (ICLR 2023)](https://arxiv.org/abs/2212.04089). The study is exploratory.

## Results

We fine-tuned all 134.5 million parameters of SmolLM2-135M-Instruct on 29,225 posts from 68 authors. Subtracting half the learned change from the original checkpoint increased perplexity by 15.59% on 512 held-out LinkedIn posts and 5.24% on 256 WikiText-2 passages. All 58 test authors appeared in training.

On 14 of 16 topics, the gap between the average scores of vague and specific endings narrowed. Vague endings still scored higher on all 16 after averaging over the two opening styles. Both types of ending became less likely.

The original and half-negated models each scored 0 out of 24 on the joint test of usefulness and non-obviousness. The study found no improvement in creative problem solving. Each condition produced one answer per problem. One AI evaluator scored the answers with the condition labels hidden.

![Change in loss on specific and vague continuations across the 16 topics](derived/figure1.png)

## Inspect or reproduce the analysis

Run these commands from the repository root using Python 3.12. No model download is needed to check the published results.

```sh
python -m pip install numpy==2.3.5
python check.py
python paper_analysis.py
```

The check recomputes the recorded estimates from the individual rows for both runs. The second script reconstructs the additional descriptive checks in the paper. To redraw the figure, install Matplotlib and run `python plot.py`.

| Location | Contents |
| --- | --- |
| [expanded](expanded/) | Main run, split indices, training log, losses, responses, ratings and estimates |
| [results](results/) | Earlier 512-post training pilot with separate authors |
| [derived](derived/) | Topic scores, candidate rankings, response counts and sensitivity to weighting |
| [design.txt](design.txt) | Hypothesis, evaluation criteria and changes between runs |
| [experiment.txt](experiment.txt) | Environment, full training commands, data processing, controls and analysis |
| [problems.txt](problems.txt) | 24 practical problems |
| [alternatives.txt](alternatives.txt) | Four candidate answers per problem, in the order routine, alternative, flawed and vague |
| [contrasts.txt](contrasts.txt) | Plain and promotional openings, then vague and specific endings |
| [sources.json](sources.json) | Input URLs and SHA-256 checksums |

For a blind review, download [Blind-review.html](Blind-review.html) and open it locally. Choose set B for the main experiment. Avoid opening the keys or existing ratings first. The form works offline. Instructions for scoring a completed CSV appear in [experiment.txt](experiment.txt).

## Source data and model

The training input comes from [Shreya Sajal’s LinkedIn Influencers’ Data](https://www.kaggle.com/datasets/shreyasajal/linkedin-influencers-data), version 1, 2021. The source lists the [Open Database Licence](https://opendatacommons.org/licenses/odbl/1-0/) and [Database Contents Licence](https://opendatacommons.org/licenses/dbcl/1-0/). The control uses [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext). The original checkpoint is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).

After installing the training dependencies, run `python fetch.py` and `python expanded_train.py --data-only` to reconstruct the split and evaluation tensors. In each split file the two integers are the zero-based source row and an anonymous author or article group. The full archive, source profiles, model checkpoints and trained vector are excluded from version control. Run `python expanded_train.py` to train a fresh copy and produce the vector locally.

The two experiments share input material, prompts and the same unedited answers. They cannot be treated as independent replications. The analyses are conditional on the recorded checkpoints and one sampling seed. The implementation, synthetic examples, first-pass ratings and analysis were produced using ChatGPT.
