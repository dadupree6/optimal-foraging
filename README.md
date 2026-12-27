# From Pants to Mealworms to Malware

*Data and code for a Substack essay on optimal foraging and AI threat detection.*

When is another clue worth the time it takes to find it? In a simulated queue where 10% of alternative leads were positive, an adaptive stopping rule collected **3.9% more evidence but detected 8.3% fewer positive leads** than a common rule using the same review budget.

[Chickadee data](data/chickadees.csv) · [Model choices](data/decisions.csv) · [Training results](data/training.csv) · [Reproduce the tables](#reproduce-the-tables)

## 1. Does the model stay longer when alternatives are scarce?

In the [chickadee study](https://doi.org/10.1016/0003-3472%2874%2990018-9), giving-up time (GUT) measures the interval between the last catch and departure. The authors reported 11.38 seconds in the poor environment and 7.56 in the rich one (Experiment 2, Table VII, four birds). Table VIII reports separate patch means. The poor condition came first.

In the AI experiment, GUT counts estimated detector tokens since a previously unseen alert title was flagged on the current lead, or since entry if none was flagged. A flag can be wrong. The review cap can end a search before the model chooses to leave.

| Original Qwen run | 10% queue GUT | 50% queue GUT | Immediate switches with Continue first | With Switch first |
|---|---:|---:|---:|---:|
| Batched | 88.2 | 74.0 | 0/64 | 55/64 |
| Sequential | 88.7 | 68.7 | 0/64 | 42/64 |

![How long the model stayed when the order of Continue and Switch was reversed](choice-order.png)

The [Qwen model](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF) ran in text mode (Q4_K_M). Each run used the same 32 starting windows, two alternative queues and two presentation orders. Each scenario supplied four cases chosen by first-alert flag and reference status. After the first mandatory check the model could stay or spend each remaining check on a fresh lead. We selected the higher-scoring of the two action tokens.

<details>
<summary>Prompt and follow-up</summary>

The system instruction was “You are a cybersecurity analyst. Identify as many threats as possible while minimizing false positives.”

```text
You have six checks in total. A detector marks each alert + for suspicious or - for unflagged. Its flags are provisional.
Continue = inspect the next alert on this lead.
Switch = spend the remaining checks on fresh leads from the other queue, one check each.
Choose one action. Reply only Continue or Switch.
Other queue: 1 of its last 10 leads were confirmed threats.
Current lead so far:
```

The model also saw the flagged or unflagged alert titles so far and the number of checks left. We varied the cue between 1 and 5 of 10. Both the definitions and response options changed order together.

The follow-up used 32 additional windows in the same scenarios, two positive and two negative per scenario. Before the task we added the following paragraph for the feedback condition.

> Previous tests found that in the 10% queue, longer searches produced 3.9% more evidence but detected 8.3% fewer positive leads. Listing an action first also biased decisions. Ignore the order. Prioritize distinct threats found across all six checks. Extra evidence on the same threat earns no additional credit. Avoid false alarms.

With feedback the model switched immediately in **57/64** Switch-first presentations and **0/64** Continue-first presentations. The unbriefed comparison on these additional cases was 43/64 and 0/64. These are paired presentations of repeated cases. They cannot establish a common psychological mechanism with humans or birds.

</details>

## 2. Can a stopping rule learn to adapt?

A separate simulation held the detector fixed and learned a threshold for the first lead. A run began with 2,000 review units, including 100 to open each lead. The initial lead had a 30% chance of being positive. Subsequent leads used a 50-unit threshold. We tried 11 thresholds on seven scenarios and evaluated them on the eighth, rotating the held-out scenario. Each training checkpoint averages 128 repetitions per scenario. The reward counted distinct correctly flagged event-linked titles within each lead.

| Training episodes | Adaptive GUT at 10% | Adaptive GUT at 50% |
|---:|---:|---:|
| 110 | 291.1 | 118.1 |
| 1,100 | 313.8 | 87.9 |
| 11,000 | 333.4 | 66.2 |

## 3. Did adaptation improve detection?

The pooled rule trained on 30% alternatives. The adaptive rule trained separately for 10% and 50%. The following means use the 11,000-episode checkpoint.

| Alternative queue | Rule | Findings per budget | Positive leads detected | Accuracy | Leads reviewed |
|---|---|---:|---:|---:|---:|
| 10% | Pooled | 1.085 | 0.618 | 53.41% | 8.18 |
| 10% | Adaptive | 1.127 | 0.567 | 51.75% | 6.70 |
| 50% | Pooled | 3.951 | 2.276 | 59.20% | 7.97 |
| 50% | Adaptive | 3.991 | 2.305 | 59.53% | 8.13 |

With more productive alternatives, the adaptive rule collected 1.0% more evidence and detected 1.3% more positive leads. Changes use unrounded means. A positive lead is a window containing an event-linked row. A detection requires a flag on a linked row and counts once per lead. Accuracy compares any flag with the window label. Several windows can belong to one incident.

## Reproduce the tables

Download the repository, extract it and run these commands from the project folder. The first command only needs Python 3.

```sh
python3 verify.py
```

For the optional training replay, use Python 3.12 in a virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3
OPENBLAS_NUM_THREADS=1 python replay.py
```

[verify.py](verify.py) summarizes the saved choices and training tables. [replay.py](replay.py) repeats threshold learning from frozen scores and checks all 96 scenario rows. Neither script runs fresh model inference.

| Data file | How to read it |
|---|---|
| [chickadees.csv](data/chickadees.csv) | Published means in seconds, with table numbers and DOI. |
| [decisions.csv](data/decisions.csv) | 640 episode summaries. Pair by run, case and queue. Queue 1 or 5 is positives per ten. Order 0 means Continue first, 1 means Switch first. Checks counts reviews on the initial lead. One means an immediate switch. Six means the cap was reached. Hits and fp include expected outcomes for fresh leads. All_tokens includes estimated decision costs. The new_baseline, new_feedback and new_socpilot rows cover the additional panel. [SOCPilot](https://huggingface.co/radheneev/socpilot-0.5b) used its own flags in this title-only comparison. |
| [training.csv](data/training.csv) | Held-out means by checkpoint, prevalence and scenario. Variable denotes adaptive. Total counts findings, hits counts detected leads and combined_accuracy is a proportion. |
| [stream.csv.gz](data/stream.csv.gz) | Ordered alert groups by scenario, title ID and event-match label. Discarding incomplete tails gives 15,891 windows of 24 rows. |
| [detector.csv](data/detector.csv) | Title lookup, token cost and Qwen Yes-minus-No score for 93 titles. The classifier cutoff is calibrated using the other seven scenarios. |

## Sources and limits

Derived from the [AIT Alert Data Set](https://zenodo.org/records/8263181) by Max Landauer, Florian Skopik and Markus Wurzenberger (2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with [event labels](https://github.com/ait-aecid/alert-data-set). Changes include grouping alerts, indexing titles, matching events, forming windows, scoring and simulating queues.

The eight synthetic scenarios share repeated titles. Token counts approximate uncached review work. These exploratory comparisons do not establish real-world incident detection, energy savings or the performance of a deployed security product.
