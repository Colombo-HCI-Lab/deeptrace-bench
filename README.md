# deeptrace-bench

How well do deepfake detectors work on South Asian faces and voices? We test published models without retraining and compare their scores across datasets, languages, generators and demographic groups where labels are available. We start with existing datasets and plan to evaluate submissions collected through [deeptrace](https://github.com/Colombo-HCI-Lab/deeptrace).

[Read the findings](https://colombo-hci-lab.github.io/deeptrace-bench/results/#findings) · [Compare speech detectors](https://colombo-hci-lab.github.io/deeptrace-bench/results/#grid-speech) · [Compare face and audio-visual detectors](https://colombo-hci-lab.github.io/deeptrace-bench/results/#grid-faces) · [Follow the timeline](https://colombo-hci-lab.github.io/deeptrace-bench/)

## Reading a result

Start with one test set and compare detectors down its column. Select a score to see its uncertainty, sample size and warnings. AUC describes how well a detector ranks clips. To see how many fakes it catches under a false-alarm limit, look at the detection rate at 5% FPR. The [evaluation rules](https://colombo-hci-lab.github.io/deeptrace-bench/evaluation/#metrics) explain how we choose the threshold.

Follow the link in the score details to the published summary. The [results guide](results/README.md) explains the group tables in the same folder. Check the [limits of the comparison](https://colombo-hci-lab.github.io/deeptrace-bench/results/#read-this-first) before citing a score.

## Docs

The [benchmark site](https://colombo-hci-lab.github.io/deeptrace-bench/) is built from [these Markdown files](docs/src/content/docs).

| To | Read |
| --- | --- |
| understand the pipeline and the terms | [How it works](https://colombo-hci-lab.github.io/deeptrace-bench/method/) |
| install it and run the smoke test | [Getting started](https://colombo-hci-lab.github.io/deeptrace-bench/getting_started/) |
| check a model or a dataset | [Models](https://colombo-hci-lab.github.io/deeptrace-bench/model-catalog/), [Datasets](https://colombo-hci-lab.github.io/deeptrace-bench/dataset-catalog/) |
| see how a number is made | [Evaluation](https://colombo-hci-lab.github.io/deeptrace-bench/evaluation/) |
| run on a GPU | [Where to run](https://colombo-hci-lab.github.io/deeptrace-bench/spark/) |
| add a model or a dataset | [Adding a model](https://colombo-hci-lab.github.io/deeptrace-bench/adding_a_model/), [Adding a dataset](https://colombo-hci-lab.github.io/deeptrace-bench/adding_a_dataset/) |

## Data stays out of git

Datasets, weights, manifests and per-item scores live under `DTB_ROOT`, never in the repo, and the pre-commit hook enforces it ([Data policy](https://colombo-hci-lab.github.io/deeptrace-bench/data_policy/)).

## Licence

Not yet chosen. The repo has been public since 2026-10-05, so GitHub Pages can serve the site. Upstream detector code keeps its own licence and is never copied in unless it is MIT.
