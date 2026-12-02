# EvalForge

Run an offline BM25 retrieval evaluation and check the result against a quality threshold.

## Why it matters

A retrieval change can move a relevant document out of the results a model sees.
EvalForge lets you test that change on labeled questions before introducing a model or paying for inference.
The bundled demo runs entirely on your machine after installation.

## Quickstart

From a fresh clone, use Bash, Python 3.10 or later, and Make:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
make demo
```

The target runs the installed demo, generates a JSON report in a temporary directory, and validates it.
A nonzero exit status signals a failed command or quality gate.
Each invocation uses a fresh directory so you can run it again.

## Example output

The following lines are an excerpt from the bundled demo and validator:

```text
k=3: BM25 lexical evidence hit rate=1.000; Unicode-minus-ASCII paired recall delta=+0.800
EvalForge offline quickstart: PASS
EvalForge offline lexical artifact: VALID
```

Hit rate measures whether a labeled relevant document appears within the retrieval cutoff.
The paired delta compares two tokenizers on the separate tokenizer fixture.
Neither score measures the quality of a generated answer.

## How the demo works

```mermaid
flowchart LR
    A[Labeled questions and documents] --> B[BM25 retrieval]
    B --> C[Ranked documents]
    C --> D[Retrieval metrics]
    E[Paired tokenizer fixture] --> F[Tokenizer comparison]
    F --> G[Demo report]
    D --> G
    G --> H[Validate schema and hit-rate floor]
```

The report includes hashes for the input corpus and questions.
These let you check that two reports used the same inputs.
The validator checks the report and applies the configured floor to the bundled retrieval result.

## Keep a report

To inspect the evidence yourself, run these commands in the activated environment:

```bash
evalforge-demo --json --output evaluation.json
evalforge-validate evaluation.json --min-hit-rate 0.50
```

Choose a new destination if the output file already exists.
The threshold in this example is a demonstration setting.
Select an operating threshold using evidence from the application you intend to evaluate.

## Try your own data

The repository includes a small customer-support corpus and its labeled questions.
Use those files as examples of the expected schema.
Start by checking the dataset:

```bash
evalforge-dataset-audit --corpus examples/customer_support_corpus.json --questions examples/customer_support_questions.json --strict
```

Then run the gate and render a readable summary:

```bash
evalforge-custom-gate --corpus examples/customer_support_corpus.json --questions examples/customer_support_questions.json --k 3 --min-hit-rate 0.50 --output gate-evidence.json
evalforge-custom-summary gate-evidence.json --output gate-summary.md
```

A gate on a single dataset checks the quality floor for that dataset.
For a baseline-versus-candidate comparison on BEIR-format data, see [the BEIR guide](docs/BEIR_IMPORT.md).

## Tests

Install the test and optional provider dependencies in the same virtual environment:

```bash
python -m pip install -r requirements.txt
python -m pytest tests/ -q
```

The offline quickstart requires no API credentials.
The repository also has separate runners for provider-backed generation, grading, and agent evaluation.
Historical provider results and their limitations are documented in [the historical results](docs/HISTORICAL_RESULTS.md).

## SciFact

A separate GitHub Actions workflow acquires and checks the public dataset before running retrieval benchmarks.
Its artifacts belong to their specific workflow run, dataset, and revision.
See [the workflow guide](docs/REAL_SCIFACT_WORKFLOW.md) to reproduce that evaluation.

## Limitations

- The bundled fixtures are small and hand-authored.
- Lexical retrieval can miss relevant passages that use different vocabulary.
- A good retrieval score does not establish factual accuracy or safety downstream.
- The default demo evaluates retrieval; external model quality and latency require separate measurements.

## Roadmap

- Make paired baseline and candidate reports easier to review in pull requests.
- Document how to choose a regression budget on representative labeled queries.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.
The license is in [LICENSE](LICENSE).
