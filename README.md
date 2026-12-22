# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages

Programming for AI and ML — USJ ESIB, Master in AI

Jason Bader  ·  Imad El Murr

A short Lebanese message is classified into one of five labels:
**Arabic script, Arabizi, French, English or Mixed.**
Our contribution is **splice augmentation**: building synthetic Mixed messages by joining
fragments of single-language messages, evaluated on writers the model has never seen.

## Results (leave-writers-out cross-validation, 28 writers, mean of 3 seeds)

Gain in Mixed F1 from splicing (points; our hypothesis holds at +5):

| Real Mixed messages per training fold | Char-CNN | Naive Bayes |
| --- | --- | --- |
| 15 | +42.7 | +29.8 |
| 30 | +33.7 | +15.4 |
| 60 | +11.6 | +7.7 |
| All (~107) | +3.0 | +4.1 |

Best model: Naive Bayes with splicing, macro F1 0.90 (Char-CNN 0.87, script rules 0.68, majority 0.10).
Full tables: `results/summary.md`. Figure: `results/learning_curve.png`.

## Project structure

```
arabizi_project/
  arabizi/
    data.py        cleaning, Message, Tokenizer, MessageDataset, pad_collate, WriterSplitter
    augment.py     Augmentation (abstract) and SpliceAugmentation
    models.py      Model (abstract), MajorityModel, ScriptRuleModel, NaiveBayesModel, CharCNN, CNNModel
    trainer.py     Trainer: DataLoader, training loop, validation every epoch, best checkpoint
    evaluator.py   Evaluator: confusion matrix and F1 with tensor operations
    experiment.py  Experiment: cross-validation by writer, splicing, seeds, seam test
    summary.py     Summary: result tables and learning curve
    cli.py         command-line options
  data/
    messages.csv   578 messages from 28 volunteers, labeled by content
  demo/
    server.py      FastAPI server loading both saved CNNs with torch.load
    index.html     web page
  results/         outputs (tables, figure, saved models)
  main.py          entry point
  requirements.txt
```

## Installation

Python 3.10 or newer.

```
python -m venv venv
venv\Scripts\activate            # Windows (Mac/Linux: source venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Running the experiment

Full experiment (all models, all Mixed sizes, with and without splicing, 3 seeds) and the two demo models.
About 25 to 40 minutes on a laptop CPU:

```
python main.py --demo-models
```

Faster runs:

```
python main.py --models naive_bayes                                   # a few seconds
python main.py --models naive_bayes --writer-cap 35 --output results/writer_cap_35   # robustness check
python main.py --models char_cnn --mixed-sizes 15 all --seeds 0       # one CNN setting
```

Options: `--models`, `--mixed-sizes` (numbers or `all`), `--seeds`, `--folds`, `--epochs`,
`--writer-cap`, `--output`, `--demo-models`.

Outputs in `results/`:
- `results.csv`: one row per model, Mixed size, splicing setting and seed
- `summary.md`: Mixed F1, splicing gains, per-class F1 and seam test tables
- `learning_curve.png`: Mixed F1 against the number of real Mixed messages
- `demo_cnn_no_splice.pt`, `demo_cnn_splice.pt`: the two demo models

## Running the demo

The two demo models are already in `results/`, so the demo runs right after installation:
```
uvicorn demo.server:app --port 8000
```

Then open http://localhost:8000 and type a message. Both CNNs were trained with only 15 real Mixed
messages; the second one also saw spliced messages. Try "ana bl traffic, j'arrive dans 10 min".

## Tests

```
pytest
```

12 unit tests: data loading, padding shapes, writer-disjoint folds, splicing, F1 by hand,
the models and the demo checkpoints.

See `DATASHEET.md` for how the data was collected, labelled and cleaned, and its limits.

## Method in brief

- **Data:** volunteers wrote everyday messages through an online form, each with a requested language.
  Every message was relabeled by its actual content (89 did not match the request).
- **Evaluation:** 5-fold cross-validation by writer, so every message is predicted by a model that
  never saw its writer. A set check guarantees no writer is in two splits.
- **Splicing:** a fragment of an Arabizi message joined with a fragment of an English or French one,
  built only from training writers.
- **Models:** majority class, script rules, Naive Bayes on character 1–4-grams (written from scratch),
  and a character CNN in PyTorch (embedding, convolutions of widths 3/4/5, masked max-pooling).
- **Seam test:** two messages of the same language spliced together, to check whether a model
  learned the join itself rather than the change of language.

## Data and licence

Messages were collected with the consent of every volunteer; no names or contacts are stored, and
writers are identified only by anonymous ids (vol_01 to vol_28). The dataset is released under
CC BY 4.0 for the contributors who agreed.
