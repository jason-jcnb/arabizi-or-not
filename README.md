# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages

Programming for AI and ML, USJ ESIB, Master in AI

Jason Bader and Imad El Murr

This project reads one short Lebanese message and gives it one of five labels:
**Arabic script, Arabizi, French, English or Mixed.**
Our twist is **splice augmentation**. We build extra Mixed training messages by joining pieces of
single-language ones, then test on writers the model has never seen.

![Demo: the CNN without splicing answers French, the one with splicing answers Mixed](demo/screenshot.png)

*The demo's web interface was made with the help of an AI tool. The models and predictions it shows come from our own code and training.*

## Results

5-fold cross-validation by writer, 28 writers, mean of 3 seeds. Our goal was a gain of at least
5 points of Mixed F1 from splicing.

| Real Mixed messages per training fold | Char-CNN gain | Naive Bayes gain |
| --- | --- | --- |
| 15 | +42.7 | +29.8 |
| 30 | +33.7 | +15.4 |
| 60 | +11.6 | +7.7 |
| All (about 107) | +3.0 | +4.1 |

Splicing passes the goal when real Mixed messages are scarce, and misses it when all of them are used.

The best model is Naive Bayes with splicing (macro F1 0.90), ahead of the char-CNN with splicing (0.87),
the script rules (0.68) and the majority class (0.10).
All tables are in `results/summary.md` and the figure is `results/learning_curve.png`.

## Installation

Python 3.10 or newer. Everything runs on a laptop CPU.

```
python -m venv venv
venv\Scripts\activate            # Windows (Mac/Linux: source venv/bin/activate)
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Running the experiment

The full experiment, plus the two demo models, takes about 25 to 40 minutes on a laptop:

```
python main.py --demo-models
```

Shorter runs. Give them their own `--output` folder, otherwise they replace the full results:

```
python main.py --models naive_bayes --output results/nb_only                         # a few seconds
python main.py --models naive_bayes --writer-cap 35 --output results/writer_cap_35   # robustness check
python main.py --models char_cnn --mixed-sizes 15 all --seeds 0 --output results/cnn_quick
```

Other options: `--folds`, `--epochs` and `--data`.

Each run writes:
- `results.csv`: one row per model, Mixed size, splicing setting and seed
- `summary.md`: Mixed F1, splicing gains, per-class F1 and the seam test
- `learning_curve.png`: Mixed F1 against the number of real Mixed messages

`--demo-models` also saves `demo_cnn_no_splice.pt` and `demo_cnn_splice.pt`.

## Running the demo

Both demo models are already in `results/`, so there is nothing to train first:

```
uvicorn demo.server:app --port 8000
```

Open http://localhost:8000 and type a message, for example "ana bl traffic, j'arrive dans 10 min".
Both CNNs saw only 15 real Mixed messages. The second one also saw spliced messages.

## Tests

```
pytest
```

The 12 tests cover data loading, padding, writer-disjoint folds, splicing, F1 against a hand
calculation, the models and the demo checkpoints.

## Project structure

```
arabizi-or-not/
  arabizi/
    data.py        cleaning, Message, Tokenizer, MessageDataset, pad_collate, WriterSplitter
    augment.py     Augmentation (abstract) and SpliceAugmentation
    models.py      Model (abstract), MajorityModel, ScriptRuleModel, NaiveBayesModel, CharCNN, CNNModel
    trainer.py     Trainer: training loop, validation every epoch, best checkpoint
    evaluator.py   Evaluator: confusion matrix and F1 with tensor operations
    experiment.py  Experiment: cross-validation, splicing, seeds, seam test
    summary.py     Summary: result tables and learning curve
    cli.py         command-line options
  data/            messages.csv: 578 messages from 28 volunteers
  demo/            FastAPI server, web page and screenshot
  report/          report.pdf and slides.pptx
  results/         tables, figures and the two demo models
  tests/           pytest tests
  main.py          entry point
  DATASHEET.md     how the data was collected, labelled and cleaned
```

## Data and licence

Every volunteer agreed to the use and publication of their messages. Writers appear only as
`vol_01` to `vol_28`. A few messages mention a first name, see `DATASHEET.md`.

The data is released under CC BY 4.0 and the code under the MIT licence.
