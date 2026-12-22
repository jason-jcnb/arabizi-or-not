## Mixed F1 (mean ± std over seeds)

| Model | Real Mixed | Splicing | Mixed F1 | Macro F1 |
| --- | --- | --- | --- | --- |
| naive_bayes | 15 | no | 0.371 ± 0.034 | 0.793 |
| naive_bayes | 15 | yes | 0.661 ± 0.029 | 0.873 |
| naive_bayes | 30 | no | 0.584 ± 0.036 | 0.849 |
| naive_bayes | 30 | yes | 0.715 ± 0.039 | 0.886 |
| naive_bayes | 60 | no | 0.677 ± 0.008 | 0.873 |
| naive_bayes | 60 | yes | 0.752 ± 0.029 | 0.898 |
| naive_bayes | all | no | 0.750 ± 0.013 | 0.895 |
| naive_bayes | all | yes | 0.793 ± 0.008 | 0.910 |

## Splicing gain on Mixed F1 (points; hypothesis holds at +5)

| Model | Real Mixed | Gain |
| --- | --- | --- |
| naive_bayes | 15 | +29.0 |
| naive_bayes | 30 | +13.1 |
| naive_bayes | 60 | +7.5 |
| naive_bayes | all | +4.3 |

## Per-class F1 with all Mixed messages

| Model | Splicing | arabic | arabizi | english | french | mixed | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive_bayes | no | 1.00 | 0.86 | 0.94 | 0.93 | 0.75 | 0.90 |
| naive_bayes | yes | 1.00 | 0.86 | 0.95 | 0.95 | 0.79 | 0.91 |

## Seam test: share of same-language splices predicted Mixed

| Model | Real Mixed | Splicing | Arabizi+Arabizi | English+English | French+French |
| --- | --- | --- | --- | --- | --- |
| naive_bayes | 15 | no | 1% | 0% | 0% |
| naive_bayes | 15 | yes | 5% | 1% | 1% |
| naive_bayes | 30 | no | 2% | 0% | 0% |
| naive_bayes | 30 | yes | 6% | 1% | 1% |
| naive_bayes | 60 | no | 5% | 0% | 0% |
| naive_bayes | 60 | yes | 9% | 2% | 1% |
| naive_bayes | all | no | 7% | 1% | 1% |
| naive_bayes | all | yes | 11% | 2% | 1% |
