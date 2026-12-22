## Mixed F1 (mean ± std over seeds)

| Model | Real Mixed | Splicing | Mixed F1 | Macro F1 |
| --- | --- | --- | --- | --- |
| majority | all | no | 0.062 ± 0.108 | 0.097 |
| script_rule | all | no | 0.253 ± 0.000 | 0.677 |
| naive_bayes | 15 | no | 0.364 ± 0.006 | 0.792 |
| naive_bayes | 15 | yes | 0.662 ± 0.002 | 0.874 |
| naive_bayes | 30 | no | 0.545 ± 0.041 | 0.839 |
| naive_bayes | 30 | yes | 0.699 ± 0.023 | 0.882 |
| naive_bayes | 60 | no | 0.664 ± 0.015 | 0.870 |
| naive_bayes | 60 | yes | 0.741 ± 0.024 | 0.892 |
| naive_bayes | all | no | 0.731 ± 0.026 | 0.889 |
| naive_bayes | all | yes | 0.772 ± 0.015 | 0.901 |
| char_cnn | 15 | no | 0.165 ± 0.074 | 0.728 |
| char_cnn | 15 | yes | 0.592 ± 0.091 | 0.833 |
| char_cnn | 30 | no | 0.354 ± 0.105 | 0.780 |
| char_cnn | 30 | yes | 0.691 ± 0.014 | 0.865 |
| char_cnn | 60 | no | 0.598 ± 0.071 | 0.844 |
| char_cnn | 60 | yes | 0.714 ± 0.004 | 0.869 |
| char_cnn | all | no | 0.695 ± 0.051 | 0.870 |
| char_cnn | all | yes | 0.725 ± 0.016 | 0.873 |

## Splicing gain on Mixed F1 (points; hypothesis holds at +5)

| Model | Real Mixed | Gain |
| --- | --- | --- |
| naive_bayes | 15 | +29.8 |
| naive_bayes | 30 | +15.4 |
| naive_bayes | 60 | +7.7 |
| naive_bayes | all | +4.1 |
| char_cnn | 15 | +42.7 |
| char_cnn | 30 | +33.7 |
| char_cnn | 60 | +11.6 |
| char_cnn | all | +3.0 |

## Per-class F1 with all Mixed messages

| Model | Splicing | arabic | arabizi | english | french | mixed | Macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| majority | no | 0.00 | 0.42 | 0.00 | 0.00 | 0.06 | 0.10 |
| script_rule | no | 1.00 | 0.64 | 0.68 | 0.82 | 0.25 | 0.68 |
| naive_bayes | no | 0.99 | 0.86 | 0.94 | 0.93 | 0.73 | 0.89 |
| naive_bayes | yes | 0.99 | 0.85 | 0.94 | 0.95 | 0.77 | 0.90 |
| char_cnn | no | 0.99 | 0.86 | 0.93 | 0.87 | 0.70 | 0.87 |
| char_cnn | yes | 0.99 | 0.86 | 0.90 | 0.89 | 0.72 | 0.87 |

## Seam test: share of same-language splices predicted Mixed

| Model | Real Mixed | Splicing | Arabizi+Arabizi | English+English | French+French |
| --- | --- | --- | --- | --- | --- |
| majority | all | no | 7% | 7% | 7% |
| script_rule | all | no | 4% | 0% | 4% |
| naive_bayes | 15 | no | 0% | 0% | 0% |
| naive_bayes | 15 | yes | 6% | 1% | 1% |
| naive_bayes | 30 | no | 2% | 0% | 0% |
| naive_bayes | 30 | yes | 6% | 1% | 1% |
| naive_bayes | 60 | no | 7% | 1% | 0% |
| naive_bayes | 60 | yes | 11% | 2% | 1% |
| naive_bayes | all | no | 10% | 1% | 1% |
| naive_bayes | all | yes | 14% | 2% | 1% |
| char_cnn | 15 | no | 0% | 0% | 0% |
| char_cnn | 15 | yes | 7% | 2% | 3% |
| char_cnn | 30 | no | 1% | 0% | 1% |
| char_cnn | 30 | yes | 7% | 4% | 5% |
| char_cnn | 60 | no | 5% | 2% | 3% |
| char_cnn | 60 | yes | 15% | 5% | 12% |
| char_cnn | all | no | 10% | 2% | 6% |
| char_cnn | all | yes | 19% | 10% | 9% |
