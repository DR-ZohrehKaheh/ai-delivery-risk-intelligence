# Delivery review at 10% capacity

![Thirty synthetic orders scored with the locally trained model](batch-preview.svg)

This static dashboard view uses the [30-row sample](synthetic-orders.csv) and the scoring rules in [app.py](../app.py). With capacity set to 10%, the three highest scores go to the review queue. Row numbers start at one after the header. The example uses a model fitted locally with [the training script](../src/train.py).

| Review order | Input row | Customer state | Model score on a 0–100 scale |
| ---: | ---: | --- | ---: |
| 1 | 8 | PE | 16.75 |
| 2 | 3 | BA | 16.23 |
| 3 | 19 | RJ | 15.09 |

These scores prioritise orders within the batch. Individual delay probabilities remain unverified. The sample contains no observed outcomes. See the [historical evaluation](../README.md#results-recorded-in-development) for precision and recall.

### Try it locally

Follow the [setup instructions](../README.md#run-locally), upload the sample CSV to **Batch risk assessment**, then vary review capacity. At 20% the queue holds six rows. The model and underlying research data stay local.

### How to test the decision

A future pilot could randomly assign eligible orders to proactive review or normal handling. Record the late-delivery rate, unresolved orders, cancellations and staff time per assignment. Keep the two groups comparable and measure outcomes over the same follow-up window. The retrospective ranking study does not estimate this intervention effect.

## Earlier dashboard screenshots

This directory contains selected development screenshots of the local Streamlit prototype:

- [single_order_prediction.jpeg](single_order_prediction.jpeg) — experimental single-order risk-score output.
- [batch_assessment.jpeg](batch_assessment.jpeg) — batch assessment on **30 synthetic sample orders**.
- [risk_distribution.jpeg](risk_distribution.jpeg) — distribution of model scores for the same synthetic orders.

These images show an earlier interface. The synthetic orders illustrate the controls. Predictive performance was measured separately on historical orders. See [project README](../README.md) for retrospective validation results and the scope of the published version.
