# Post-Disaster Building Damage and Rescue Priority Prediction

Machine learning on satellite image features to answer two questions after a disaster:

1. **Classification:** is each building intact, damaged or destroyed?
2. **Regression:** which buildings should rescue teams reach first (priority score from 0 to 1)?

**Team project**, Machine Learning course, M.Tech Data Science, Amrita Vishwa Vidyapeetham, Bengaluru
**Team:** Bollina Kranthi, Kayam Sai Krishna
**Faculty:** Dr. Deepa Gupta

## Dataset

BRIGHT building damage dataset (Chen et al., 2025): 152,708 buildings on 2,699 image tiles from 11 disaster events. The data is very imbalanced: 137,199 intact, 4,334 damaged and 11,175 destroyed buildings.

The data files are not included here. The notebooks expect building-level feature tables made from the dataset.

## Method

- **Features:** 42 inputs per building (shape, optical image before, radar image after, edges, change and event)
- **Neighbour context:** distance-weighted image values of surrounding buildings on the same tile, with no labels used
- **Class imbalance:** partial SMOTE and Edited Nearest Neighbours
- **Classification:** soft vote of HistGradientBoosting, XGBoost and LightGBM, with class weights tuned on validation data
- **Regression:** two-stage model with size columns removed, because building size is part of the target and would leak it
- **Testing:** a random 80/20 split and three splits on image tiles never seen in training

## Results

Unseen-tile scores are the main results, because random-split scores are optimistic when buildings from one tile are in both training and test.

| Task | Metric | Baseline (unseen tiles) | Final (unseen tiles) | Final (random split) |
|---|---|---|---|---|
| Damage classification | F1 macro | 0.638 | **0.687** | 0.729 |
| Damage classification | Recall, damaged class | 0.232 | **0.304** | 0.324 |
| Damage classification | Recall, destroyed class | 0.656 | **0.752** | 0.783 |
| Rescue priority | R² | 0.474 | **0.715** | 0.899 |

Unseen-tile values are averages over three splits.

![ROC curves and confusion matrix](results/classification_fig1.png)

## Limitations

- Damaged buildings are still hard to detect. About 70% are missed on unseen tiles, because many look like intact buildings in the radar image.
- The priority score is a formula designed by the team, not a score from rescue agencies.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

Set `DATA_PATH` near the top of each notebook, then run the notebooks in number order.
