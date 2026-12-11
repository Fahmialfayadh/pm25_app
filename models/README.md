# Model files

Copy the experiment 6 `dedup` models here (saved by the notebook into
`experiments/experiment6/model/`):

```
dedup_ridge.pkl
dedup_rf.pkl
dedup_xgb.pkl
dedup_xrfm.pkl
```

Any subset is accepted. `/health` lists what is loaded, and `avg` is the mean
of the models that are present. `data/e6_dedup_meta.json` holds the feature
order, the train target mean/std, and the per-city scale used by the features.
