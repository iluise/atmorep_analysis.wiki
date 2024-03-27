### Introduction

The training can be launched with:

````
srun python atmorep/core/train.py
````
due to memory constraints, the full configuration with 6 fields requires different settings in Juelich. To train the coupled system we advice you to use:
````
srun python atmorep/core/train_multi.py
````

See the glossary page for details on each of the options. 


### Training strategies

The supported straining strategies are declared in `atmorep/training/bert.py`:

```

if not BERT_strategy :
    BERT_strategy = cf.BERT_strategy

  if BERT_strategy == 'BERT' :
    bert_f = prepare_batch_BERT_field
  elif BERT_strategy == 'forecast' :
    bert_f = prepare_batch_BERT_forecast_field
  elif BERT_strategy == 'temporal_interpolation' :
    bert_f = prepare_batch_BERT_temporal_field
  elif BERT_strategy == 'forecast_1shot' :
    bert_f = prepare_batch_BERT_forecast_field_1shot
  elif BERT_strategy == 'identity' :
    bert_f = prepare_batch_BERT_identity_field
  elif BERT_strategy == 'totalmask' :
    bert_f = prepare_batch_BERT_totalmask_field
  else :
    assert False
```

an intuitive sketch of the most used strategies is reported in Figure 1. Each supported strategy is briefly described below. 

#### BERT

This is an adaptation of the BERT style masking training protocol. The tokens are masked randomly within the loaded `source` cube according to masking rates defined in the `cf.fields[field][-1]` parameter. the parameters of interest are: `[ total masking rate, rate masking, rate noising, rate for multi-res distortion]`, which control:

* the `total masking rate` controls ?????
* the `rate masking` parameter controls the fraction of masked tokens over the total. Very high masking ratios, eg. 90% have been shown to produce more robust results. 
* the `rate noising` parameter controls the fraction of masked tokens that are masked using gaussian noise
* the `rate for multi-res distortion` parameter controls the number of ????????
 
##### example:
 `````
  cf.BERT_strategy = 'BERT'     
  cf.BERT_fields_synced = False   # apply synchronized / identical masking to all fields 
                                  # (fields need to have same BERT params for this to have effect)
  cf.BERT_mr_max = 2              # maximum reduction rate for resolution
``````

This option is the default option used for training the AtmoRep core model. 

#### Forecast
The `forecast` option aims at optimising the training for the forecasting task. It has been used when fine-tuning AtmoRep for forecasting.
It is considered as a special case of the BERT strategy, in which the source cube gets the last time steps completed masked for prediction. 