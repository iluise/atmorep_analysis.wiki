### Machine/Accelerator:
* `num_accs_per_task = int( 4 / int( os.environ.get('SLURM_TASKS_PER_NODE', '1')[0] ))` = number of GPUs / accelerators per task
* `device = init_torch( num_accs_per_task)` = CUDA devices
* `with_ddp = True`  = activate/deactivate the use of `torch ddp` 
* `par_rank` = ranking parameter ??? ; taken from `setup_ddp`  
* `par_size` = size parameter ??? ; taken from `setup_ddp` parameter
* `back_passes_per_step = 4` = number of back passes per step

### General settings
* `comment = ''` = additional label 
* `file_format = 'grib'` = format of the input files. supported: `grib`, `netcdf`, `bin`
* `data_dir = str(config.path_data)` = input data directory. Defined in `atmorep/config/config.py`
* `level_type = 'ml'` = pressure levels or model levels (support for `pl` levels works only if the data are stored with same structure as for `ml` levels)

#### fields  
format: list of fields where for each field the list is 
`````
[ name , 
 [ dynamic or static field { 1, 0 }, embedding dimension , device id ],
 [ vertical levels ],
 [ num_tokens],
 [ token size],
 [ total masking rate, rate masking, rate noising, rate for multi-res distortion]
]
`````

* `name` = name of the field (as in the data)
* `dynamic or static field` = 1: dynamic field, 0: static field (e.g. orography)
* `embedding dimension` = dimension for the sin/cos embedding e.g. 1024, 512 etc..
* `device id` = ??????
* `vertical levels` = list of vertical levels, e.g. 123, 105 etc..
* `num_tokens` = number of tokens in [time, lat, lon] loaded by the model to form the hypercube. It constitutes the total size of `source` (aka the data loaded before masking) 
* `token_size` = size of each token in [time, lat, lon] given in time steps (time) x grid points (lat) x grid points (lon). e.g. [3, 9, 9] = each token is constituted by 3h in time, 9 grid points in latitude and 3 grid points in longitude
* `total masking rate` = total fraction of `source` that will be masked
* `rate masking` = fraction of tokens completely masked substituting the entire token with 0.
* `rate noising` = fraction of tokens masked by substituting it with random noise
* `rate for multi-res distortion` = fraction of tokens masked by ???????


`````
   cf.fields = [ [ 'velocity_u', [ 1, 1024, [ ], 0], 
                                 [ 114, 123, 137 ], 
                                 [12, 6, 12], [3, 9, 9], [0.5, 0.9, 0.1, 0.05] ],
                 [ 'velocity_v', [ 1, 1024, [ ], 0 ], 
                                 [ 114, 123, 137 ], 
                                 [ 12, 6, 12], [3, 9, 9], [0.25, 0.9, 0.1, 0.05] ], #]
                 [ 'total_precip', [ 1, 1536, [ ], 3 ],
                                   [ 0 ], 
                                   [12, 6, 12], [3, 9, 9], [0.25, 0.9, 0.2, 0.05] ] ]                

   cf.fields_prediction = [ [cf.fields[0][0], 0.5],  [cf.fields[1][0], 0.5] ]
`````
* `fields` = loaded fields
* `fields_prediction` = predicted fields
* `fields_targets = []` = fields with alternative datasets used for pre-training (not checked yet in this version. it might no work out of the box)
* `years_train = list( range( 1980, 2018))` = years used to train the model
* `years_test = [2021]` = years used to test the model
* `month = None` = in case you want to use a specific month e.g. June due to storage constraints on your device 
* `geo_range_sampling = [[ -90., 90.], [ 0., 360.]]` = 
>   cf.time_sampling = 1   # sampling rate for time steps
>   # file and data parameter parameter
>   cf.data_smoothing = 0
>   cf.file_shape = (-1, 721, 1440)
>   cf.num_t_samples = 31*24
>   cf.num_files_train = 5
>   cf.num_files_test = 2
>   cf.num_patches_per_t_train = 8
>   cf.num_patches_per_t_test = 4
>   # random seeds
>   cf.torch_seed = torch.initial_seed()
>   # training params
>   cf.batch_size_test = 64
>   cf.batch_size_start = 16
>   cf.batch_size_max = 32
>   cf.batch_size_delta = 8
>   cf.num_epochs = 128
>   # cf.num_loader_workers = 1#8
>   # additional infos
>   cf.size_token_info = 8
>   cf.size_token_info_net = 16
>   cf.grad_checkpointing = True
>   cf.with_cls = False
>   # network config
>   cf.with_layernorm = True
>   cf.coupling_num_heads_per_field = 1
>   cf.dropout_rate = 0.05
>   cf.learnable_mask = False
>   cf.with_qk_lnorm = True
>   # encoder
>   cf.encoder_num_layers = 10
>   cf.encoder_num_heads = 16
>   cf.encoder_num_mlp_layers = 2
>   cf.encoder_att_type = 'dense'
>   # decoder
>   cf.decoder_num_layers = 10
>   cf.decoder_num_heads = 16
>   cf.decoder_num_mlp_layers = 2
>   cf.decoder_self_att = False
>   cf.decoder_cross_att_ratio = 0.5
>   cf.decoder_cross_att_rate = 1.0
>   cf.decoder_att_type = 'dense'
>   # tail net
>   cf.net_tail_num_nets = 16
>   cf.net_tail_num_layers = 0
>   # loss
>   # supported: see Trainer for supported losses
>   # cf.losses = ['mse', 'stats']
>   cf.losses = ['mse_ensemble', 'stats']
>   # cf.losses = ['mse']
>   # cf.losses = ['stats']
>   # cf.losses = ['crps']
>   # training
>   cf.optimizer_zero = False
>   cf.lr_start = 5. * 10e-7
>   cf.lr_max = 0.00005
>   cf.lr_min = 0.00004
>   cf.weight_decay = 0.05
>   cf.lr_decay_rate = 1.025
>   cf.lr_start_epochs = 3
>   cf.lat_sampling_weighted = True
>   # BERT
>   # strategies: 'BERT', 'forecast', 'temporal_interpolation', 'identity'
>   cf.BERT_strategy = 'BERT'     
>   cf.BERT_fields_synced = False   # apply synchronized / identical masking to all fields 
>                                   # (fields need to have same BERT params for this to have effect)
>   cf.BERT_mr_max = 2              # maximum reduction rate for resolution
>   # debug / output
>   cf.log_test_num_ranks = 0
>   cf.save_grads = False
>   cf.profile = False
>   cf.test_initial = True
>   cf.attention = False

>   cf.rng_seed = 0 #None 

>   # usually use %>wandb offline to switch to disable syncing with server
>   cf.with_wandb = True
>   setup_wandb( cf.with_wandb, cf, par_rank, 'train', mode='offline')  

>   if cf.with_wandb and 0 == cf.par_rank :
>     cf.write_json( wandb)
>     cf.print()

>   #cf.levels = [114, 123, 137]
>   cf.with_mixed_precision = True
>   # cf.n_size = [36, 1*9*6, 1.*9*12]
>   # in steps x lat_degrees x lon_degrees
>   # cf.n_size = [36, 0.25*9*6, 0.25*9*12]
>   cf.n_size = [36, 0.25*9*6, 0.25*9*12]
>   cf.num_samples_per_epoch = 1024
>   cf.num_samples_validate = 128
>   cf.num_loader_workers = 1 #8

>   cf.years_train = [2021] # list( range( 1980, 2018))
>   cf.years_test = [2021]  #[2018] 

>   trainer = Trainer_BERT( cf, device).create()
>   trainer.run()WIP!