Data > Process to np and pq files
Requires:
- unique script to extract data 
- File paths and save paths
- 

Load pq and np files:
- Requires save paths 

Splits:
- Requires pq and np paths
- config to dertermine split:
    - seed
    - frac of train test
- split train by:
    - 1 valid set:
        requires frac, seed 
    - CV folds:
        number of folds 
        training can be done on each fold thus must integrate with training
        

Normalization:
- features dont matter but labels do
- must integrate with evaluation 
- should depend on each training set
- requires:
    - config detailing normalization type and what columns get nomalised in what way


OVERALL data_config_1 should take the following structure:

- save_path: Path (np and pq load files)
- train_test_split: float (splitting of training and testing data)
- folds: int number of CV folds
- folds_used: int (number of folds used. If 1 then folds results in a standard train test split)
- seed: int (random_seed)


normalization config_:
- features:
    - feature1_name: 'norm type'
norm_type: str. If = 'remove' then feature will be excluded. 
- labels: 
    - label1
        