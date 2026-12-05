"""Student dropout prediction - supervised ML investigation on the UCI dataset 697.

Modules
-------
config      seeds, paths, constants, plotting style, save helpers
data_utils  download / load / quality checks / renaming / target / stratified split
features    leakage-safe feature engineering and the scikit-learn pipelines
eda         exploratory data analysis (training set only)
modelling   evaluation protocol and experiments E1-E9 (+ supplementary analyses)
run_all     runs the whole investigation end to end:  python -m src.run_all
"""
__version__ = "1.0.0"
