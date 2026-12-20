PIPELINE VERIFICATION ONLY - NOT EXPERIMENT RESULTS

Produced on the dev laptop (CPU) to check the pipeline end to end:
  scripts/train.py --models cnn --epochs 6 --seeds 0 1 --num-workers 0
  scripts/make_figures.py
  notebooks/InfraredSolar.ipynb executed with TRAIN=0 (executed.ipynb)

The models were trained for only 6 epochs (the default is up to 40 with
early stopping) on 2 seeds (the default is 5), and ResNet-18 was not
trained. They are undertrained, so do not report these numbers. The real
runs go to results/runs/ via scripts/train.py.
