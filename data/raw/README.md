# Dataset

Place one of these files in this folder:

- `SMSSpamCollection`: the original UCI tab-separated file with `label<TAB>message`
- `spam.csv`: the common Kaggle export with `v1` and `v2` columns

Sources:

- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Kaggle mirror: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

If neither file is present, `train.py` tries to download the UCI dataset. If the machine is offline, it uses a tiny built-in fallback sample so the code path still runs end to end.

