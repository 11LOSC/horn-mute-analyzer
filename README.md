# horn-mute-analyzer


Struktur:

horn-mute-analyzer/  
│  
├── data/  
│   ├── audio/  
│   ├── labels.csv  
│   └── dataset.csv  
│  
├── recording/  
│   └── record_audio.py  
│  
├── processing/  
│   └── audio_processing.py  
│  
├── dataset/  
│   └── create_dataset.py  
│  
├── training/  
│   ├── common.py
│   ├── train_knn.py
│   ├── train_random_forest.py
│   └── train_svm.py
│  
└── application/  
    └── live_classifier.py  

## Training and prediction

Install the project dependencies with `pip install -r requirements.txt`, then
run `python training/train_knn.py`, `python training/train_random_forest.py`,
or `python training/train_svm.py` to train and evaluate a classifier. Each
reports its training runtime. For each variant, the first 50 recordings in
`data/dataset.csv` are used for training; the remaining recordings are held out
for evaluation. Since each recording has multiple segment rows, the split is
made by recording to prevent segments from the same recording appearing in both
sets. The models are saved separately as `training/knn.joblib`,
`training/random_forest.joblib`, and `training/svm_rbf.joblib`.

To classify a compatible WAV recording with either trained model, run the
matching script with `--predict`:

```text
python training/train_knn.py --predict data/audio/000001.wav
python training/train_random_forest.py --predict data/audio/000001.wav
python training/train_svm.py --predict data/audio/000001.wav
```
