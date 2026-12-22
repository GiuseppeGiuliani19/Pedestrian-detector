# Rilevatore di pedoni (HOG + SVM)

Riconosce i pedoni con caratteristiche HOG e un classificatore SVM lineare, a confronto con il rilevatore di OpenCV.

```bash
pip install -r requirements.txt     # serve OpenCV 4: la versione 5 non include più HOGDescriptor
cd ASSIGNMENT2
python testing.py foto.jpg          # verde: SVM, rosso: OpenCV, blu: annotazioni
python testing.py foto.jpg --salva risultato.jpg
python validazione.py --limite 20   # precisione, recall e F1 (0 = tutte le immagini)
python estrazionedati.py            # riaddestra e sovrascrive svm_model.joblib
python -m unittest                  # test, senza dataset
```

`validazione.py` ed `estrazionedati.py` richiedono il dataset, non incluso, dentro `ASSIGNMENT2`:
`Images/`, `Annotations/`, `negative/train_neg`, `negative/test_neg` e `split_positive/{train,test,val}_assignment.txt`.

Il rilevatore SVM trova persone alte circa da 65 a 365 pixel. È un modello didattico: su foto diverse da quelle del dataset dà molti falsi allarmi.

I modelli salvati sono stati creati con una versione precedente di scikit-learn: funzionano, ma con un avviso.
