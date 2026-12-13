"""Essai libre sur la validation. Lancer python essai.py dans le terminal."""
from projet import ACT, BASE, D, donnees, entrainer, mesures, avant
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def saisir(question):
    while True:
        try:
            valeur=float(input(question).strip().replace(',','.'))
            if np.isfinite(valeur) and valeur>0:
                return valeur
        except ValueError:
            pass
        print('Saisir un nombre positif, par exemple 0,1.')

if __name__=='__main__':
    k=saisir('Multiplicateur des poids Xavier (ex. 0,05 ou 5) ? ')
    pas=saisir('Pas de SGD (ex. 0,001 ou 0,5) ? ')
    _,Z,Y,tr,va,_,_=donnees()
    lignes=[]
    # On utilise les mêmes observations, poids de départ et lots pour les cinq essais.
    fig,axes=plt.subplots(2,1,figsize=(9,8),layout='constrained')
    for a in ACT:
        options=dict(BASE,act=a,k=k,pas=pas)
        with np.errstate(over='raise',invalid='raise'):
            try:
                P,h,t=entrainer(Z[tr],Y[tr],Z[va],Y[va],**options)
            except FloatingPointError:
                print(a,'calcul instable, diminuer le pas ou les poids.')
                continue
        p=np.exp(avant(P,Z[va],a)[0])
        scores,_,_=mesures(Y[va],p)
        lignes.append(dict(activation=a,k=k,pas=pas,perte=h[-1,3],**scores))
        for ax,j in zip(axes,[1,3]):
            ax.plot(h[:,0],h[:,j],label=a)
    if lignes:
        for ax,nom in zip(axes,['Entraînement','Validation']):
            ax.set(title=nom,xlabel='Époque',ylabel='Entropie croisée')
            ax.legend()
        fig.suptitle(f'Xavier × {k} et pas de {pas}')
        table=pd.DataFrame(lignes).sort_values(['F1','perte'],ascending=[False,True])
        print(table.round(4).to_string(index=False))
        dossier=D/'essais_libres'
        dossier.mkdir(exist_ok=True)
        nom=f'poids_{k}_pas_{pas}'
        table.to_csv(dossier/(nom+'.csv'),sep=';',index=False)
        fig.savefig(dossier/(nom+'.png'),dpi=150)
        print('Résultats de validation enregistrés dans',dossier)
