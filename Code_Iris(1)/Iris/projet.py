"""ANN et MLP sur Iris. Exécution : python projet.py
Adaptation des exemples du cours (test deep.py et captures NewIris).
Le réseau et les trois règles de mise à jour sont écrits en NumPy.
"""
from pathlib import Path
from itertools import product
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
    roc_curve, roc_auc_score, precision_recall_curve, average_precision_score)

# Choix personnels : on peut ajuster ces deux listes et relancer les expériences.
POIDS = [0.05, 1., 5.]
PAS = [0.001, 0.01, 0.1, 0.5]
ACT = ['Sigmoïde','Tanh','ReLU','Leaky ReLU','ELU']
BASE = dict(act='Tanh', k=1., pas=.1, couches=(8,), init='Xavier',
            epochs=200, lot=16, seed=7, optim='SGD')
D = Path(__file__).resolve().parent
R = D / 'resultats'
R.mkdir(exist_ok=True)
NOMS = np.array(['Setosa','Versicolor','Virginica'])
def sauver(df, nom):
    df.to_csv(R/(nom+'.csv'), index=False, sep=';', float_format='%.10g')

# La constante du format de cours est remplacée en interne par un biais séparé.
def donnees():
    fichier = D/'NewIris.csv'
    if not fichier.exists():
        iris = load_iris()
        pd.DataFrame(np.c_[np.ones(150),iris.data,np.eye(3)[iris.target]],
            columns=['biais','long_sep','larg_sep','long_pet','larg_pet',*NOMS]
            ).to_csv(fichier,sep=';',index=False)
    data = pd.read_csv(fichier,sep=';')
    X, Y = data.values[:,1:5], data.values[:,5:]
    assert data.shape==(150,8) and np.isfinite(data.values).all()
    assert np.all(Y.sum(1)==1) and np.isin(Y,[0,1]).all()
    y = Y.argmax(1)
    trv, te = train_test_split(np.arange(len(y)), test_size=30,stratify=y,random_state=43)
    tr, va = train_test_split(trv,test_size=30,stratify=y[trv],random_state=43)
    # Vérifier que les mesures répétées ne traversent pas deux ensembles.
    groupes = [set(map(tuple,X[i])) for i in [tr,va,te]]
    assert sum(map(len,groupes))==len(set.union(*groupes))
    sc = StandardScaler().fit(X[tr])
    sauver(pd.DataFrame(dict(variable=data.columns[1:5],moyenne=sc.mean_,ecart=sc.scale_)),'standardisation')
    sauver(pd.concat([pd.DataFrame(dict(id=i+1,ensemble=n)) for i,n in
                     zip([tr,va,te],['train','validation','test'])]),'partition')
    q1,q3=np.percentile(X,[25,75],axis=0)
    print('Répétitions',data.duplicated().sum(),'Hors moustaches',
          ((X<q1-1.5*(q3-q1))|(X>q3+1.5*(q3-q1))).sum(0))
    print('Corrélation pétales',np.corrcoef(X[tr,2:].T)[0,1])
    return X,sc.transform(X),Y,tr,va,te,sc

def activation(z,a):
    # La dérivée sert à transmettre le gradient à la couche précédente.
    if a=='Sigmoïde':
        h=1/(1+np.exp(-np.clip(z,-700,700)))
        return h,h*(1-h)
    if a=='Tanh':
        h=np.tanh(z)
        return h,1-h*h
    if a in ['ReLU','Leaky ReLU']:
        pente=np.where(z>0,1.,.01 if a=='Leaky ReLU' else 0.)
        return pente*z,pente
    if a=='ELU':
        e=np.exp(np.minimum(z,0))
        return np.where(z>0,z,e-1),e
    if a=='Identité':
        return z,np.ones_like(z)
    raise ValueError(a)

def initialiser(couches,seed,k,init):
    rng=np.random.default_rng(seed)
    tailles=(4,*couches,3)
    params=[]
    for m,n in zip(tailles,tailles[1:]):
        sigma={'Xavier':np.sqrt(2/(m+n)),'He':np.sqrt(2/m),
               'Normale':.1,'Zéro':0.}[init]
        params.extend([rng.normal(size=(m,n))*sigma*k,np.zeros(n)])
    return params

def avant(P,x,a):
    entrees,derivees=[],[]
    for j in range(0,len(P),2):
        entrees.append(x)
        z=x@P[j]+P[j+1]
        if j+2<len(P):
            x,g=activation(z,a)
            derivees.append(g)
    # Log-softmax stable même pour les poids les plus grands.
    z=z-z.max(1,keepdims=True)
    logp=z-np.log(np.exp(z).sum(1,keepdims=True))
    return logp,entrees,derivees

def gradient(P,x,y,a):
    logp,E,G=avant(P,x,a)
    delta=(np.exp(logp)-y)/len(x)
    grad=[None]*len(P)
    for j in reversed(range(len(E))):
        grad[2*j]=E[j].T@delta
        grad[2*j+1]=delta.sum(0)
        if j:
            delta=(delta@P[2*j].T)*G[j-1]
    return grad

def bilan(P,x,y,a):
    l=avant(P,x,a)[0]
    return -(y*l).sum()/len(x), (l.argmax(1)==y.argmax(1)).mean()

def entrainer(x,y,v,t,act,k,pas,couches,init,epochs,lot,seed,optim,patience=None):
    P=initialiser(couches,seed,k,init)
    # Deux flux indépendants pour que l'ordre des lots reste comparable.
    rng=np.random.default_rng(seed+1000)
    M=[np.zeros_like(w) for w in P]
    V=[np.zeros_like(w) for w in P]
    hist=[]
    it=0
    minimum=np.inf
    debut=perf_counter()
    for ep in range(1,epochs+1):
        ordre=rng.permutation(len(x))
        for i in range(0,len(x),lot):
            idx=ordre[i:i+lot]
            it+=1
            for j,g in enumerate(gradient(P,x[idx],y[idx],act)):
                if optim=='Adam':
                    M[j]=.9*M[j]+.1*g
                    V[j]=.999*V[j]+.001*g*g
                    g=(M[j]/(1-.9**it))/(np.sqrt(V[j]/(1-.999**it))+1e-8)
                elif optim=='RMSprop':
                    V[j]=.9*V[j]+.1*g*g
                    g=g/(np.sqrt(V[j])+1e-8)
                P[j]-=pas*g
        hist.append([ep,*bilan(P,x,y,act),*bilan(P,v,t,act)])
        if hist[-1][3]<minimum:
            minimum=hist[-1][3]
            best=ep
            copie=[w.copy() for w in P]
        if patience and ep-best>=patience:
            P=copie
            break
    return P,np.array(hist),perf_counter()-debut

def mesures(Y,p):
    y,yp=Y.argmax(1),p.argmax(1)
    cm=confusion_matrix(y,yp,labels=range(3))
    tp=cm.diagonal()
    fp,fn=cm.sum(0)-tp,cm.sum(1)-tp
    tn=len(y)-tp-fp-fn
    pr,ra,f1,_=precision_recall_fscore_support(y,yp,labels=range(3),zero_division=0)
    par=pd.DataFrame(dict(espece=NOMS,VP=tp,FP=fp,FN=fn,VN=tn,precision=pr,rappel=ra,
        F1=f1,specificite=tn/(tn+fp),AUC=roc_auc_score(Y,p,average=None),
        AP=average_precision_score(Y,p,average=None)))
    acc=(yp==y).mean()
    return dict(accuracy=acc,erreur=1-acc,**par.iloc[:,5:].mean().to_dict()),par,cm

def experiences():
    X,Z,Y,tr,va,te,sc=donnees()
    configs={}
    for a,k,p in product(ACT,POIDS,PAS):
        configs[f'{a}_{k}_{p}']=dict(BASE,act=a,k=k,pas=p)
    for cle,valeurs in dict(init=['Normale','He','Zéro'],seed=[1,2,3,4],
            lot=[1,8,32,90],epochs=[5,25,50,500],couches=[(),(2,),(16,),(8,8),(8,8,8)],
            optim=['Adam','RMSprop'],act=['Identité']).items():
        for val in valeurs:
            configs[f'{cle}_{val}']=dict(BASE,**{cle:val})
    configs['sous']=dict(BASE,epochs=5,pas=.001,k=.05)
    configs['sur']=dict(BASE,couches=(64,64),epochs=600,optim='Adam',pas=.005)
    configs['arret']=dict(configs['sur'],patience=25)
    modeles={}
    lignes=[]
    courbes={}
    for nom,c in configs.items():
        y=Y[tr].copy()
        # Expérience séparée : altérer 18 étiquettes du train uniquement.
        if nom in ('sur','arret'):
            idx=np.random.default_rng(99).choice(len(y),18,replace=False)
            y[idx]=np.roll(y[idx],1,axis=1)
            sauver(pd.DataFrame(dict(id=tr[idx]+1,origine=Y[tr][idx].argmax(1),
                                     simulee=y[idx].argmax(1))),'bruit')
        P,h,duree=entrainer(Z[tr],y,Z[va],Y[va],**c)
        modeles[nom]=P
        courbes[nom]=h
        val=avant(P,Z[va],c['act'])[0]
        seuil=h[h[:,3]<=.2,0]
        lignes.append(dict(nom=nom,**c,parametres=sum(w.size for w in P),
            secondes=duree,seuil_02=int(seuil[0]) if len(seuil) else None,
            retenue=h[:,3].argmin()+1 if nom=='arret' else len(h),
            loss_train=bilan(P,Z[tr],y,c['act'])[0],loss_val=-(Y[va]*val).sum()/len(va),
            **mesures(Y[va],np.exp(val))[0]))
    df=pd.DataFrame(lignes)
    # Choix limité aux cinq activations au réglage commun. Aucun score test ici.
    candidats=df.iloc[:len(ACT)*len(POIDS)*len(PAS)]
    commun=candidats[(candidats.k==1)&(candidats.pas==.1)]
    gagnant=commun.sort_values(['F1','loss_val'],ascending=[False,True]).iloc[0].nom
    # Second protocole : autoriser les 60 réglages, toujours sur la validation.
    gagnant_grille=candidats.sort_values(['F1','loss_val'],ascending=[False,True]).iloc[0].nom
    print('Modèle retenu',gagnant)
    print('Meilleur réglage de la grille',gagnant_grille)
    sauver(df,'validation')
    sauver(pd.concat([pd.DataFrame(h,columns=['epoque','loss_train','acc_train','loss_val','acc_val'])
                      .assign(nom=n) for n,h in courbes.items()]),'historiques')
    # Évaluation descriptive finale des comparaisons prévues dans les tableaux A, B, C.
    tests=[]
    for n in dict.fromkeys([*commun.nom,*candidats.query("act=='Tanh' and k==1").nom,
                            *[s for s in configs if s.startswith('couches_')],'act_Identité',gagnant_grille]):
        a=configs[n]['act']
        l=avant(modeles[n],Z[te],a)[0]
        p=np.exp(l)
        scores,par,cm=mesures(Y[te],p)
        tests.append(dict(nom=n,loss_test=-(Y[te]*l).sum()/len(te),**scores))
        # Un même modèle peut remporter les deux comparaisons.
        for tag,choix in [('final',gagnant),('ANN','couches_()'),('grille',gagnant_grille)]:
            if n != choix:
                continue
            sauver(par,'classes_'+tag)
            sauver(pd.DataFrame(cm,columns=NOMS).assign(reel=NOMS),'confusion_'+tag)
            sauver(pd.DataFrame(p,columns=NOMS).assign(id=te+1,reel=NOMS[Y[te].argmax(1)],
                prediction=NOMS[p.argmax(1)],erreur=Y[te].argmax(1)!=p.argmax(1)),'predictions_'+tag)
            if tag != 'ANN':
                fichier='modele.npz' if tag=='final' else 'modele_grille.npz'
                np.savez(R/fichier,act=a,moyenne=sc.mean_,ecart=sc.scale_,**{
                    'p'+str(i):w for i,w in enumerate(modeles[n])})
    sauver(pd.DataFrame(tests),'test')
    print(df[['nom','loss_train','loss_val','accuracy','F1']].tail(26).round(4))
    return locals()

if __name__=='__main__':
    contexte=experiences()
    from figures import tracer
    tracer(contexte)
