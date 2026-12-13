"""Contrôles de la rétropropagation et des sorties enregistrées."""
from projet import *
for a in ACT:
    P=initialiser((5,4),7,1,'Xavier')
    x=np.random.default_rng(22).normal(size=(6,4))
    y=np.eye(3)[np.arange(6)%3]
    G=gradient(P,x,y,a)
    # Différence centrée sur chaque poids et chaque biais.
    for w,g in zip(P,G):
        for i in np.ndindex(w.shape):
            old=w[i]
            w[i]=old+1e-6
            haut=bilan(P,x,y,a)[0]
            w[i]=old-1e-6
            bas=bilan(P,x,y,a)[0]
            w[i]=old
            assert abs((haut-bas)/2e-6-g[i])<1e-5
    print(a,'gradient vérifié')
v=pd.read_csv(R/'validation.csv',sep=';')
grille=v.iloc[:len(ACT)*len(PAS)*len(POIDS)]
assert not grille.duplicated(['act','pas','k']).any()
X,Z,Y,tr,va,te,sc=donnees()
with np.load(R/'modele.npz') as m:
    p=np.exp(avant([m['p'+str(i)] for i in range(4)],Z[te],str(m['act']))[0])
assert np.allclose(p.sum(1),1)
assert np.allclose(p,pd.read_csv(R/'predictions_final.csv',sep=';')[NOMS].values)
print('Grille et probabilités vérifiées.')

# Vérifier la sélection sur validation et les résultats du second modèle.
choix=grille.sort_values(['F1','loss_val'],ascending=[False,True]).iloc[0]
tests=pd.read_csv(R/'test.csv',sep=';').set_index('nom')
with np.load(R/'modele_grille.npz') as m:
    poids=[m['p'+str(i)] for i in range(4)]
    logp=avant(poids,Z[te],str(m['act']))[0]
    assert str(m['act'])==choix.act
    assert np.allclose(np.exp(logp),pd.read_csv(R/'predictions_grille.csv',sep=';')[NOMS].values)
    assert np.isclose(-(Y[te]*logp).sum()/len(te),tests.loc[choix.nom,'loss_test'])
print('Sélection et perte de test vérifiées pour',choix.nom)
