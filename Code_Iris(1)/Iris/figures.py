"""Figures expérimentales. Chaque tracé utilise les sorties de projet.py."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix
from pathlib import Path

def tracer(c):
    from projet import activation,avant,NOMS,ACT,PAS,POIDS
    X,Y,tr,te=[c[q] for q in ('X','Y','tr','te')]
    gagnant=c['gagnant']
    h=c['courbes']
    A=c['configs'][gagnant]['act']
    F=Path(__file__).resolve().parent/'figures'
    F.mkdir(exist_ok=True)
    palette=['#087970','#994583','#c85a16','#2756ae','#61519d']
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.titlecolor':'#14314b','axes.labelcolor':'#14314b',
        'axes.prop_cycle':plt.cycler(color=palette),'font.size':11,'lines.linewidth':2.3})
    def nouvelle(t,x='Époque',y='Entropie croisée',size=(7.4,4.1)):
        fig,ax=plt.subplots(figsize=size,layout='constrained')
        ax.set(title=t,xlabel=x,ylabel=y)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
        return ax
    def fin(n,leg=True):
        if leg: plt.legend(frameon=False,fontsize=9)
        plt.savefig(F/(n+'.png'),dpi=175)
        plt.close()
    for nom,t,f in [('couches_()','ANN sans couche cachée','ann'),(gagnant,'MLP retenu avec '+A,'bon'),
                 ('sur','Surapprentissage sur les étiquettes bruitées','sur'),('sous','Sous-apprentissage après cinq époques','sous')]:
        ax=nouvelle(t)
        u=h[nom]
        ax.plot(u[:,0],u[:,1],label='Entraînement')
        ax.plot(u[:,0],u[:,3],'--',label='Validation')
        if nom=='sur':
            ax.axvline(h['arret'][:,3].argmin()+1,ls=':',color='black',label='Poids restaurés')
        if nom=='sous':
            ax.ticklabel_format(useOffset=False,axis='y')
            ax.set_xticks(range(1,6))
        fin(f)
    for n,tab,t in [('pas',PAS,'Effet du pas avec Tanh et Xavier × 1'),('poids',POIDS,'Effet des poids avec Tanh et un pas de 0,1')]:
        ax=nouvelle(t,y='Perte de validation')
        for i in tab:
            u=h[f'Tanh_1.0_{i}' if n=='pas' else f'Tanh_{i}_0.1']
            ax.plot(u[:,0],u[:,3],label=str(i).replace('.',','))
        fin(n)
    ax=nouvelle('Réponse des cinq activations','Entrée z','Sortie f(z)')
    z=np.linspace(-4,3,500)
    for i,a in enumerate(ACT):
        ax.plot(z,activation(z,a)[0],['-','-','-','--',':'][i],label=a)
    fin('activations')
    ax=nouvelle('Les pétales dans le jeu d’entraînement','Longueur du pétale (cm)','Largeur du pétale (cm)')
    for j,n in enumerate(NOMS):
        x=X[tr][Y[tr,j]==1]
        ax.scatter(x[:,2],x[:,3],marker='os^'[j],label=n,s=34)
    fin('petales')
    # Coupe du modèle à quatre variables. Les deux sépales restent à la moyenne.
    ax=nouvelle('Décision à sépales moyens','Longueur du pétale (cm)','Largeur du pétale (cm)')
    u,v=np.meshgrid(np.linspace(.7,7.2,220),np.linspace(0,2.8,150))
    grid=np.tile(c['sc'].mean_,(u.size,1))
    grid[:,2:]=np.c_[u.ravel(),v.ravel()]
    cl=avant(c['modeles'][gagnant],c['sc'].transform(grid),A)[0].argmax(1)
    ax.contourf(u,v,cl.reshape(u.shape),levels=[-.5,.5,1.5,2.5],colors=palette[:3],alpha=.16)
    for j,n in enumerate(NOMS):
        x=X[tr][Y[tr,j]==1]
        ax.scatter(x[:,2],x[:,3],marker='os^'[j],label=n,s=26)
    fin('coupe')
    for tag,nom in [('final',gagnant),('ANN','couches_()'),('Tanh','Tanh_1.0_0.1'),('grille',c['gagnant_grille'])]:
        p=np.exp(avant(c['modeles'][nom],c['Z'][te],c['configs'][nom]['act'])[0])
        y=Y[te]
        mat=confusion_matrix(y.argmax(1),p.argmax(1))
        ax=nouvelle('Matrice de confusion sur 30 fleurs','Espèce prédite','Espèce réelle',(5.8,4.2))
        ax.grid(False)
        ax.imshow(mat,cmap='PuBuGn',vmin=0,vmax=11)
        ax.set_xticks(range(3),NOMS,fontsize=10)
        ax.set_yticks(range(3),NOMS)
        for (i,j),val in np.ndenumerate(mat):
            ax.text(j,i,str(val),ha='center',va='center',fontsize=17,color='white' if val>5 else '#172947')
        fin('matrice_'+tag,False)
        for roc in [True,False]:
            ax=nouvelle('ROC par espèce sur le test' if roc else 'Précision et rappel sur le test',
                'Taux de faux positifs' if roc else 'Rappel','Taux de vrais positifs' if roc else 'Précision')
            ax.set(xlim=(-.035,1.035),ylim=(-.035,1.06))
            if roc: ax.plot([0,1],[0,1],':',color='gray',label='Hasard')
            else: ax.axhline(1/3,ls=':',color='gray',label='Prévalence de 1/3')
            for j,n in enumerate(NOMS):
                pair=y[:,j],p[:,j]
                if roc:
                    x1,y1,_=roc_curve(*pair)
                    score='AUC %.3f'%roc_auc_score(*pair)
                else:
                    y1,x1,_=precision_recall_curve(*pair)
                    score='AP %.3f'%average_precision_score(*pair)
                ax.step(x1,y1,where='post' if roc else 'pre',color=palette[j],lw=6-2*j,
                        ls=['-','--',':'][j],label=n+'   '+score.replace('.',','))
            fin(('roc_' if roc else 'pr_')+tag)
