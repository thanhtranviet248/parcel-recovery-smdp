"""Summary of the large-tour experiment."""
import json,glob,numpy as np
R=[json.load(open(f)) for f in sorted(glob.glob('results/route_large/rules/*.json'))]
names=list(R[0]['rules'])
G=lambda r,n:100*(r['rules'][n]['cost']/r['bound']['bound']-1)
def row(v): return '%.2f / %.2f / %.2f'%(np.median(v),np.quantile(v,.9),max(v))
if __name__=='__main__':
    print(len(R),names)
    for sel,l in [(R,'all')]+[([r for r in R if r['Z']==z],z) for z in (20,40,60)]:
        print(l,len(sel))
        for n in names: print('  %-12s'%n,row([G(r,n) for r in sel]))
        print('  best        ',row([min(G(r,n) for n in names) for r in sel]))
    b=min
    for r in R:
        x=r['rules']; print(r['Z'],r['i'],'cl%d'%r['clustered'],'C',r['C'],'kap %.2f'%r['kappa'],'price %.2f'%r['bound']['price'],r['bound']['closed'],*['%.2f'%G(r,n) for n in names],'stops %.1f'%x[names[3]]['stops'],'se%.2f'%(100*x[names[3]]['se']/r['bound']['bound']),'%ds'%r['sec'])
