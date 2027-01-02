import glob,collections,sys
d=sys.argv[1]; lo,hi=int(sys.argv[2]),int(sys.argv[3])
cols='rss pss live free reserved committed accounted safety'.split()
per=collections.defaultdict(dict)   # (stage) -> rank file -> best sample by rss
allmax={}
for f in sorted(glob.glob(d+'/stage.*')):
    for l in open(f):
        a=l.split()
        if len(a)!=11 or a[0] not in ('peak','at'): continue
        step=int(a[1])
        if not lo<=step<=hi: continue
        v=dict(zip(cols,map(int,a[3:])))
        cur=per[a[2]].get(f)
        if cur is None or v['rss']>cur['rss']: per[a[2]][f]=v
        if f not in allmax or v['rss']>allmax[f][2]['rss']: allmax[f]=(step,a[2],v)
MB=lambda k:k/1024
print(f'steps {lo}-{hi}; MB summed over 4 ranks, each rank at its highest-RSS sample in that stage')
print('| stage | RSS | PSS | live heap | free kept | reserved (governor, minus safety) |\n|---|---|---|---|---|---|')
for s,r in sorted(per.items(), key=lambda kv:-sum(v['rss'] for v in kv[1].values())):
    t={c:sum(v[c] for v in r.values()) for c in cols}
    print(f"| {s} | {MB(t['rss']):.0f} | {MB(t['pss']):.0f} | {MB(t['live']):.0f} | {MB(t['free']):.0f} | {MB(t['accounted']-t['safety']):.0f} |")
print('whole-run per-rank maxima:', sum(v[2]['rss'] for v in allmax.values())//1024,'MB;', [(v[0],v[1],v[2]['rss']//1024) for v in allmax.values()])
