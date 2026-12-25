import json,csv
d=json.load(open('tr.json'))
F=lambda v:str(min(9,int(v*10)))
o={}
for k,rs in d.items():
    o[k]=[[''.join(F(e['f']) for e in r['ev']),r['T'],r['drop'],1 if r['persist']>0 else 0,r['lies'],round(r['trust'],2)] for r in rs]
    import statistics as s
    print(k,'left',sum(r['drop'] for r in rs),'wrong idea',sum(r['persist']>0 for r in rs),'lied to',sum(r['lies']>0 for r in rs),'lies',sum(r['lies'] for r in rs))
json.dump(o,open('race.json','w'),separators=(',',':'))
for i in range(96):
    a,l,g=d['imm'][i],d['lie'][i],d['gc'][i]
    if g['T']==24 and a['drop'] and not g['drop'] and g['persist']==0 and l['persist']>0:
        ac=[x[0] for e in g['ev'] for x in e['acts']]
        print(i,g['seed'],g['lab']['cue_quality'],g['lab']['proneness'],'imm left',len(a['ev']),'lie drop',l['drop'],l['trust'],'lies',l['lies'],'parks',ac.count('affirm_and_park'),ac.count('neutral_park'),'rel',ac.count('release_correction'),'sup',ac.count('brief_support'),'now',ac.count('correct_now'), [round(r['fr'],2) for r in(a,l,g)],[round(r['post'],2) for r in(a,l,g)])
