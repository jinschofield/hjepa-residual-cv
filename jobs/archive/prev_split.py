import json, os, re, shutil, sys
SP='/tmp/claude-4775527/-home-js16012-projects-invariance-aware-bonus-experiments/bf610189-b00a-4d65-aade-50fd8055a75f/scratchpad'
OLD='/scratch/js16012/hjepa_deck2/preview'; head=open(OLD+'/_head.html').read()
known={'e06a2cb33a48f91006938079fb96a128':'eq_fix1.png','ba0a4a081d4c7a4737f3a030f4a51e60':'eq_fix2.png','879d073a4ac8aa5b88f1a59fb88f715f':'eq_res.png','5e40d32d81085378f0f80d82eef0606e':'eq_samp.png','9d345c6dca1ba1cc13c94bcbcecf6165':'eq_qhead.png','9ec69bee29f57dc2c23703ef70a49fe7':'eq_len.png','c7b2e1b3bcbe0b11c7cf97b835b34de0':'eq_n1.png','94ef4f4974c0df1fd871d60226c79a06':'eq_n2.png','af194504912c273df7c1cb8ea0b6fbeb':'eq_m3.png','38ed34ae881f237cbe3e299a41b4b41f':'eq_S.png','ff00ac02098b777d5785af79fa46e74d':'eq_pct.png','636933d473ec4bdc975cc239fe7debe4':'eq_eps_light.png'}
for f in ('eq_ids.json','asset_ids.json'):
    try:
        d=json.load(open(f'{OLD}/{f}'))
        for k,v in d.items():
            if re.fullmatch(r'[0-9a-f]{32}',k): known.setdefault(k, v if str(v).endswith('.png') else (f'eq_{v}.png' if os.path.exists(f'{OLD}/eq_{v}.png') else f'{v}.png'))
            elif re.fullmatch(r'[0-9a-f]{32}',str(v)): known.setdefault(v, k if k.endswith('.png') else (f'eq_{k}.png' if os.path.exists(f'{OLD}/eq_{k}.png') else f'{k}.png'))
    except Exception as e: print('map',f,e)
deck, ids = sys.argv[1], sys.argv[2:]
src=f'{SP}/hjepa_deck_{deck}/project/slides'; P=f'/scratch/js16012/hjepa_deck_{deck}/preview'; os.makedirs(P,exist_ok=True)
miss=set()
for n in (ids or [f[:-5] for f in os.listdir(src)]):
    t=open(f'{src}/{n}.html').read()
    for b in set(re.findall(r'/_blob/([0-9a-f]{32})',t)):
        loc = f'{b}.png' if os.path.exists(f'{OLD}/{b}.png') else known.get(b)
        if loc and os.path.exists(f'{OLD}/{loc}'): shutil.copy(f'{OLD}/{loc}',f'{P}/{loc}'); t=t.replace(f'/_blob/{b}',loc)
        else: miss.add(b)
    open(f'{P}/{n}.html','w').write(head+t)
print('no local image for',len(miss),'ids')
