from datasets import load_dataset
import json

ds = load_dataset('rungalileo/ragbench', name='hotpotqa', split='test')
print(list(ds.features.keys()))
r = ds[0]
print(list(r.keys()))
preview = {k: (r[k][:2] if isinstance(r[k], list) and len(r[k]) > 2 else r[k]) for k in r.keys() if k in ['id','question','answer','response','documents','supporting_facts','contexts','evidence','gold_contexts','reference_contexts']}
print(json.dumps(preview, ensure_ascii=True, indent=2)[:6000])
