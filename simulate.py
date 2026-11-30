"""Reproducible synthetic experiment; no people or clinical outcomes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from engine import ACTIVITIES, ContextualLearner, available, rule_choice, generic_choice, generate_checkins

ROOT=Path(__file__).parent

def make_context(rng):
    return {'mood':int(rng.integers(2,10)), 'stress':int(rng.integers(1,11)),
            'sleep':float(rng.uniform(4,9)), 'energy':int(rng.integers(1,6)),
            'minutes':int(rng.choice([3,5,7,10,15,20])),
            'location':str(rng.choice(['indoors','outdoors'])), 'excluded':[]}

def sigmoid(v): return 1/(1+np.exp(-v))

def true_probability(ctx,activity,person_bias,context_slope):
    idx=next(i for i,a in enumerate(ACTIVITIES) if a['id']==activity['id'])
    z=np.array([(ctx['mood']-5)/5,(ctx['stress']-5)/5,(ctx['sleep']-7)/4,(ctx['energy']-2)/2])
    return float(sigmoid(person_bias[idx]+context_slope[idx]@z))

def evaluate(seed=2026,people=70,days=70):
    rng=np.random.default_rng(seed)
    records=[]
    for person in range(people):
        bias=rng.normal(0.0,1.3,len(ACTIVITIES))
        slopes=rng.normal(0.0,0.65,(len(ACTIVITIES),4))
        learner=ContextualLearner(alpha=0.4)
        for day in range(days):
            ctx=make_context(rng)
            options=available(ctx)
            if not options:continue
            random_action=options[int(rng.integers(len(options)))]
            picks={'fixed_generic':generic_choice(ctx),'rule_context':rule_choice(ctx),
                   'random_feasible':random_action,'feedback_learning':learner.choose(ctx)}
            for name,action in picks.items():
                is_feasible=action in options
                probability=true_probability(ctx,action,bias,slopes) if is_feasible else 0.0
                records.append({'seed':seed,'person':person,'day':day,'method':name,
                                'feasible':int(is_feasible),'expected_utility':probability,
                                'activity':action['id']})
            selected=picks['feedback_learning']
            p=true_probability(ctx,selected,bias,slopes)
            feedback=int(rng.random()<p)
            learner.observe(ctx,selected['id'],feedback)
    return pd.DataFrame.from_records(records)

def bootstrap_delta(df,method='feedback_learning',baseline='rule_context',B=1200,seed=9):
    agg=df.groupby(['person','method'])['expected_utility'].mean().unstack()
    diffs=(agg[method]-agg[baseline]).to_numpy()
    rng=np.random.default_rng(seed)
    sampled=rng.choice(diffs,(B,len(diffs)),replace=True).mean(axis=1)
    return {'difference':float(diffs.mean()),'ci95':[float(x) for x in np.percentile(sampled,[2.5,97.5])]}

def run():
    all_data=pd.concat([evaluate(seed=s) for s in [2026,2027,2028,2029,2030]],ignore_index=True)
    out=ROOT/'results';out.mkdir(exist_ok=True)
    all_data.to_csv(out/'trial_level_results.csv',index=False)
    summary=all_data.groupby('method').agg(n=('feasible','size'),feasibility=('feasible','mean'),expected_utility=('expected_utility','mean')).reset_index().sort_values('method')
    summary.to_csv(out/'method_comparison.csv',index=False)
    all_data['person']=all_data['seed'].astype(str)+'-'+all_data['person'].astype(str)
    ci=bootstrap_delta(all_data)
    lc=all_data.assign(block=lambda d:d['day']//10*10+1).groupby(['method','block'])['expected_utility'].mean().reset_index()
    lc.to_csv(out/'learning_curve.csv',index=False)
    with open(out/'research_metrics.json','w') as f:
        json.dump({'experiment':'fictional preference simulator, NOT human outcomes','methods':summary.to_dict('records'),
                   'learner_vs_rule':ci,'seeds':[2026,2027,2028,2029,2030],
                   'synthetic_people_per_seed':70,'days_per_person':70,
                   'total_scenarios':5*70*70},f,indent=2)
    data=ROOT/'data';data.mkdir(exist_ok=True)
    pd.DataFrame(generate_checkins()).to_csv(data/'fictional_checkins.csv',index=False)
    print(summary.to_string(index=False));print('Learner minus rule: ',ci)
if __name__=='__main__':run()
