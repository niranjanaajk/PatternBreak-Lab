"""PatternBreak: transparent feasibility filtering and online per-person contextual learning.
No clinical inference. Only fictional scenarios and simulation feedback.
"""
import numpy as np

ACTIVITIES = [
    {'id':'breathing','name':'Breathing pause','minutes':3,'energy':1,'place':'any','category':'calm','why':'short, quiet and available almost anywhere'},
    {'id':'music','name':'Listen to favorite music','minutes':6,'energy':1,'place':'any','category':'comfort','why':'low-effort activity that fits a short break'},
    {'id':'journal','name':'Write three lines','minutes':5,'energy':2,'place':'any','category':'reflect','why':'simple reflection when writing feels helpful'},
    {'id':'stretch','name':'Gentle stretch','minutes':7,'energy':2,'place':'any','category':'movement','why':'brief movement without a long commitment'},
    {'id':'walk','name':'Short outdoor walk','minutes':10,'energy':3,'place':'outdoors','category':'movement','why':'outdoor movement when time and energy allow'},
    {'id':'connect','name':'Send a message to someone trusted','minutes':5,'energy':2,'place':'any','category':'social','why':'optional human connection, without requiring a long conversation'},
    {'id':'creative','name':'Sketch or play music','minutes':12,'energy':3,'place':'any','category':'creative','why':'a creative activity when enough time and energy are available'},
]

def feasible(ctx, activity):
    return (ctx['minutes'] >= activity['minutes'] and ctx['energy'] >= activity['energy']
            and (activity['place'] != 'outdoors' or ctx['location'] == 'outdoors')
            and activity['id'] not in ctx.get('excluded', []))

def available(ctx):
    return [a for a in ACTIVITIES if feasible(ctx,a)]

def features(ctx):
    """Non-clinical context vector. Mood/sleep/stress are synthetic values."""
    return np.array([1.0, (ctx['mood']-5)/5, (ctx['stress']-5)/5,
                     (ctx['sleep']-7)/4, (ctx['energy']-2)/2], dtype=float)

def rule_choice(ctx):
    options=available(ctx)
    if not options: return None
    priorities = ['breathing','music','journal','stretch','connect','walk','creative'] if ctx['energy']<=2 else ['walk','stretch','creative','music','connect','journal','breathing']
    return next(a for name in priorities for a in options if a['id']==name)

def generic_choice(ctx):
    return next(a for a in ACTIVITIES if a['id']=='walk')

class ContextualLearner:
    """Disjoint LinUCB; chooses feasible activities only; receives simulated feedback."""
    def __init__(self, alpha=0.6, ridge=1.0):
        self.alpha=alpha
        self.A={a['id']:ridge*np.eye(5) for a in ACTIVITIES}
        self.b={a['id']:np.zeros(5) for a in ACTIVITIES}
        self.count={a['id']:0 for a in ACTIVITIES}
    def choose(self,ctx):
        options=available(ctx)
        if not options:return None
        x=features(ctx)
        scores={}
        for a in options:
            inv=np.linalg.inv(self.A[a['id']])
            scores[a['id']]=float((inv @ self.b[a['id']])@x+self.alpha*np.sqrt(x@inv@x))
        return max(options,key=lambda a:(scores[a['id']],-ACTIVITIES.index(a)))
    def observe(self,ctx,activity_id,reward):
        if activity_id not in self.A:raise ValueError('Unknown activity')
        if not 0<=reward<=1: raise ValueError('Feedback must be in [0,1]')
        x=features(ctx);self.A[activity_id]+=np.outer(x,x);self.b[activity_id]+=x*reward
        self.count[activity_id]+=1
    def explain(self,ctx,activity):
        if not activity:return 'No activity meets the current constraints. Try increasing available time or adjusting exclusions.'
        return (f"{activity['name']} fits {ctx['minutes']} available minutes and energy level {ctx['energy']}/5. "
                f"{activity['why'].capitalize()}. The ranking adapts from simulated feedback; no mood improvement is implied.")

def generate_checkins(seed=73, days=45):
    rng=np.random.default_rng(seed)
    rows=[]
    for day in range(days):
        sleep=float(np.clip(rng.normal(7,1.2),3.5,9.5))
        stress=int(np.clip(round(5+(7-sleep)*0.65+rng.normal(0,1.7)),1,10))
        mood=int(np.clip(round(7-0.55*stress+0.3*sleep+rng.normal(0,1.6)),1,10))
        rows.append(dict(day=day+1,sleep=round(sleep,1),stress=stress,mood=mood))
    return rows

def describe_patterns(df):
    """Descriptive association only; no causality or diagnosis."""
    if len(df)<10:return ['At least 10 fictional records are needed for descriptive patterns.']
    messages=[]
    low=df[df['sleep']<6.5]; usual=df[df['sleep']>=6.5]
    if len(low)>=3 and len(usual)>=3:
        messages.append(f"In the fictional records, average mood is {low['mood'].mean():.1f}/10 on shorter-sleep days and {usual['mood'].mean():.1f}/10 on other days. This is association, not causation.")
    hi=df[df['stress']>=7];other=df[df['stress']<7]
    if len(hi)>=3 and len(other)>=3:
        messages.append(f"Average mood is {hi['mood'].mean():.1f}/10 on higher-stress days versus {other['mood'].mean():.1f}/10 on other days. Do not infer cause.")
    return messages or ['No sufficiently represented comparison groups in these fictional records.']
