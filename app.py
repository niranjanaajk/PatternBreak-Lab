"""Streamlit research demo. Entirely fictional; no uploads of personal health information."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from engine import ACTIVITIES, ContextualLearner, available, describe_patterns, generate_checkins, rule_choice

ROOT=Path(__file__).parent
st.set_page_config(page_title='PatternBreak Lab', page_icon='🌿', layout='wide')
st.title('🌿 PatternBreak Lab')
st.caption('Small steps, better fit | Synthetic-only, explainable AI research prototype')
st.warning('Research demonstration only. Fictional data and simulated feedback. Not mental-health treatment, diagnosis, or crisis support. Do not enter personal health information.')
tabs=st.tabs(['Explore a fictional day','Pattern explorer','Research experiment','How the learner works'])
with tabs[0]:
    st.subheader('Try a fictional scenario')
    a,b,c=st.columns(3)
    with a:
        mood=st.slider('Fictional mood (1–10)',1,10,4)
        stress=st.slider('Fictional stress (1–10)',1,10,8)
    with b:
        sleep=st.slider('Fictional sleep (hours)',3.0,10.0,5.5,0.5)
        energy=st.slider('Available energy (1–5)',1,5,2)
    with c:
        minutes=st.select_slider('Free minutes',options=[1,3,5,7,10,15,20,30],value=10)
        location=st.selectbox('Setting',['indoors','outdoors'])
    excluded=st.multiselect('Exclude activities',options=[a['id'] for a in ACTIVITIES],format_func=lambda v:next(a['name'] for a in ACTIVITIES if a['id']==v))
    ctx=dict(mood=mood,stress=stress,sleep=sleep,energy=energy,minutes=minutes,location=location,excluded=excluded)
    st.write('**Feasible activities:**',', '.join(a['name'] for a in available(ctx)) or 'None')
    st.caption('The lab demo can simulate a preference-learning history. No real feedback is saved or sent anywhere.')
    if 'demo_learner' not in st.session_state:st.session_state.demo_learner=ContextualLearner()
    chosen=st.session_state.demo_learner.choose(ctx)
    rule=rule_choice(ctx)
    l,r=st.columns(2)
    with l:
        st.markdown('#### Fixed contextual rule')
        st.info(rule['name'] if rule else 'No feasible suggestion')
    with r:
        st.markdown('#### Feedback learner')
        st.success(chosen['name'] if chosen else 'No feasible suggestion')
        st.write(st.session_state.demo_learner.explain(ctx,chosen))
    if chosen:
        st.write('**Simulate fictional feedback for the learner:**')
        x,y=st.columns(2)
        if x.button('Simulated helpful 👍'):
            st.session_state.demo_learner.observe(ctx,chosen['id'],1)
            st.toast('Added simulated positive feedback')
        if y.button('Simulated unhelpful 👎'):
            st.session_state.demo_learner.observe(ctx,chosen['id'],0)
            st.toast('Added simulated negative feedback')
    if st.button('Reset simulated learning history'):
        st.session_state.demo_learner=ContextualLearner();st.rerun()
    st.caption('This manual demo is illustrative. Scientific comparisons use the separately scripted synthetic simulator, not button clicks.')
with tabs[1]:
    st.subheader('Fictional mood, sleep and stress diary')
    df=pd.DataFrame(generate_checkins(seed=73,days=45))
    st.line_chart(df.set_index('day')[['mood','stress']])
    st.line_chart(df.set_index('day')[['sleep']])
    for msg in describe_patterns(df):st.info(msg)
    st.download_button('Download fictional diary',df.to_csv(index=False),'fictional_checkins.csv','text/csv')
    st.caption('Charts show simulated association, not predictions, diagnoses or causality. No user diary data are collected.')
with tabs[2]:
    st.subheader('Reproducible simulation results')
    summary=pd.read_csv(ROOT/'results'/'method_comparison.csv')
    metrics=json.loads((ROOT/'results'/'research_metrics.json').read_text())
    st.dataframe(summary.rename(columns={'feasibility':'Fraction of feasible recommendations','expected_utility':'Mean simulated helpfulness probability'}),hide_index=True)
    st.bar_chart(summary.set_index('method')[['expected_utility']])
    lc=pd.read_csv(ROOT/'results'/'learning_curve.csv')
    st.line_chart(lc.pivot(index='block',columns='method',values='expected_utility'))
    st.markdown('**Paired difference: learning minus fixed contextual rule**')
    comp=metrics['learner_vs_rule']
    st.write(f"{comp['difference']:.3f} simulated expected-helpfulness points; persona-cluster bootstrap 95% interval [{comp['ci95'][0]:.3f}, {comp['ci95'][1]:.3f}].")
    st.caption('Artificial personas and reward-generating rules; the interval describes simulation variability, not uncertainty about clinical effect. The learner is not evaluated on real people.')
with tabs[3]:
    st.subheader('What is actually learned?')
    st.markdown('''The system first **filters out activities** that do not fit the available minutes, energy, location, or exclusions. Then a **contextual bandit** (linear upper-confidence-bound algorithm) estimates which feasible activity might yield positive fictional feedback. After each simulated response, it updates a small statistical model for that particular fictional persona.

The simulator hides each persona's underlying activity preferences from the learning algorithm. We compare the learner with fixed generic advice, a hand-written contextual rule, and random selection among feasible activities. This is an engineering experiment about adaptive recommendation—not proof of improved mental health. ''')
    st.code('python simulate.py\npython -m pytest -q',language='bash')
    st.caption('No LLM API, accounts, external network requests, or patient data are required.')
