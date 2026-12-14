import streamlit as st
import pandas as pd
import plotly.express as px
from core import simulate,dataset,evaluate,RESULTS,dispatch
st.set_page_config(page_title='Battery State Estimation Lab',page_icon='🔋',layout='wide')
st.title('Battery Intelligence for Distributed Energy Resources')
st.subheader('Estimate battery state. Decide when to charge, discharge or preserve stored energy.')
st.markdown('**Distributed renewable energy (DRE)** resources, such as rooftop solar and local wind generation, supply electricity close to where it is consumed. They are part of the broader category of distributed energy resources (DERs), which also includes battery storage and controllable loads. A grid-connected microgrid must balance local generation, demand, battery storage and grid imports as conditions change.')
st.markdown('**Why estimation matters:** State of charge (SoC) estimates how much usable charge remains; state of health (SoH) describes how the battery has degraded relative to its original condition. Charging during renewable surplus and discharging during a deficit can reduce grid purchases, but deep cycling, high current and temperature extremes can accelerate degradation. The decision is therefore not simply whether energy is available, but whether using it now is worth the loss of flexibility and potential wear.')
st.markdown('**What this lab does:** Explore the original battery estimation study, train ML estimators, simulate charging, and test a transparent microgrid dispatch rule that uses SoC and capacity-based SoH. The dispatch demonstration is a new illustrative extension, not an experimentally validated controller.')
st.caption('Abhishek Mandlik • Undergraduate research extension • IIT Gandhinagar')
st.info('Original project: Abhinab Mondal and Abhishek Mandlik, advised by Dr. Pallavi Bharadwaj. Interactive experiments are newly developed demonstrations, not reproduced 2023 results.')
@st.cache_data
def get_data(): return dataset()
@st.cache_data
def run_eval(data,split,k): return evaluate(data,split,k)
a,b,c,d,e=st.tabs(['Research overview','Original benchmarks','Battery simulator','ML estimation lab','Microgrid dispatch'])
with a:
    st.header('From sensor measurements to battery state')
    st.write('The original project investigated state of charge (SoC) and state of health (SoH) using NASA’s Randomized Battery Usage dataset, Coulomb counting, engineered features and machine learning. The poster reports its main numerical comparison for SoC.')
    st.latex(r'\mathrm{SoC}(t)=\mathrm{SoC}(0)+\frac{1}{3600Q_{\mathrm{Ah}}}\int_0^t I(\tau)\,d\tau')
    st.caption('Charging current positive; time in seconds; capacity in ampere-hours. This idealized equation assumes unit Coulombic efficiency.')
    st.markdown('**Workflow:** Measurements → charging-cycle filtering → reference SoC and feature engineering → model comparison → validation.')
    st.latex(r'\mathrm{SoH}_{\mathrm{capacity}}=100\frac{Q_{\mathrm{available}}}{Q_{\mathrm{rated}}}')
    st.write('SoH is a capacity-based definition here, not an independently validated health predictor. Kalman filtering was explored in the original project but no quantitative result was presented.')
    st.markdown('[NASA data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)')
with b:
    st.header('Reported 2023 results')
    st.caption('Selected legible model entries transcribed from the research poster. The original split, target scaling and training settings are not documented here.')
    r=pd.DataFrame(RESULTS.items(),columns=['Model','MAE']).sort_values('MAE')
    x,y,z=st.columns(3);x.metric('KNN MAE','0.011');y.metric('LSTM MAE','0.042');z.metric('Relative MAE reduction','73.8%')
    st.plotly_chart(px.bar(r.sort_values('MAE',ascending=False),x='MAE',y='Model',orientation='h',color='MAE',color_continuous_scale='Teal',text_auto='.3f'),use_container_width=True)
    st.dataframe(r,hide_index=True,use_container_width=True)
    st.download_button('Download reported results',r.to_csv(index=False),'poster_results.csv')
    st.warning('These values establish the reported ranking, not generalization to unseen batteries.')
with c:
    st.header('Virtual charging experiment')
    st.caption('Synthetic illustrative model • not NASA measurements or a calibrated battery simulator')
    l,r=st.columns([1,2])
    with l:
        cap=st.slider('Rated capacity (Ah)',1.,4.,2.,.1); health=st.slider('Capacity health (%)',50,100,90); current=st.slider('Charging current (A)',.1,2.5,1.,.1); ambient=st.slider('Ambient temperature (°C)',10,45,25); noise=st.slider('Illustrative sensor noise (V and A, respective units)',0.,.08,.01,.005); initial=st.slider('Initial SoC (%)',0,80,15)
    s=simulate(cap,current,ambient,noise,health/100,initial/100)
    with r:
        st.metric('Final simulated SoC',f'{s.soc.iloc[-1]:.1%}');st.plotly_chart(px.line(s,x='elapsed_s',y=['soc','coulomb_soc'],labels={'elapsed_s':'Time (s)','value':'SoC fraction','variable':'Signal'}),use_container_width=True)
    l,r=st.columns(2)
    l.plotly_chart(px.line(s,x='elapsed_s',y='voltage'),use_container_width=True);r.plotly_chart(px.line(s,x='elapsed_s',y='temperature'),use_container_width=True)
    st.download_button('Download synthetic cycle',s.to_csv(index=False),'synthetic_cycle.csv')
with d:
    st.header('Does the estimator generalize?')
    st.write('Train fresh KNN, ridge and random forest models. Compare random row splitting with battery- or cycle-grouped holdouts. These are new experiments, not a recreation of the poster’s training setup.')
    source=st.radio('Data source',['Synthetic example','Upload prepared CSV'],horizontal=True)
    data=get_data() if source=='Synthetic example' else None
    if source=='Upload prepared CSV':
        st.caption('Required columns: voltage, temperature, elapsed_s, soc (0–1), battery_id, cycle_id. Cycle IDs must be globally unique.')
        u=st.file_uploader('Prepared battery data',type=['csv']);data=pd.read_csv(u) if u else None
    split=st.selectbox('Validation protocol',['Unseen batteries','Unseen cycles','Random rows']);k=st.slider('KNN neighbors',1,20,2)
    if data is not None:
        try:
            scores,p,ntr,nte,overlap=run_eval(data,split,k)
            st.caption(f'{len(data):,} observations | {ntr:,} training | {nte:,} held out | {overlap} battery IDs shared across sets')
            st.dataframe(scores,hide_index=True,use_container_width=True)
            st.plotly_chart(px.bar(scores,x='model',y='MAE',color='model',text_auto='.4f'),use_container_width=True)
            model=st.selectbox('Inspect estimator',scores.model.tolist()); cycle=st.selectbox('Held-out cycle',p.cycle_id.unique().tolist());q=p[p.cycle_id==cycle].sort_values('elapsed_s')
            st.plotly_chart(px.line(q,x='elapsed_s',y=['soc',model],labels={'value':'SoC fraction','elapsed_s':'Time (s)'}),use_container_width=True)
            st.download_button('Download held-out predictions',p.to_csv(index=False),'heldout_predictions.csv')
        except (ValueError,KeyError) as e: st.error(str(e))
    st.caption('Random rows may share correlated measurements across splits. Grouped holdouts better test transfer, but synthetic results cannot establish physical battery performance.')

with e:
    st.header('When should the microgrid use its battery?')
    st.write('Use renewable power directly first. Store excess generation within a charge ceiling. When demand exceeds generation, discharge within the reserve and power limits, then import the remaining electricity from the grid. Capacity-based SoH reduces available energy; the protected rule also applies an illustrative health-dependent power limit.')
    st.caption('Synthetic hourly profiles; one-hour time steps, 95% charge and discharge efficiencies, constant SoH. This is a rule-based demonstration, not an optimized or validated battery-life controller.')
    l,r=st.columns([1,2])
    with l:
        bc=st.slider('Rated storage (kWh)',2.,30.,10.,.5); bh=st.slider('Battery SoH (%)',50,100,85,key='dispatch_health'); bi=st.slider('Starting SoC (%)',20,80,50,key='dispatch_initial'); br=st.slider('Protected SoC reserve (%)',10,20,20); bt=st.slider('Protected SoC ceiling (%)',80,95,85); bp=st.slider('Rated power (kW)',.5,8.,3.,.5); ds=st.slider('Demand multiplier',.5,2.,1.,.1); ss=st.slider('Renewable multiplier',0.,2.,1.,.1); policy=st.radio('Dispatch policy',['Health-aware limits','Energy-only limits'])
    q=dispatch(bc,bh/100,bi/100,br/100,bt/100,bp,ds,ss,policy=='Health-aware limits')
    alt=dispatch(bc,bh/100,bi/100,br/100,bt/100,bp,ds,ss,False)
    with r:
        x,y,z=st.columns(3);x.metric('Grid imports',f'{q.grid.sum():.1f} kWh');y.metric('Battery discharge',f'{q.discharge.sum():.1f} kWh');z.metric('End-of-day SoC',f'{q.soc.iloc[-1]:.0%}')
        st.plotly_chart(px.line(q,x='hour',y=['demand','renewables','grid','charge','discharge'],labels={'value':'Power (kW)','hour':'Hour of day','variable':'Flow'}),use_container_width=True)
        st.plotly_chart(px.line(q,x='hour',y='soc',labels={'soc':'End-of-hour SoC (fraction)','hour':'Hour of day'}),use_container_width=True)
    st.subheader('Why did the controller make that choice?')
    hour=st.slider('Inspect hour',0,23,19); row=q.iloc[hour]; st.write(f"**{row.action}** — demand {row.demand:.2f} kW, renewables {row.renewables:.2f} kW, battery discharge {row.discharge:.2f} kW, grid import {row.grid:.2f} kW, end-of-hour SoC {row.soc:.1%}.")
    st.write(f'Energy-only comparison: {alt.grid.sum():.1f} kWh grid imports and {alt.discharge.sum():.1f} kWh battery discharge. Lower throughput or avoiding extreme SoC may reduce stress, but this model does not quantify lifespan or guarantee improved health.')
    st.dataframe(q,hide_index=True,use_container_width=True);st.download_button('Download dispatch results',q.to_csv(index=False),'microgrid_dispatch.csv')
