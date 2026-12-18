"""All-endpoint quantitative atlas built only from the hash-checked V5 FM aggregate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import report_bran_v5_information_matched_fm as report
from run_bran_multisource_retinal_features_v2 import sha, write_json

ROOT=Path(__file__).resolve().parent
NAMES={
    'mh_a1c':'Elevated A1C','mhoccur_amd':'Macular degeneration','mhoccur_ca':'Cancer',
    'mhoccur_circ':'Circulation problems','mhoccur_clsh':'High cholesterol',
    'mhoccur_cns':'Other neurological conditions','mhoccur_cogn':'Mild cognitive impairment',
    'mhoccur_crt':'Cataracts','mhoccur_cvdot':'Other heart issues','mhoccur_ded':'Dry eye',
    'mhoccur_ear':'Hearing impairment','mhoccur_fall':'Falls in prior year','mhoccur_gi':'Digestive problems',
    'mhoccur_glc':'Glaucoma','mhoccur_hbp':'High blood pressure','mhoccur_lbp':'Low blood pressure',
    'mhoccur_mi':'Heart attack','mhoccur_oa':'Osteoporosis','mhoccur_obs':'Obesity',
    'mhoccur_plm':'Pulmonary problems','mhoccur_ra':'Arthritis','mhoccur_rnl':'Kidney problems',
    'mhoccur_strk':'Stroke','mhoccur_ua':'Urinary problems','mhterm_dm2':'Type II diabetes',
    'mhterm_predm':'Prediabetes',
}
ARMS=('bran_retinal_state','blood_age','bran_clinical_state','bran_combined_state')


def payload(result):
    report.bench.validate_result(result,list(result['endpoints']))
    if set(result['endpoints']) != set(NAMES): raise ValueError('atlas_endpoint_mapping_mismatch')
    # Display order is alphabetical, not chosen by favorable effect size.
    rows=[]
    for key in sorted(NAMES,key=NAMES.get):
        row=result['endpoints'][key]
        rows.append({'endpoint':key,'label':NAMES[key],
            'auroc':[row['arms'][arm] for arm in ARMS],
            'combined_minus_clinical':row['paired_differences']['bran_clinical_state'],
            'combined_minus_retinal':row['paired_differences']['bran_retinal_state']})
    return rows


def figure(rows):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(15,12.6),gridspec_kw={'width_ratios':[1.18,1,1]})
    y=np.arange(len(rows));a=axes[0]
    values=np.array([[cell['auroc'] for cell in row['auroc']] for row in rows])
    im=a.imshow(values,cmap='YlGnBu',vmin=.4,vmax=1,aspect='auto')
    a.set_yticks(y,[r['label'] for r in rows]);a.tick_params(axis='y',length=0)
    a.set_xticks(range(4),['Retinal\nstate','Blood\n+ age','Clinical\nstate','Combined\nstate'])
    a.xaxis.tick_top();a.tick_params(axis='x',length=0,pad=8)
    for i in y:
        for j in range(4):a.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',
            color='white' if values[i,j]>.76 else '#20333B',fontsize=10)
    for ax,key,title,color in zip(axes[1:],('combined_minus_clinical','combined_minus_retinal'),
            ('Added retinal information','Added clinical information'),('#147F79','#B87333')):
        points=np.array([r[key]['delta'] for r in rows]);ci=np.array([r[key]['ci95'] for r in rows])
        # Segment plus point permits percentile intervals not containing the point.
        ax.hlines(y,ci[:,0],ci[:,1],color=color,lw=1.8)
        ax.scatter(points,y,color=color,s=24,zorder=3)
        ax.axvline(0,color='#8C969B',lw=1);ax.set_ylim(len(rows)-.5,-.5)
        ax.set_yticks(y,[]);ax.tick_params(axis='y',length=0)
        ax.set_title(title,pad=24,fontsize=13,fontweight='bold')
        ax.set_xlabel('Combined − '+('clinical' if 'clinical' in key else 'retinal')+' AUROC\nPaired 95% CI',labelpad=9)
        ax.grid(axis='x',color='#E4E8EA',lw=.7);ax.set_axisbelow(True)
        lo=min(-.02,float(ci.min())-.015);hi=max(.02,float(ci.max())+.015)
        ax.set_xlim(lo,hi)
    for ax in axes:
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('V5 disease-detection atlas: what does each modality add?',x=.07,y=.975,ha='left',fontsize=19,fontweight='bold',color='#20333B')
    fig.text(.07,.938,'26 recorded-condition endpoints · same fixed logistic readout and participant folds',fontsize=12,color='#52616A')
    fig.subplots_adjust(left=.25,right=.975,top=.865,bottom=.14,wspace=.22)
    cax=fig.add_axes([.25,.098,.22,.013]);bar=fig.colorbar(im,cax=cax,orientation='horizontal')
    bar.set_label('AUROC point estimates; full absolute intervals in tables',fontsize=10)
    fig.text(.07,.026,'Exploratory marginal intervals, not multiplicity-adjusted or causal organ attribution. Reused development data.\nClinical includes eligible blood/nonblood measurements and age; all arms include age. Native-head 0.700 is a separate evaluation.',fontsize=10,color='#52616A',linespacing=1.45)
    return fig


def main():
    source,_,artifact,pins=report.authenticate(1);rows=payload(artifact['results'])
    out=source/'modality_atlas';out.mkdir(exist_ok=False)
    data={'schema':'bran-v5-modality-atlas-v1','source':pins,'rows':rows,
        'arm_order':list(ARMS),'endpoint_inference':'exploratory_marginal_not_multiplicity_adjusted',
        'patient_level_output_emitted':False}
    write_json(out/'panel_data.json',data)
    fig=figure(rows)
    for ext in ('svg','png','pdf'):fig.savefig(out/f'modality_atlas.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    write_json(out/'manifest.json',{'source':pins,'generator_sha256':sha(Path(__file__)),
        'report_authenticator_sha256':sha(Path(report.__file__)),
        'display_label_reference_sha256':sha(ROOT/'build_bran_morning_figures_v1.py'),
        'outputs_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},
        'patient_level_output_emitted':False})
    print(json.dumps({'status':'aggregate_atlas_created','path':str(out)}))


if __name__=='__main__':main()
