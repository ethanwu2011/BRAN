"""Aggregate-only R7 U2 report using the U1 figure and table layout."""
from pathlib import Path
import json
import bran_r7_completion_utility_u2 as kernel
import run_bran_r7_completion_utility_u2 as run
import report_bran_v5_completion_utility_u1 as layout
from run_bran_multisource_retinal_features_v2 import quiet,sha,write_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'BRAN_R7_COMPLETION_UTILITY_U2_REPORT_2026-09-28'


def payload(aggregate,pins):
    report=aggregate['report'];names=tuple(report['screening_endpoints'])
    kernel.validate_aggregate(aggregate,names)
    data=layout.payload(report,pins)
    data.update(schema='bran-r7-u2-publication-handoff-v1',encoder_version='R7',
                numerical_layout_reused_not_V5_encoder=True)
    return data


def markdown(data):
    text=layout.markdown(data)
    assert text.startswith('# V5 completed-CBC utility: U1')
    text=text.replace('# V5 completed-CBC utility: U1','# R7 completed-CBC utility: U2',1)
    text=text.replace('retained V5 checkpoints','authenticated R7-R checkpoints',1)
    text+='\n## All25 condition results (exploratory)\n\n'
    text+='| Condition | '+' | '.join(layout.LABELS[a] for a in layout.DISPLAY)+' |\n'
    text+='| '+' | '.join(['---']*7)+' |\n'
    for name,cell in data['all_endpoint_results'].items():
        values=[layout.estimate(cell['arms'][a]['auroc'],cell['arms'][a]['ci95'],digits=3)
            if cell['status']=='supported' else 'Unsupported' for a in layout.DISPLAY]
        text+='| '+name+' | '+' | '.join(values)+' |\n'
    text+='\nFull independent replay SHA-256: `'+data['source']['replay_sha256']+'`.\n'
    text+='\nThis R7 model-version replication does not change native26-condition screening or historical V5 U1.\n'
    return text


def build():
    aggregate,pins=run.authenticate();data=payload(aggregate,pins)
    assert not OUT.exists() and not OUT.is_symlink()
    OUT.mkdir(mode=0o700)
    write_json(OUT/'figure_data.json',data)
    write_json(OUT/'aggregate.json',aggregate)
    (OUT/'report.md').write_text(markdown(data))
    fig=layout.figure(data)
    fig.suptitle('R7: does completed CBC preserve detection information?',x=.02,ha='left',
                 fontsize=16,fontweight='bold')
    # Marginal intervals go on the outlined bars and paired family intervals in
    # the separate contrast panel. The two interval types are never swapped.
    for suffix in ('svg','pdf','png'):
        fig.savefig(OUT/f'completion_utility.{suffix}',dpi=190,facecolor='white')
    import matplotlib.pyplot as plt
    plt.close(fig)
    files={p.name:sha(p) for p in sorted(OUT.iterdir())}
    manifest={'schema':'bran-r7-u2-report-manifest-v1','source':pins,'files':files,
        'renderer_sha256':sha(Path(__file__)),'layout_sha256':sha(Path(layout.__file__)),
        'patient_level_output_emitted':False,'preferred_PPT_modified':False}
    write_json(OUT/'manifest.json',manifest)
    return {'status':'U2_report_built','manifest_sha256':sha(OUT/'manifest.json')}


if __name__=='__main__':
    try:
        with quiet():result=build()
        print(json.dumps(result,sort_keys=True))
    except BaseException:
        print(json.dumps({'status':'closed_U2_report_failure','patient_level_output_emitted':False}))
        raise SystemExit(1) from None
