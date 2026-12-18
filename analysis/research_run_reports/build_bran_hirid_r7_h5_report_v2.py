"""Layout revision of the H5 report figure. The V1 renderer and numerical table are reused unchanged."""
from pathlib import Path
import build_bran_hirid_r7_h5_report as parent

ROOT=Path(__file__).resolve().parent
_manifest=parent._expected_manifest


def render(report,svg_path,png_path,pdf_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none',
        'pdf.fonttype':42,'svg.hashsalt':'bran-hirid-h5-layout-v2',
        'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,2,figsize=(13.5,5.8))
        for ax,scope,title in zip(axes,parent.SCOPE_ORDER,('Overall (primary)','Hb <12 g/dL (secondary)')):
            parent._panel(ax,scope,report)
            ax.set_title(title,loc='left',fontsize=13,fontweight='bold',pad=12)
            if report['R7'][scope]['status']=='released':
                ax.set_yticks(range(3),['R7 native','V5 native','Fixed training\nmedian'])
                cells=[report['R7'][scope]['metrics']['native_mae'],report['V5'][scope]['metrics']['native_mae'],
                       report['R7'][scope]['metrics']['training_median_mae']]
                for text,cell in zip(ax.texts[:3],cells):
                    text.set_text(f"{cell['estimate']:.3f}");text.set_fontsize(10)
                pair=report['paired_r7_minus_v5'][scope]
                if pair['status']=='released':
                    c=pair['metrics'][parent.study.PAIR_METRIC]
                    ax.texts[-1].set_text(f"R7 − V5: {c['estimate']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
                    ax.texts[-1].set_fontsize(10)
        fig.text(.035,.95,'Native hemoglobin completion in HiRID',fontsize=19,fontweight='bold',color='#21343c')
        fig.text(.035,.89,'Frozen R7 and V5 • same admissions • no local fitting or calibration • 95% bootstrap intervals',fontsize=10.5,color='#52656e')
        fig.text(.035,.075,'All CBC and retina absent; age unknown. Seven preceding non-CBC inputs. Reused external admission-level evaluation.',fontsize=9,color='#52656e')
        fig.text(.035,.035,'Lower MAE is better. Low-Hb analysis is secondary. Remaining error does not establish clinical assay replacement.',fontsize=9,color='#52656e')
        fig.subplots_adjust(left=.14,right=.975,bottom=.34,top=.75,wspace=.48)
        fig.savefig(svg_path,format='svg',facecolor='white',metadata={'Date':None})
        fig.savefig(png_path,format='png',dpi=180,facecolor='white')
        fig.savefig(pdf_path,format='pdf',facecolor='white',metadata={'CreationDate':None})
        plt.close(fig)


def manifest(provenance,files_sha256,builder_code_sha256):
    return {**_manifest(provenance,files_sha256,builder_code_sha256),'version':2,
            'revision_reason':'layout_only_fix_clipped_left_tick_label; numerical_table_unchanged'}


def configure():
    parent.DEFAULT_OUTPUT=ROOT/'BRAN_HIRID_R7_H5_REPORT_V2_2026-09-25'
    parent.REPORT_SCHEMA='bran-hirid-r7-v5-h5-report-v2'
    parent.COMPLETED_SCHEMA='bran-hirid-r7-v5-h5-report-completed-v2'
    parent._render_figure=render
    parent._expected_manifest=manifest
    parent._builder_code_hashes=lambda:{name:parent._sha256(ROOT/name) for name in (
        'build_bran_hirid_r7_h5_report.py','test_build_bran_hirid_r7_h5_report.py',
        'build_bran_hirid_r7_h5_report_v2.py','test_build_bran_hirid_r7_h5_report_v2.py')}


if __name__=='__main__':
    configure();raise SystemExit(parent.main())
