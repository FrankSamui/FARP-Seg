"""Desktop and isolated worker entry points."""
import sys
import runpy
import multiprocessing

def main():
    multiprocessing.freeze_support()
    if len(sys.argv)>2 and sys.argv[1]=='--worker':
        module=sys.argv[2]
        if module not in ('engine','preprocessing','check_assets'):
            raise SystemExit('Unknown worker')
        sys.argv=[module]+sys.argv[3:]
        runpy.run_module(module,run_name='__main__')
    elif '--self-check' in sys.argv:
        import json
        from pathlib import Path
        from PyQt5 import QtWidgets as W
        from app import MainWindow
        from inputs import available_samples
        q=W.QApplication([]);window=MainWindow()
        assert window.raw is None and window.segment is None
        assert window.run_button.text()=='Run segmentation'
        window.language.setCurrentIndex(window.language.findData('zh'))
        assert window.run_button.text()=='开始分割'
        window.language.setCurrentIndex(window.language.findData('en'))
        assert window.run_button.text()=='Run segmentation'
        samples=available_samples()
        assert len(samples)==1 and samples[0].name=='771_2x_prediction.tiff'
        Path(sys.argv[sys.argv.index('--self-check')+1]).write_text(json.dumps(dict(default_language='en',languages=['en','zh'],startup_result=False,samples=[p.name for p in samples])),encoding='utf-8')
        window.close()
    else:
        from app import main as desktop
        desktop()

if __name__=='__main__':main()
