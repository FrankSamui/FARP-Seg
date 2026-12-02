"""Application assets and writable per-user state."""
from pathlib import Path
import os
import sys

ASSETS=Path(getattr(sys,'_MEIPASS',Path(__file__).resolve().parent))
if os.environ.get('FARP_SEG_HOME'):
    STATE=Path(os.environ['FARP_SEG_HOME']).expanduser()
elif getattr(sys,'frozen',False) or os.environ.get('FARP_SEG_INSTALLED')=='1':
    STATE=(Path(os.environ.get('LOCALAPPDATA',Path.home()/'AppData/Local'))/'FARP-Seg'
           if sys.platform=='win32' else Path(os.environ.get('XDG_STATE_HOME',Path.home()/'.local/state'))/'farp-seg')
else:
    STATE=ASSETS
OUTPUTS=STATE/'outputs'
VERSION='0.1.0'
